"""Tests for < 100 MB Pruned & Looped Whisper (LoopedWhisper) and Hinglish distillation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from transformers import WhisperConfig, WhisperForConditionalGeneration

from voice_asr.distill_hinglish import (
    collate_whisper_distill,
    compute_whisper_distill_loss,
    run_smoke_distill,
)
from voice_asr.loop_whisper import (
    LoopedWhisperForConditionalGeneration,
    LoopedWhisperTopology,
    get_topology,
    load_quantized_checkpoint,
    save_quantized_checkpoint,
)


def _tiny_whisper_config() -> WhisperConfig:
    return WhisperConfig(
        vocab_size=128,
        d_model=64,
        encoder_layers=6,
        decoder_layers=4,
        encoder_attention_heads=4,
        decoder_attention_heads=4,
        encoder_ffn_dim=128,
        decoder_ffn_dim=128,
        num_mel_bins=80,
        max_source_positions=50,
        max_target_positions=32,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        decoder_start_token_id=1,
        suppress_tokens=[],
        begin_suppress_tokens=[],
    )


def test_prune_and_loop_param_savings_and_under100mb() -> None:
    parent = WhisperForConditionalGeneration(_tiny_whisper_config())
    student = LoopedWhisperForConditionalGeneration.from_pretrained_whisper(parent, "tiny-smoke")
    s_tiny = student.summary()

    assert s_tiny["physical_params"] < s_tiny["equivalent_unshared_params"]
    assert s_tiny["physical_params"] < s_tiny["source_parent_params"]
    assert s_tiny["param_reduction_vs_parent_pct"] > 20.0
    assert s_tiny["enc_layers"] == "4 -> 6"
    assert s_tiny["dec_layers"] == "3 -> 4"

    # Verify real openai/whisper-small config scales under 100 MB in Q4 (without network download)
    small_cfg = WhisperConfig(
        vocab_size=51865,
        d_model=768,
        encoder_layers=12,
        decoder_layers=12,
        encoder_attention_heads=12,
        decoder_attention_heads=12,
        encoder_ffn_dim=3072,
        decoder_ffn_dim=3072,
        num_mel_bins=80,
        max_source_positions=1500,
        max_target_positions=448,
    )
    small_student = LoopedWhisperForConditionalGeneration(small_cfg, get_topology("small-under100mb"))
    s_small = small_student.summary()
    assert s_small["enc_layers"] == "5 -> 11"
    assert s_small["dec_layers"] == "3 -> 5"
    assert s_small["under_100mb_int4"] is True
    assert s_small["est_int4_mb"] < 90.0

    # Verify distil-loop-small (12 intact encoder layers + 3->5 looped decoder) < 100 MB in Q4 (embed_bits=4)
    distil_loop = LoopedWhisperForConditionalGeneration(small_cfg, get_topology("distil-loop-small"))
    s_dl = distil_loop.summary()
    assert s_dl["enc_layers"] == "12 -> 12"
    assert s_dl["dec_layers"] == "3 -> 5"
    assert s_dl["under_100mb_q4_all"] is True
    assert s_dl["est_q4_all_mb"] < 95.0


def test_distil_loop_intact_encoder_and_prompt_masking(tmp_path: Path) -> None:
    parent = WhisperForConditionalGeneration(_tiny_whisper_config()).eval()
    topo = LoopedWhisperTopology(
        enc_prelude=6,
        enc_loop_layers=0,
        enc_coda=0,
        enc_num_loops=0,
        dec_prelude=1,
        dec_loop_layers=1,
        dec_coda=1,
        dec_num_loops=2,
        adapter_rank=8,
    )
    student = LoopedWhisperForConditionalGeneration.from_pretrained_whisper(parent, topo).eval()
    mel = torch.randn(1, 80, 100)
    with torch.no_grad():
        gen = student.generate(mel, min_new_tokens=2, max_new_tokens=6)
        assert gen.shape[0] == 1 and gen.shape[1] >= 2

    # Save & reload via HF save_pretrained + from_pretrained (auto-recovers topology from config)
    hf_dir = tmp_path / "hf_distil"
    student.save_pretrained(hf_dir)
    reloaded = LoopedWhisperForConditionalGeneration.from_pretrained(hf_dir).eval()
    assert reloaded.topology == topo

    # Save & reload with embed_bits=4
    q4_path = save_quantized_checkpoint(student, tmp_path, bits=4, embed_bits=4)
    q4_model = load_quantized_checkpoint(tmp_path, bits=4).eval()
    assert q4_path.exists()
    with torch.no_grad():
        assert q4_model.generate(mel, min_new_tokens=2, max_new_tokens=6).shape[0] == 1

    # Verify collate_whisper_distill masks prompt tokens cleanly without duplicating SOT
    batch = [
        {
            "student_features": torch.zeros(80, 100),
            "teacher_features": torch.zeros(80, 100),
            "labels": torch.tensor([1, 10, 20, 30, 44, 2], dtype=torch.long),
            "prompt_len": 4,
            "text": "ok",
        }
    ]
    coll = collate_whisper_distill(batch, pad_token_id=1)
    assert coll["decoder_input_ids"][0, :5].tolist() == [1, 10, 20, 30, 44]
    assert coll["labels"][0, :3].tolist() == [-100, -100, -100]
    assert coll["labels"][0, 3:5].tolist() == [44, 2]


def test_decoder_kv_cache_parity_and_generate() -> None:
    parent = WhisperForConditionalGeneration(_tiny_whisper_config()).eval()
    student = LoopedWhisperForConditionalGeneration.from_pretrained_whisper(parent, "tiny-smoke").eval()

    mel = torch.randn(1, 80, 100)
    dec_in = torch.tensor([[1, 7, 15, 22]], dtype=torch.long)

    with torch.no_grad():
        no_cache = student(input_features=mel, decoder_input_ids=dec_in, use_cache=False)
        step1 = student(input_features=mel, decoder_input_ids=dec_in[:, :3], use_cache=True)
        step2 = student(
            encoder_outputs=(step1.encoder_last_hidden_state,),
            decoder_input_ids=dec_in[:, 3:],
            past_key_values=step1.past_key_values,
            use_cache=True,
        )
        max_diff = (no_cache.logits[:, 3:, :] - step2.logits).abs().max().item()
        assert max_diff < 1e-4

        gen = student.generate(mel, min_new_tokens=2, max_new_tokens=6)
        assert gen.shape[0] == 1 and gen.shape[1] >= 2


def test_damp_gate_and_adapter_gradients() -> None:
    parent = WhisperForConditionalGeneration(_tiny_whisper_config())
    student = LoopedWhisperForConditionalGeneration.from_pretrained_whisper(parent, "tiny-smoke")
    mel = torch.randn(2, 80, 100)
    dec_in = torch.tensor([[1, 5, 9], [1, 8, 12]], dtype=torch.long)

    out = student(input_features=mel, decoder_input_ids=dec_in, use_cache=False)
    loss = out.logits.sum()
    loss.backward()

    assert student.model.encoder.prelude_layers[0].fc1.weight.grad is not None
    assert student.model.encoder.loop_layers[0].self_attn.q_proj.weight.grad is not None
    assert student.model.encoder.damp_gates[0].proj.bias.grad is not None
    assert student.model.encoder.pass_adapters[0].up.weight.grad is not None
    assert student.model.decoder.loop_layers[0].encoder_attn.k_proj.weight.grad is not None
    assert student.model.decoder.damp_gates[0].proj.bias.grad is not None


def test_quantize_int8_and_int4_roundtrip(tmp_path: Path) -> None:
    parent = WhisperForConditionalGeneration(_tiny_whisper_config()).eval()
    student = LoopedWhisperForConditionalGeneration.from_pretrained_whisper(parent, "tiny-smoke").eval()

    mel = torch.randn(1, 80, 100)
    dec_in = torch.tensor([[1, 4, 11]], dtype=torch.long)
    with torch.no_grad():
        ref_logits = student(input_features=mel, decoder_input_ids=dec_in, use_cache=False).logits.reshape(-1)

    q8_path = save_quantized_checkpoint(student, tmp_path, bits=8)
    q4_path = save_quantized_checkpoint(student, tmp_path, bits=4)
    assert q4_path.stat().st_size < q8_path.stat().st_size

    # Verify HuggingFace save_pretrained works without shared-tensor RuntimeError
    hf_dir = tmp_path / "hf_fp16"
    student.to(torch.float16).save_pretrained(hf_dir)
    assert (hf_dir / "model.safetensors").exists() or (hf_dir / "pytorch_model.bin").exists()
    student.to(torch.float32)

    q8_model = load_quantized_checkpoint(tmp_path, bits=8).eval()
    q4_model = load_quantized_checkpoint(tmp_path, bits=4).eval()
    with torch.no_grad():
        q8_logits = q8_model(input_features=mel, decoder_input_ids=dec_in, use_cache=False).logits.reshape(-1)
        q4_logits = q4_model(input_features=mel, decoder_input_ids=dec_in, use_cache=False).logits.reshape(-1)

    q8_cos = float(F.cosine_similarity(ref_logits.unsqueeze(0), q8_logits.unsqueeze(0)).item())
    q4_cos = float(F.cosine_similarity(ref_logits.unsqueeze(0), q4_logits.unsqueeze(0)).item())
    assert q8_cos > 0.99
    assert q4_cos > 0.94


def test_hinglish_distill_smoke_cli(tmp_path: Path) -> None:
    out_dir = tmp_path / "hinglish_smoke"
    report = run_smoke_distill(out_dir=out_dir, steps=8)
    assert report["losses"][-1] < report["losses"][0]
    assert (out_dir / "model_q4.safetensors").exists()
    assert (out_dir / "model_q8.safetensors").exists()
    assert (out_dir / "smoke_metrics.json").exists()
    assert report["q4_mb"] < report["q8_mb"]

    # Verify vocab mismatch alignment (e.g., 51866 v3 teacher vs 51865 small student)
    s_logits = torch.randn(2, 4, 128)
    t_logits = torch.randn(2, 4, 129)
    labels = torch.tensor([[5, 12, 2, -100], [9, 17, 31, 2]], dtype=torch.long)
    loss, parts = compute_whisper_distill_loss(s_logits, labels, teacher_logits=t_logits)
    assert torch.isfinite(loss) and parts["loss_kl"] >= 0.0


def test_hinglish_colab_notebook_valid() -> None:
    nb_path = Path(__file__).resolve().parent.parent / "colab" / "distill_hinglish_loop_whisper.ipynb"
    if not nb_path.parent.exists():
        pytest.skip("colab/ directory not present in standalone voice_asr bundle")
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 5
