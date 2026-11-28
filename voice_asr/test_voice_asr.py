"""Unit and end-to-end integration tests for SC-Loop-ASR (voice_asr)."""

from __future__ import annotations

import importlib.util
import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from voice_asr.distill import (
    cer,
    generate_synthetic_dataset,
    synthesize_phrase_waveform,
    train_model,
)
from voice_asr.features import IndianAudioAugmentor, LogMelExtractor, SpecAugment, save_wav_16k
from voice_asr.model import Conv2dSubsampling4x, SCLoopConformerCTC, make_config
from voice_asr.pipeline import run_pipeline
from voice_asr.tokenizer import CharCTCTokenizer

HAS_ONNX = (
    importlib.util.find_spec("onnx") is not None
    and importlib.util.find_spec("onnxscript") is not None
)


def test_log_mel_and_augmentation() -> None:
    extractor = LogMelExtractor()
    augmentor = IndianAudioAugmentor(p_hum=1.0, p_noise=1.0, p_lowpass=1.0)
    spec_aug = SpecAugment()
    spec_aug.train()

    wav = torch.randn(2, 16000 * 2) * 0.1
    wav_lengths = torch.tensor([16000, 32000], dtype=torch.long)

    aug_wav = augmentor(wav)
    assert aug_wav.shape == wav.shape
    assert torch.isfinite(aug_wav).all()

    mel, mel_lengths = extractor(aug_wav, wav_lengths)
    assert mel.shape[0] == 2 and mel.shape[2] == 80
    assert torch.isfinite(mel).all()

    masked = spec_aug(mel, mel_lengths)
    assert masked.shape == mel.shape

    # Verify Conv2dSubsampling4x exact length formula across odd and even frame counts
    stem = Conv2dSubsampling4x(n_mels=80, d_model=64)
    for t_len in (50, 101, 253, 400):
        x = torch.randn(1, t_len, 80)
        lens = torch.tensor([t_len], dtype=torch.long)
        out, out_lens = stem(x, lens)
        assert out.shape[1] == int(out_lens[0].item())


def test_model_architecture_and_param_savings() -> None:
    cfg = make_config("tiny", vocab_size=64, num_loops=3)
    model = SCLoopConformerCTC(cfg)
    summary = model.summary()

    assert summary["physical_params"] < summary["equivalent_unshared_params"]
    assert summary["param_savings_pct"] > 35.0
    assert summary["physical_layers"] == 5
    assert summary["effective_layers"] == 11

    mel = torch.randn(2, 120, 80)
    mel_lengths = torch.tensor([90, 120], dtype=torch.long)
    out = model(mel, mel_lengths, return_all_passes=True)

    assert out["passes_executed"] == 3
    assert len(out["pass_logits"]) == 3
    assert out["final_logits"].shape[:2] == (2, int(out["out_lengths"].max().item()))
    assert out["final_logits"].shape[2] == 64

    for gm in out["gate_means"]:
        val = float(gm.item())
        assert 0.0 < val < 1.0

    # Verify gradients flow through Prelude, LoopCore, DampGates, feedback_proj, and Coda
    loss = out["final_logits"].sum() + sum(p.sum() for p in out["pass_logits"])
    loss.backward()

    assert model.prelude[0].ffn1.w1.weight.grad is not None
    assert model.loop_core[0].attn.qkv.weight.grad is not None
    assert model.damp_gates[0].proj.bias.grad is not None
    assert model.feedback_proj.weight.grad is not None
    assert model.feedback_proj.weight.grad.abs().sum().item() > 0.0
    assert model.coda[0].conv.dw.weight.grad is not None


def test_early_exit() -> None:
    cfg = make_config("tiny", vocab_size=64, num_loops=3)
    model = SCLoopConformerCTC(cfg).eval()
    mel = torch.randn(1, 100, 80)
    mel_lengths = torch.tensor([100], dtype=torch.long)

    out_fast = model(mel, mel_lengths, return_all_passes=True, early_exit_threshold=0.0)
    assert out_fast["passes_executed"] == 1

    out_full = model(mel, mel_lengths, return_all_passes=True, early_exit_threshold=1.0)
    assert out_full["passes_executed"] == 3


def test_synth_overfit_and_distillation_train(tmp_path: Path) -> None:
    torch.manual_seed(0)
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "ckpt"
    generate_synthetic_dataset(data_dir, n_train=32, n_val=6, seed=7)

    train_model(
        data_dir=data_dir,
        out_dir=ckpt_dir,
        preset="tiny",
        epochs=12,
        batch_size=4,
        lr=3e-3,
        device_str="cpu",
        augment=False,
        seed=7,
    )

    metrics = json.loads((ckpt_dir / "metrics.json").read_text(encoding="utf-8"))
    history = metrics["history"]
    assert len(history) == 12
    assert history[-1]["train_loss"] < history[0]["train_loss"] * 0.5
    assert history[-1]["final_cer"] < 0.60
    assert (ckpt_dir / "best.pt").exists()
    assert (ckpt_dir / "config.json").exists()
    assert (ckpt_dir / "tokenizer.json").exists()


@pytest.mark.skipif(not HAS_ONNX, reason="onnx / onnxscript not installed")
def test_onnx_fp32_and_int8_export(tmp_path: Path) -> None:
    from voice_asr.export_onnx import export_and_benchmark

    ckpt_dir = tmp_path / "ckpt"
    onnx_dir = tmp_path / "onnx"
    ckpt_dir.mkdir(parents=True)

    tok = CharCTCTokenizer()
    tok.save(ckpt_dir / "tokenizer.json")
    cfg = make_config("tiny", vocab_size=tok.vocab_size, num_loops=3)
    cfg.save(ckpt_dir / "config.json")
    model = SCLoopConformerCTC(cfg)
    torch.save({"model_state_dict": model.state_dict(), "config": cfg.to_dict()}, ckpt_dir / "best.pt")

    report = export_and_benchmark(ckpt_dir=ckpt_dir, out_dir=onnx_dir, bench_seconds=1.0, bench_iters=2)
    assert report["fp32_cosine_sim"] > 0.99
    assert report["greedy_match_fp32"] is True
    assert (onnx_dir / "model_fp32.onnx").exists()
    assert (onnx_dir / "model_int8.onnx").exists()
    assert report["int8_mb"] < report["fp32_mb"]


def test_e2e_pipeline(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "ckpt"
    generate_synthetic_dataset(data_dir, n_train=12, n_val=4, seed=11)

    train_model(
        data_dir=data_dir,
        out_dir=ckpt_dir,
        preset="tiny",
        epochs=2,
        batch_size=4,
        lr=2e-3,
        device_str="cpu",
        augment=False,
        seed=11,
    )

    # Build a multi-segment WAV: speech -> 0.8s silence -> speech
    rng = random.Random(11)
    seg1 = synthesize_phrase_waveform("kal 5 baje electricity bill pay karna hai", rng)
    silence = np.zeros(int(0.8 * 16000), dtype=np.float32)
    seg2 = synthesize_phrase_waveform("remind me to pay 1240 rupees tomorrow at 6 pm", rng)
    multi_wav = np.concatenate([seg1, silence, seg2], axis=0)
    wav_path = tmp_path / "multi.wav"
    save_wav_16k(wav_path, multi_wav)

    onnx_path = None
    if HAS_ONNX:
        from voice_asr.export_onnx import export_and_benchmark

        onnx_dir = tmp_path / "onnx"
        export_and_benchmark(ckpt_dir=ckpt_dir, out_dir=onnx_dir, bench_seconds=1.0, bench_iters=2)
        onnx_path = onnx_dir / "model_int8.onnx"

    out_json = tmp_path / "pipeline_out.json"
    result = run_pipeline(
        audio_path=wav_path,
        ckpt_dir=ckpt_dir,
        onnx_path=onnx_path,
        out_path=out_json,
    )

    assert out_json.exists()
    for key in ("transcript", "segments", "summary", "reminders", "entities", "rtf"):
        assert key in result
    assert result["audio_duration_s"] > 3.0


def test_colab_notebook_valid_json() -> None:
    nb_path = Path(__file__).resolve().parent.parent / "colab" / "train_loop_asr.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 5
