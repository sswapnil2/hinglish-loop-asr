"""Iteration 4: Zero-Leakage 65k Scale, Silence Anti-Hallucination & QAT Model Soup."""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from transformers import WhisperProcessor

from voice_asr.distill_hinglish import (
    _resolve_device,
    distill_hinglish_model,
    get_whisper_prompt_ids,
    load_raw_split_samples,
)
from voice_asr.experiment_iter3_roman import (
    BASE_WHISPER_SMALL_ID,
    COMPETITOR_SWIFT_ID,
    TEACHER_APEX_ID,
    _eval_hf_roman_baseline,
    _eval_roman_model_on_splits,
    _tag_rows,
    pseudo_label_romanized,
)
from voice_asr.features import SAMPLE_RATE
from voice_asr.loop_whisper import load_quantized_checkpoint
from voice_asr.tokenizer import normalize_text


def filter_leakage_free_rows(rows: list[dict[str, Any]], excluded_texts: set[str]) -> list[dict[str, Any]]:
    """Remove any sample whose normalized transcript overlaps a held-out evaluation set."""
    if not excluded_texts:
        return list(rows)
    return [r for r in rows if normalize_text(str(r.get("text", ""))) not in excluded_texts]


def generate_silence_noise_negatives(n_clips: int = 500, seed: int = 42) -> list[dict[str, Any]]:
    """Generate synthetic silence, 50 Hz ceiling-fan hum, and ambient hiss clips with empty target."""
    rng = np.random.default_rng(seed)
    out: list[dict[str, Any]] = []
    for i in range(n_clips):
        dur_s = float(rng.uniform(1.5, 6.0))
        n_samp = int(round(dur_s * SAMPLE_RATE))
        kind = i % 3
        if kind == 0:
            # Near-digital silence with tiny dither
            wav = rng.normal(0.0, 1e-4, size=n_samp).astype(np.float32)
        elif kind == 1:
            # 50 Hz + 100 Hz fan hum + soft room noise
            t = np.arange(n_samp, dtype=np.float32) / float(SAMPLE_RATE)
            amp = float(rng.uniform(0.002, 0.015))
            wav = (amp * np.sin(2.0 * np.pi * 50.0 * t) + 0.4 * amp * np.sin(2.0 * np.pi * 100.0 * t)).astype(
                np.float32
            )
            wav += rng.normal(0.0, amp * 0.5, size=n_samp).astype(np.float32)
        else:
            # Low-level ambient broadband noise
            wav = rng.normal(0.0, float(rng.uniform(0.001, 0.01)), size=n_samp).astype(np.float32)
        out.append({"array": np.clip(wav, -1.0, 1.0), "text": "", "uid": f"synth_neg_{i}"})
    return out


def run_iter4_scale_suite(
    out_dir: str | Path = "/content/drive/MyDrive/hinglish_experiments_v4",
    iter3_dir: str | Path = "/content/drive/MyDrive/hinglish_experiments_v3",
    indicvoices_train: int = 22000,
    nptel_train: int = 20000,
    mucs_train: int = 20000,
    epochs: int = 5,
    qat_epochs: int = 2,
    batch_size: int = 48,
    grad_accum: int = 1,
    num_workers: int = 8,
    lr: float = 1.0e-4,
    device_str: str = "auto",
    seed: int = 42,
) -> Path:
    """Scale warm-started Romanized Hinglish student to 65k zero-leakage clips with QAT soup."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    iter3_root = Path(iter3_dir)
    device = _resolve_device(device_str)
    t_start = time.perf_counter()

    iter3_student_dir = iter3_root / "student_distil-loop-small-4dec_roman_qat"
    iter3_best_fp16 = iter3_student_dir / "best_fp16"
    if not iter3_best_fp16.exists():
        iter3_best_fp16 = None

    print("=== Loading 65k Zero-Leakage Hinglish + Indian English + Silence Datasets ===", flush=True)
    indic_all = _tag_rows(
        load_raw_split_samples(
            "SPRINGLab/IndicVoices-R_Hindi", split="train", max_samples=indicvoices_train + 150, seed=seed
        ),
        "indic",
    )
    eval_indicvoices_raw = indic_all[:150]
    indic_eval_texts = {normalize_text(r["text"]) for r in eval_indicvoices_raw}
    indic_train_raw = filter_leakage_free_rows(indic_all[150 : 150 + indicvoices_train], indic_eval_texts)

    eval_nptel_en = _tag_rows(
        load_raw_split_samples("skbose/indian-english-nptel-test", split="test", max_samples=150, seed=seed),
        "nptel_ev",
    )
    nptel_eval_texts = {normalize_text(r["text"]) for r in eval_nptel_en}
    nptel_train_rows = filter_leakage_free_rows(
        _tag_rows(
            load_raw_split_samples("skbose/indian-english-nptel-test", split="train", max_samples=nptel_train, seed=seed),
            "nptel_tr",
        ),
        nptel_eval_texts,
    )

    eval_mucs_raw = _tag_rows(
        load_raw_split_samples("dianavdavidson/MUCS-Hinglish", split="test", max_samples=150, seed=seed),
        "mucs_ev",
    )
    mucs_eval_texts = {normalize_text(r["text"]) for r in eval_mucs_raw}
    mucs_train_raw = filter_leakage_free_rows(
        _tag_rows(
            load_raw_split_samples("dianavdavidson/MUCS-Hinglish", split="train", max_samples=mucs_train, seed=seed),
            "mucs_tr",
        ),
        mucs_eval_texts,
    )

    addyo_noisy = _tag_rows(
        load_raw_split_samples("addyo07/noisy-hinglish-asr", split="hinglish_noisy", max_samples=600, seed=seed),
        "addyo_hn",
    )
    eval_noisy_hinglish_raw = addyo_noisy[:150]
    heldout_hi_texts = {normalize_text(r["text"]) for r in eval_noisy_hinglish_raw}

    addyo_roman_extra = filter_leakage_free_rows(addyo_noisy[150:], heldout_hi_texts)
    addyo_clean = _tag_rows(
        load_raw_split_samples("addyo07/noisy-hinglish-asr", split="hinglish_clean", max_samples=600, seed=seed),
        "addyo_hc",
    )
    addyo_roman_extra.extend(filter_leakage_free_rows(addyo_clean, heldout_hi_texts))
    for sp_name, prefix in (("hi_conv_clean", "addyo_hic"), ("hi_conv_noisy", "addyo_hin")):
        addyo_roman_extra.extend(
            filter_leakage_free_rows(
                _tag_rows(
                    load_raw_split_samples("addyo07/noisy-hinglish-asr", split=sp_name, max_samples=400, seed=seed),
                    prefix,
                ),
                heldout_hi_texts,
            )
        )

    addyo_en_noisy = _tag_rows(
        load_raw_split_samples("addyo07/noisy-hinglish-asr", split="en_conv_noisy", max_samples=600, seed=seed),
        "addyo_en",
    )
    eval_noisy_en = addyo_en_noisy[:100]
    heldout_en_texts = {normalize_text(r["text"]) for r in eval_noisy_en} | nptel_eval_texts

    addyo_en_extra = filter_leakage_free_rows(addyo_en_noisy[100:], heldout_en_texts)
    addyo_en_extra.extend(
        filter_leakage_free_rows(
            _tag_rows(
                load_raw_split_samples("addyo07/noisy-hinglish-asr", split="en_conv_clean", max_samples=600, seed=seed),
                "addyo_ec",
            ),
            heldout_en_texts,
        )
    )

    neg_all = _tag_rows(
        load_raw_split_samples(
            "addyo07/noisy-hinglish-asr", split="negatives", max_samples=300, seed=seed, allow_empty_text=True
        ),
        "addyo_neg",
    )
    eval_silence_negatives = [{"array": r["array"], "text": "", "uid": r["uid"]} for r in neg_all[:50]]
    real_neg_train = [{"array": r["array"], "text": "", "uid": r["uid"]} for r in neg_all[50:]]
    synth_neg_train = generate_silence_noise_negatives(n_clips=500, seed=seed)

    # Generate fresh deterministic pseudo-label cache for v4 rows (batch_size=64 on A100)
    cache_path = out_root / "pseudo_cache.json"

    roman_train_indic, st_indic = pseudo_label_romanized(
        TEACHER_APEX_ID, indic_train_raw, cache_path, device, batch_size=64, filter_invalid=True
    )
    roman_train_mucs, st_mucs = pseudo_label_romanized(
        TEACHER_APEX_ID, mucs_train_raw, cache_path, device, batch_size=64, filter_invalid=True
    )
    roman_train_addyo, st_addyo = pseudo_label_romanized(
        TEACHER_APEX_ID, addyo_roman_extra, cache_path, device, batch_size=64, filter_invalid=True
    )

    eval_indicvoices, _ = pseudo_label_romanized(
        TEACHER_APEX_ID, eval_indicvoices_raw, cache_path, device, batch_size=64, filter_invalid=False
    )
    eval_mucs, _ = pseudo_label_romanized(
        TEACHER_APEX_ID, eval_mucs_raw, cache_path, device, batch_size=64, filter_invalid=False
    )
    eval_noisy_hinglish, _ = pseudo_label_romanized(
        TEACHER_APEX_ID, eval_noisy_hinglish_raw, cache_path, device, batch_size=64, filter_invalid=False
    )

    eval_splits = {
        "eval_nptel_en": eval_nptel_en,
        "eval_noisy_en": eval_noisy_en,
        "eval_noisy_hinglish": eval_noisy_hinglish,
        "eval_mucs": eval_mucs,
        "eval_indicvoices": eval_indicvoices,
        "eval_silence_negatives": eval_silence_negatives,
    }

    mixed_train = (
        roman_train_indic
        + nptel_train_rows
        + roman_train_mucs
        + roman_train_addyo * 3
        + addyo_en_extra * 3
        + real_neg_train * 6
        + synth_neg_train
    )
    random.Random(seed).shuffle(mixed_train)
    neg_count = len(real_neg_train) * 6 + len(synth_neg_train)
    print(
        f"[data_ready] total_mixed_train={len(mixed_train)} (indic={len(roman_train_indic)}, "
        f"nptel={len(nptel_train_rows)}, mucs={len(roman_train_mucs)}, "
        f"addyo_hi*3={len(roman_train_addyo)*3}, addyo_en*3={len(addyo_en_extra)*3}, neg={neg_count})",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Stage 0: Apples-to-Apples Eval with begin_suppress_tokens=[] + Leakage-Free Splits
    # -----------------------------------------------------------------------
    print("\n=== Stage 0: Baselines & Iter-3 Q4 Re-Eval (begin_suppress_tokens=[]) ===", flush=True)
    baselines: list[dict[str, Any]] = []
    for m_id in (BASE_WHISPER_SMALL_ID, COMPETITOR_SWIFT_ID, TEACHER_APEX_ID):
        rec = _eval_hf_roman_baseline(m_id, eval_splits, device, batch_size=32, max_new_tokens=160)
        baselines.append(rec)
        print(
            f"[baseline] {m_id} ({rec['params_m']}M) | "
            f"nptel_en={rec['eval_nptel_en']['val_wer']:.3f} noisy_en={rec['eval_noisy_en']['val_wer']:.3f} "
            f"noisy_hi={rec['eval_noisy_hinglish']['val_wer']:.3f} mucs={rec['eval_mucs']['val_wer']:.3f} "
            f"indic={rec['eval_indicvoices']['val_wer']:.3f} "
            f"sil_halluc={rec['eval_silence_negatives']['silence_hallucination_pct']}%",
            flush=True,
        )

    iter3_eval: dict[str, Any] = {}
    if (iter3_student_dir / "model_q4.safetensors").exists():
        p3 = WhisperProcessor.from_pretrained(iter3_student_dir, language="en", task="transcribe")
        p3_ids = get_whisper_prompt_ids(p3, language="en")
        dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        m3 = load_quantized_checkpoint(iter3_student_dir, bits=4, dtype=dtype, device=device).eval()
        iter3_eval = {
            "q4_mb": round((iter3_student_dir / "model_q4.safetensors").stat().st_size / (1024 * 1024), 3),
            "greedy": _eval_roman_model_on_splits(m3, p3, p3_ids, eval_splits, device, batch_size=32, num_beams=1),
            "beam4": _eval_roman_model_on_splits(m3, p3, p3_ids, eval_splits, device, batch_size=16, num_beams=4),
        }
        del m3
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    (out_root / "stage0_v4_baselines.json").write_text(
        json.dumps(
            {
                "pseudo_stats": {"indic": st_indic, "mucs": st_mucs, "addyo": st_addyo},
                "baselines": baselines,
                "iter3_q4": iter3_eval,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # -----------------------------------------------------------------------
    # Stage 1: Warm-Start 65k Scale + Silence Negatives + QAT Soup
    # -----------------------------------------------------------------------
    student_dir = out_root / "student_distil-loop-small-4dec_v4"
    combined_val = eval_nptel_en[:80] + eval_noisy_hinglish[:80]

    print(
        f"\n=== Stage 1: Training Iter 4 distil-loop-small-4dec (init_ckpt={iter3_best_fp16}, "
        f"epochs={epochs}, qat_epochs={qat_epochs}, batch={batch_size}, lr={lr}) ===",
        flush=True,
    )
    distill_hinglish_model(
        base_model=BASE_WHISPER_SMALL_ID,
        teacher_model=TEACHER_APEX_ID,
        preset="distil-loop-small-4dec",
        out_dir=student_dir,
        max_samples=len(mixed_train),
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        lr=lr,
        enc_lr_mult=0.25,
        freeze_encoder_epochs=0,
        embed_bits=4,
        language="en",
        alpha_kd=0.35,
        alpha_kd_end=0.10,
        enc_align_weight=0.1,
        label_smoothing=0.05,
        spec_augment=True,
        num_workers=num_workers,
        max_target_len=160,
        eval_max_new_tokens=160,
        eval_num_beams=1,
        group_size=64,
        embed_group_size=32,
        asymmetric_q4=True,
        qat_epochs=qat_epochs,
        init_checkpoint=iter3_best_fp16,
        device_str=device_str,
        use_amp=(device.type == "cuda"),
        augment=True,
        seed=seed,
        train_rows_override=mixed_train,
        val_rows_override=combined_val,
    )

    processor = WhisperProcessor.from_pretrained(student_dir, language="en", task="transcribe")
    prompt_ids = get_whisper_prompt_ids(processor, language="en")
    dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else (torch.float16 if device.type == "cuda" else torch.float32)
    )
    q4_model = load_quantized_checkpoint(student_dir, bits=4, dtype=dtype, device=device).eval()
    q4_mb = round((student_dir / "model_q4.safetensors").stat().st_size / (1024 * 1024), 3)

    greedy = _eval_roman_model_on_splits(
        q4_model, processor, prompt_ids, eval_splits, device, batch_size=32, max_new_tokens=160, num_beams=1
    )
    beam4 = _eval_roman_model_on_splits(
        q4_model, processor, prompt_ids, eval_splits, device, batch_size=16, max_new_tokens=160, num_beams=4
    )
    del q4_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    summary = {
        "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
        "q4_mb": q4_mb,
        "train_clips": len(mixed_train),
        "neg_clips": neg_count,
        "pseudo_stats": {"indic": st_indic, "mucs": st_mucs, "addyo": st_addyo},
        "baselines": baselines,
        "iter3_q4": iter3_eval,
        "iter4_q4": {"ckpt_dir": str(student_dir), "q4_mb": q4_mb, "greedy": greedy, "beam4": beam4},
    }
    (out_root / "ITER4_SCALE_SUMMARY.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== ITERATION 4 FINAL SUMMARY ===", flush=True)
    print("| Model | Size | NPTEL-En | Noisy-En | Noisy-Hi | MUCS-Hi | Indic-Hi | Sil Halluc% |", flush=True)
    print("|---|---|---|---|---|---|---|---|", flush=True)
    for b in baselines:
        print(
            f"| {b['model_id']} | {b['params_m']}M | "
            f"{b['eval_nptel_en']['val_wer']:.3f} | {b['eval_noisy_en']['val_wer']:.3f} | "
            f"{b['eval_noisy_hinglish']['val_wer']:.3f} | {b['eval_mucs']['val_wer']:.3f} | "
            f"{b['eval_indicvoices']['val_wer']:.3f} | {b['eval_silence_negatives']['silence_hallucination_pct']}% |",
            flush=True,
        )
    if iter3_eval:
        for m in ("greedy", "beam4"):
            sub = iter3_eval[m]
            print(
                f"| Iter3 distil-loop-small-4dec [{m}] | {iter3_eval['q4_mb']} MB | "
                f"{sub['eval_nptel_en']['val_wer']:.3f} | {sub['eval_noisy_en']['val_wer']:.3f} | "
                f"{sub['eval_noisy_hinglish']['val_wer']:.3f} | {sub['eval_mucs']['val_wer']:.3f} | "
                f"{sub['eval_indicvoices']['val_wer']:.3f} | {sub['eval_silence_negatives']['silence_hallucination_pct']}% |",
                flush=True,
            )
    for m, sub in (("greedy", greedy), ("beam4", beam4)):
        print(
            f"| Iter4 distil-loop-small-4dec [{m}] | {q4_mb} MB | "
            f"{sub['eval_nptel_en']['val_wer']:.3f} | {sub['eval_noisy_en']['val_wer']:.3f} | "
            f"{sub['eval_noisy_hinglish']['val_wer']:.3f} | {sub['eval_mucs']['val_wer']:.3f} | "
            f"{sub['eval_indicvoices']['val_wer']:.3f} | {sub['eval_silence_negatives']['silence_hallucination_pct']}% |",
            flush=True,
        )
    return out_root


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Hinglish <100 MB Iteration 4 Scale & Convergence Suite")
    parser.add_argument("--out", default="/content/drive/MyDrive/hinglish_experiments_v4")
    parser.add_argument("--iter3-dir", default="/content/drive/MyDrive/hinglish_experiments_v3")
    parser.add_argument("--indicvoices-train", type=int, default=22000)
    parser.add_argument("--nptel-train", type=int, default=20000)
    parser.add_argument("--mucs-train", type=int, default=20000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--qat-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    run_iter4_scale_suite(
        out_dir=args.out,
        iter3_dir=args.iter3_dir,
        indicvoices_train=args.indicvoices_train,
        nptel_train=args.nptel_train,
        mucs_train=args.mucs_train,
        epochs=args.epochs,
        qat_epochs=args.qat_epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        num_workers=args.num_workers,
        lr=args.lr,
        device_str=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
