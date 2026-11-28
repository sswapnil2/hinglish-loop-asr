"""Controlled Hinglish <100 MB architecture & distillation experiment suite for Colab Pro."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Sequence

import torch
from torch.utils.data import DataLoader
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from voice_asr.distill_hinglish import (
    WhisperDistillDataset,
    _resolve_device,
    collate_whisper_distill,
    distill_hinglish_model,
    evaluate_loop_whisper,
    get_whisper_prompt_ids,
    load_hinglish_samples,
)
from voice_asr.loop_whisper import load_quantized_checkpoint


@torch.no_grad()
def _eval_hf_whisper_model(
    model_id: str,
    val_rows: list[dict[str, Any]],
    noisy_rows: list[dict[str, Any]],
    language: str,
    device: torch.device,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Evaluate a standard HuggingFace Whisper model on clean & noisy Hinglish splits."""
    dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else (torch.float16 if device.type == "cuda" else torch.float32)
    )
    lang_arg = None if language.lower() == "none" else language
    processor = (
        WhisperProcessor.from_pretrained(model_id, language=lang_arg, task="transcribe")
        if lang_arg
        else WhisperProcessor.from_pretrained(model_id)
    )
    prompt_ids = get_whisper_prompt_ids(processor, language=language)

    model = WhisperForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None

    pad_id = int(model.config.decoder_start_token_id or processor.tokenizer.pad_token_id)
    collate_fn = lambda b: collate_whisper_distill(b, pad_token_id=pad_id)

    val_ds = WhisperDistillDataset(
        val_rows, processor.tokenizer, processor.feature_extractor, None, prompt_ids=prompt_ids
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    clean_res = evaluate_loop_whisper(model, val_loader, processor.tokenizer, device, prompt_ids=prompt_ids)

    noisy_res: dict[str, Any] = {}
    if noisy_rows:
        noisy_ds = WhisperDistillDataset(
            noisy_rows, processor.tokenizer, processor.feature_extractor, None, prompt_ids=prompt_ids
        )
        noisy_loader = DataLoader(noisy_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
        noisy_res = evaluate_loop_whisper(model, noisy_loader, processor.tokenizer, device, prompt_ids=prompt_ids)

    params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "language": language,
        "params_m": params_m,
        "prompt_ids": prompt_ids,
        "in_domain": clean_res,
        "noisy": noisy_res,
    }


def _eval_q4_student(
    ckpt_dir: Path,
    base_model: str,
    language: str,
    val_rows: list[dict[str, Any]],
    noisy_rows: list[dict[str, Any]],
    device: torch.device,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Evaluate a reloaded <100 MB Q4 LoopedWhisper checkpoint on both splits."""
    lang_arg = None if language.lower() == "none" else language
    processor = (
        WhisperProcessor.from_pretrained(ckpt_dir, language=lang_arg, task="transcribe")
        if lang_arg
        else WhisperProcessor.from_pretrained(ckpt_dir)
    )
    prompt_ids = get_whisper_prompt_ids(processor, language=language)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    q4_model = load_quantized_checkpoint(ckpt_dir, bits=4, dtype=dtype, device=device).eval()

    pad_id = int(q4_model.config.decoder_start_token_id or processor.tokenizer.pad_token_id)
    collate_fn = lambda b: collate_whisper_distill(b, pad_token_id=pad_id)

    val_ds = WhisperDistillDataset(
        val_rows, processor.tokenizer, processor.feature_extractor, None, prompt_ids=prompt_ids
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    in_domain = evaluate_loop_whisper(q4_model, val_loader, processor.tokenizer, device, prompt_ids=prompt_ids)

    noisy_res: dict[str, Any] = {}
    if noisy_rows:
        noisy_ds = WhisperDistillDataset(
            noisy_rows, processor.tokenizer, processor.feature_extractor, None, prompt_ids=prompt_ids
        )
        noisy_loader = DataLoader(noisy_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
        noisy_res = evaluate_loop_whisper(q4_model, noisy_loader, processor.tokenizer, device, prompt_ids=prompt_ids)

    q4_mb = round((ckpt_dir / "model_q4.safetensors").stat().st_size / (1024 * 1024), 3)
    del q4_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "ckpt_dir": str(ckpt_dir),
        "q4_mb": q4_mb,
        "in_domain": in_domain,
        "noisy": noisy_res,
    }


def run_experiment_suite(
    out_dir: str | Path = "/content/drive/MyDrive/hinglish_experiments",
    max_train_samples: int = 8000,
    val_samples: int = 120,
    noisy_samples: int = 80,
    epochs: int = 5,
    batch_size: int = 8,
    grad_accum: int = 2,
    device_str: str = "auto",
    seed: int = 42,
) -> Path:
    """Run Phase 1 (Baselines), Phase 2 (distil-loop-small), and Phase 3 (small-under100mb)."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(device_str)
    t_start = time.perf_counter()

    print("=== Loading Shared Hinglish Datasets ===", flush=True)
    total_agarwal = max_train_samples + val_samples
    all_train, all_val = load_hinglish_samples(
        source="agarwalayushi/hinglish",
        split="train",
        max_samples=total_agarwal,
        val_ratio=val_samples / float(max(1, total_agarwal)),
        seed=seed,
    )
    train_rows = all_train[:max_train_samples]
    val_rows = all_val[:val_samples]

    noisy_rows: list[dict[str, Any]] = []
    try:
        n_tr, n_va = load_hinglish_samples(
            source="addyo07/noisy-hinglish-asr",
            split="hinglish_noisy",
            max_samples=noisy_samples,
            val_ratio=0.5,
            seed=seed,
        )
        noisy_rows = (n_tr + n_va)[:noisy_samples]
    except Exception as exc:
        print(f"[warn] Could not load addyo07/noisy-hinglish-asr: {exc}", flush=True)

    print(
        f"[data] train={len(train_rows)} in_domain_val={len(val_rows)} noisy_val={len(noisy_rows)}",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Phase 1: Baselines & Teacher Selection
    # -----------------------------------------------------------------------
    print("\n=== Phase 1: Evaluating Baselines & Selecting Best Teacher ===", flush=True)
    baseline_specs = [
        ("openai/whisper-small", "hi"),
        ("openai/whisper-large-v3-turbo", "hi"),
        ("hinglish-asr-dataset/whisper-large-v3-hinglish-v2", "hi"),
        ("hinglish-asr-dataset/whisper-large-v3-hinglish-v2", "none"),
    ]
    baselines: list[dict[str, Any]] = []
    for m_id, lang in baseline_specs:
        res = _eval_hf_whisper_model(m_id, val_rows, noisy_rows, lang, device, batch_size=batch_size)
        baselines.append(res)
        print(
            f"[baseline] {m_id} (lang={lang}) | params={res['params_m']}M | "
            f"val_wer={res['in_domain']['val_wer']:.3f} val_cer={res['in_domain']['val_cer']:.3f} | "
            f"noisy_wer={res['noisy'].get('val_wer', 'n/a')}",
            flush=True,
        )
        for idx, s in enumerate(res["in_domain"]["samples"][:2]):
            print(f"   sample[{idx}] ref={s['ref']!r} | hyp={s['hyp']!r}", flush=True)

    (out_root / "baselines.json").write_text(json.dumps(baselines, indent=2, ensure_ascii=False), encoding="utf-8")

    # Auto-select lowest-WER teacher (excluding whisper-small student base)
    teacher_candidates = [b for b in baselines if b["model_id"] != "openai/whisper-small"]
    best_teacher_rec = min(teacher_candidates, key=lambda b: b["in_domain"]["val_wer"])
    best_teacher = best_teacher_rec["model_id"]
    best_lang = best_teacher_rec["language"]
    print(
        f"\n[teacher_selected] {best_teacher} (lang={best_lang}, "
        f"val_wer={best_teacher_rec['in_domain']['val_wer']:.3f})",
        flush=True,
    )
    if best_teacher_rec["in_domain"]["val_wer"] > 0.70:
        print(
            "[warn] Even the best teacher has val_wer > 0.70 on agarwalayushi/hinglish; "
            "scripts or transcripts in this split may be noisy/mixed.",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Phase 2: Experiment A (Intact 12-Layer Encoder + 3->5 Looped Decoder)
    # -----------------------------------------------------------------------
    print("\n=== Phase 2: Experiment A (distil-loop-small: 12 intact enc + 3->5 looped dec) ===", flush=True)
    exp_a_dir = out_root / "exp_a_distil_loop_small"
    distill_hinglish_model(
        base_model="openai/whisper-small",
        teacher_model=best_teacher,
        preset="distil-loop-small",
        out_dir=exp_a_dir,
        max_samples=max_train_samples,
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        lr=3e-4,
        enc_lr_mult=0.15,
        freeze_encoder_epochs=1,
        embed_bits=4,
        language=best_lang if best_lang != "none" else "hi",
        device_str=device_str,
        use_amp=(device.type == "cuda"),
        augment=True,
        seed=seed,
        train_rows_override=train_rows,
        val_rows_override=val_rows,
    )
    exp_a_eval = _eval_q4_student(
        exp_a_dir,
        "openai/whisper-small",
        best_lang if best_lang != "none" else "hi",
        val_rows,
        noisy_rows,
        device,
        batch_size=batch_size,
    )

    # -----------------------------------------------------------------------
    # Phase 3: Experiment B (Pruned & Looped Encoder 5->11 + 3->5 Looped Decoder)
    # -----------------------------------------------------------------------
    print("\n=== Phase 3: Experiment B (small-under100mb: 5->11 looped enc + 3->5 looped dec) ===", flush=True)
    exp_b_dir = out_root / "exp_b_small_under100mb"
    distill_hinglish_model(
        base_model="openai/whisper-small",
        teacher_model=best_teacher,
        preset="small-under100mb",
        out_dir=exp_b_dir,
        max_samples=max_train_samples,
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        lr=2e-4,
        enc_lr_mult=1.0,
        freeze_encoder_epochs=0,
        embed_bits=8,
        language=best_lang if best_lang != "none" else "hi",
        device_str=device_str,
        use_amp=(device.type == "cuda"),
        augment=True,
        seed=seed,
        train_rows_override=train_rows,
        val_rows_override=val_rows,
    )
    exp_b_eval = _eval_q4_student(
        exp_b_dir,
        "openai/whisper-small",
        best_lang if best_lang != "none" else "hi",
        val_rows,
        noisy_rows,
        device,
        batch_size=batch_size,
    )

    summary_payload = {
        "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
        "selected_teacher": {"model_id": best_teacher, "language": best_lang},
        "baselines": baselines,
        "exp_a_distil_loop_small_q4": exp_a_eval,
        "exp_b_small_under100mb_q4": exp_b_eval,
    }
    (out_root / "EXPERIMENT_SUMMARY.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== FINAL EXPERIMENT SUMMARY ===", flush=True)
    print(f"| Model | Size / Params | Clean Hinglish WER | Clean CER | Noisy Hinglish WER |", flush=True)
    print(f"|---|---|---|---|---|", flush=True)
    for b in baselines:
        print(
            f"| {b['model_id']} (lang={b['language']}) | {b['params_m']}M | "
            f"{b['in_domain']['val_wer']:.3f} | {b['in_domain']['val_cer']:.3f} | "
            f"{b['noisy'].get('val_wer', 'n/a')} |",
            flush=True,
        )
    for label, ev in (("Exp A: distil-loop-small (Q4)", exp_a_eval), ("Exp B: small-under100mb (Q4)", exp_b_eval)):
        print(
            f"| {label} | {ev['q4_mb']} MB | "
            f"{ev['in_domain']['val_wer']:.3f} | {ev['in_domain']['val_cer']:.3f} | "
            f"{ev['noisy'].get('val_wer', 'n/a')} |",
            flush=True,
        )
    return out_root


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Hinglish <100 MB Experiment Suite")
    parser.add_argument("--out", default="/content/drive/MyDrive/hinglish_experiments")
    parser.add_argument("--max-train-samples", type=int, default=8000)
    parser.add_argument("--val-samples", type=int, default=120)
    parser.add_argument("--noisy-samples", type=int, default=80)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    run_experiment_suite(
        out_dir=args.out,
        max_train_samples=args.max_train_samples,
        val_samples=args.val_samples,
        noisy_samples=args.noisy_samples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        device_str=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
