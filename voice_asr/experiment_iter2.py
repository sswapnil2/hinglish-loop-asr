"""Iteration 2 Hinglish < 100 MB Experiment Suite: Diagnostics, Mixed Data, Group-INT4 & QAT."""

from __future__ import annotations

import argparse
import gc
import json
import random
import tempfile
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
    load_raw_split_samples,
)
from voice_asr.loop_whisper import (
    LoopedWhisperForConditionalGeneration,
    load_quantized_checkpoint,
    save_quantized_checkpoint,
)


def _eval_model_on_splits(
    model: WhisperForConditionalGeneration,
    processor: WhisperProcessor,
    prompt_ids: list[int],
    splits: dict[str, list[dict[str, Any]]],
    device: torch.device,
    batch_size: int = 16,
    max_new_tokens: int = 224,
    num_beams: int = 1,
    no_repeat_ngram_size: int = 5,
) -> dict[str, Any]:
    pad_id = int(model.config.decoder_start_token_id or processor.tokenizer.pad_token_id)
    collate_fn = lambda b: collate_whisper_distill(b, pad_token_id=pad_id)
    out: dict[str, Any] = {}
    for split_name, rows in splits.items():
        if not rows:
            continue
        ds = WhisperDistillDataset(
            rows,
            processor.tokenizer,
            processor.feature_extractor,
            None,
            max_target_len=max_new_tokens + 32,
            prompt_ids=prompt_ids,
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
        out[split_name] = evaluate_loop_whisper(
            model,
            loader,
            processor.tokenizer,
            device,
            max_new_tokens=max_new_tokens,
            prompt_ids=prompt_ids,
            num_beams=num_beams,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )
    return out


def _eval_hf_baseline(
    model_id: str,
    language: str,
    splits: dict[str, list[dict[str, Any]]],
    device: torch.device,
    batch_size: int = 16,
    max_new_tokens: int = 224,
) -> dict[str, Any]:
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

    params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
    res = _eval_model_on_splits(
        model, processor, prompt_ids, splits, device, batch_size=batch_size, max_new_tokens=max_new_tokens
    )
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "language": language,
        "params_m": params_m,
        "prompt_ids": prompt_ids,
        **res,
    }


def _eval_q4_greedy_and_beam(
    ckpt_dir: Path,
    language: str,
    splits: dict[str, list[dict[str, Any]]],
    device: torch.device,
    batch_size: int = 16,
    max_new_tokens: int = 224,
) -> dict[str, Any]:
    processor = WhisperProcessor.from_pretrained(ckpt_dir, language=language, task="transcribe")
    prompt_ids = get_whisper_prompt_ids(processor, language=language)
    dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else (torch.float16 if device.type == "cuda" else torch.float32)
    )
    q4_model = load_quantized_checkpoint(ckpt_dir, bits=4, dtype=dtype, device=device).eval()
    q4_mb = round((ckpt_dir / "model_q4.safetensors").stat().st_size / (1024 * 1024), 3)

    greedy = _eval_model_on_splits(
        q4_model,
        processor,
        prompt_ids,
        splits,
        device,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        num_beams=1,
        no_repeat_ngram_size=5,
    )
    beam4 = _eval_model_on_splits(
        q4_model,
        processor,
        prompt_ids,
        splits,
        device,
        batch_size=max(1, batch_size // 2),
        max_new_tokens=max_new_tokens,
        num_beams=4,
        no_repeat_ngram_size=5,
    )
    del q4_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "ckpt_dir": str(ckpt_dir),
        "q4_mb": q4_mb,
        "greedy": greedy,
        "beam4": beam4,
    }


def _build_iter2_splits(
    agarwal_train: int,
    val_clean: int,
    val_noisy: int,
    val_addyo_clean: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Build zero-leakage mixed clean+noisy train set + 3 held-out Hinglish eval splits."""
    total_agarwal = agarwal_train + val_clean
    ag_train, ag_val = load_hinglish_samples(
        source="agarwalayushi/hinglish",
        split="train",
        max_samples=total_agarwal,
        val_ratio=val_clean / float(max(1, total_agarwal)),
        seed=seed,
    )
    train_main = ag_train[:agarwal_train]
    val_clean_rows = ag_val[:val_clean]

    extra_train: list[dict[str, Any]] = []
    val_noisy_rows: list[dict[str, Any]] = []
    val_addyo_clean_rows: list[dict[str, Any]] = []

    try:
        noisy_all = load_raw_split_samples(
            "addyo07/noisy-hinglish-asr", split="hinglish_noisy", max_samples=600, seed=seed
        )
        val_noisy_rows = noisy_all[:val_noisy]
        extra_train.extend(noisy_all[val_noisy:])

        clean_all = load_raw_split_samples(
            "addyo07/noisy-hinglish-asr", split="hinglish_clean", max_samples=600, seed=seed
        )
        val_addyo_clean_rows = clean_all[:val_addyo_clean]
        extra_train.extend(clean_all[val_addyo_clean:])

        for extra_split in ("hi_conv_clean", "hi_conv_noisy", "en_conv_noisy"):
            try:
                rows = load_raw_split_samples(
                    "addyo07/noisy-hinglish-asr", split=extra_split, max_samples=380, seed=seed
                )
                extra_train.extend(rows)
            except Exception as exc:
                print(f"[warn] Could not load split {extra_split}: {exc}", flush=True)
    except Exception as exc:
        print(f"[warn] Could not load addyo07/noisy-hinglish-asr: {exc}", flush=True)

    mixed_train = list(train_main) + extra_train * 3
    random.Random(seed).shuffle(mixed_train)

    eval_splits = {
        "val_clean": val_clean_rows,
        "val_noisy": val_noisy_rows,
        "val_addyo_clean": val_addyo_clean_rows,
    }
    print(
        f"[data] agarwal_train={len(train_main)} extra_unique={len(extra_train)} mixed_train={len(mixed_train)} | "
        f"val_clean={len(val_clean_rows)} val_noisy={len(val_noisy_rows)} val_addyo_clean={len(val_addyo_clean_rows)}",
        flush=True,
    )
    return mixed_train, eval_splits


def _pick_lowest_composite(records: list[dict[str, Any]], candidates: set[str]) -> dict[str, Any]:
    pool = [r for r in records if r.get("model_id") in candidates and "val_clean" in r]
    if not pool:
        pool = [r for r in records if "val_clean" in r]

    def _score(r: dict[str, Any]) -> float:
        cw = float(r["val_clean"]["val_wer"])
        nw = float(r["val_noisy"]["val_wer"]) if "val_noisy" in r else cw
        return 0.5 * cw + 0.5 * nw

    return min(pool, key=_score)


def run_iter2_suite(
    out_dir: str | Path = "/content/drive/MyDrive/hinglish_experiments_v2",
    iter1_dir: str | Path = "/content/drive/MyDrive/hinglish_experiments/exp_a_distil_loop_small",
    agarwal_train: int = 20000,
    val_clean: int = 200,
    val_noisy: int = 150,
    val_addyo_clean: int = 100,
    epochs: int = 6,
    qat_epochs: int = 2,
    batch_size: int = 16,
    grad_accum: int = 2,
    num_workers: int = 4,
    device_str: str = "auto",
    seed: int = 42,
) -> Path:
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(device_str)
    t_start = time.perf_counter()

    mixed_train, eval_splits = _build_iter2_splits(
        agarwal_train=agarwal_train,
        val_clean=val_clean,
        val_noisy=val_noisy,
        val_addyo_clean=val_addyo_clean,
        seed=seed,
    )

    # -----------------------------------------------------------------------
    # Stage 0: Diagnostics (Iter 1 Re-Eval + Group-Q4 Check + 4 Baselines)
    # -----------------------------------------------------------------------
    print("\n=== Stage 0: Iter-1 Re-Eval & Baseline Shootout (max_new_tokens=224) ===", flush=True)
    iter1_path = Path(iter1_dir)
    iter1_reval: dict[str, Any] = {}
    if (iter1_path / "best_fp16").exists():
        try:
            proc1 = WhisperProcessor.from_pretrained(iter1_path, language="hi", task="transcribe")
            p1_ids = get_whisper_prompt_ids(proc1, language="hi")
            dtype = (
                torch.bfloat16
                if (device.type == "cuda" and torch.cuda.is_bf16_supported())
                else (torch.float16 if device.type == "cuda" else torch.float32)
            )
            m_fp16 = LoopedWhisperForConditionalGeneration.from_pretrained(iter1_path / "best_fp16", torch_dtype=dtype).to(device).eval()
            iter1_reval["fp16_224"] = _eval_model_on_splits(
                m_fp16, proc1, p1_ids, eval_splits, device, batch_size=batch_size, max_new_tokens=224
            )
            if (iter1_path / "model_q4.safetensors").exists():
                m_old_q4 = load_quantized_checkpoint(iter1_path, bits=4, dtype=dtype, device=device).eval()
                iter1_reval["old_rowwise_q4_224"] = _eval_model_on_splits(
                    m_old_q4, proc1, p1_ids, eval_splits, device, batch_size=batch_size, max_new_tokens=224
                )
                del m_old_q4
            with tempfile.TemporaryDirectory() as tmpd:
                p_g64 = save_quantized_checkpoint(
                    m_fp16, tmpd, bits=4, embed_bits=4, group_size=64, embed_group_size=32, asymmetric=True
                )
                m_g64 = load_quantized_checkpoint(tmpd, bits=4, dtype=dtype, device=device).eval()
                iter1_reval["new_g64_q4_mb"] = round(p_g64.stat().st_size / (1024 * 1024), 3)
                iter1_reval["new_g64_q4_224"] = _eval_model_on_splits(
                    m_g64, proc1, p1_ids, eval_splits, device, batch_size=batch_size, max_new_tokens=224
                )
                del m_g64
            del m_fp16
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            (out_root / "stage0_iter1_reval.json").write_text(
                json.dumps(iter1_reval, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print("[stage0_iter1_reval]", json.dumps({k: v.get("val_clean", {}).get("val_wer") if isinstance(v, dict) else v for k, v in iter1_reval.items()}), flush=True)
        except Exception as exc:
            print(f"[warn] Iter-1 re-eval skipped: {exc}", flush=True)

    baseline_specs = [
        ("openai/whisper-small", "hi"),
        ("vasista22/whisper-hindi-small", "hi"),
        ("openai/whisper-large-v3-turbo", "hi"),
        ("ARTPARK-IISc/whisper-large-v3-vaani-hindi", "hi"),
    ]
    baselines: list[dict[str, Any]] = []
    for m_id, lang in baseline_specs:
        try:
            rec = _eval_hf_baseline(m_id, lang, eval_splits, device, batch_size=batch_size, max_new_tokens=224)
            baselines.append(rec)
            print(
                f"[baseline] {m_id} | clean={rec['val_clean']['val_wer']:.3f} "
                f"noisy={rec.get('val_noisy', {}).get('val_wer', 'n/a')} "
                f"addyo_clean={rec.get('val_addyo_clean', {}).get('val_wer', 'n/a')}",
                flush=True,
            )
        except Exception as exc:
            print(f"[warn] Baseline {m_id} failed: {exc}", flush=True)
            baselines.append({"model_id": m_id, "language": lang, "error": str(exc)})

    best_base_rec = _pick_lowest_composite(baselines, {"openai/whisper-small", "vasista22/whisper-hindi-small"})
    best_teacher_rec = _pick_lowest_composite(
        baselines, {"openai/whisper-large-v3-turbo", "ARTPARK-IISc/whisper-large-v3-vaani-hindi"}
    )
    best_base = best_base_rec["model_id"]
    best_teacher = best_teacher_rec["model_id"]
    print(f"[selected] best_base={best_base} | best_teacher={best_teacher}", flush=True)

    (out_root / "stage0_diagnostics.json").write_text(
        json.dumps(
            {
                "iter1_reval": iter1_reval,
                "baselines": baselines,
                "selected_base": best_base,
                "selected_teacher": best_teacher,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    val_for_loop = eval_splits["val_clean"]

    # -----------------------------------------------------------------------
    # Stage 1: Run A — distil-loop-small-4dec (asym_g64 + asym_g32 embed, QAT)
    # -----------------------------------------------------------------------
    print("\n=== Stage 1: Run A (distil-loop-small-4dec, asym_g64+g32, QAT) ===", flush=True)
    run_a_dir = out_root / "run_a_4dec_g64_qat"
    distill_hinglish_model(
        base_model=best_base,
        teacher_model=best_teacher,
        preset="distil-loop-small-4dec",
        out_dir=run_a_dir,
        max_samples=len(mixed_train),
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        lr=2.5e-4,
        enc_lr_mult=0.2,
        freeze_encoder_epochs=1,
        embed_bits=4,
        language="hi",
        alpha_kd=0.40,
        alpha_kd_end=0.08,
        enc_align_weight=0.1,
        label_smoothing=0.05,
        spec_augment=True,
        num_workers=num_workers,
        max_target_len=256,
        eval_max_new_tokens=224,
        eval_num_beams=1,
        group_size=64,
        embed_group_size=32,
        asymmetric_q4=True,
        qat_epochs=qat_epochs,
        device_str=device_str,
        use_amp=(device.type == "cuda"),
        augment=True,
        seed=seed,
        train_rows_override=mixed_train,
        val_rows_override=val_for_loop,
    )
    run_a_eval = _eval_q4_greedy_and_beam(
        run_a_dir, "hi", eval_splits, device, batch_size=batch_size, max_new_tokens=224
    )

    partial_summary = {
        "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
        "selected_base": best_base,
        "selected_teacher": best_teacher,
        "iter1_reval": iter1_reval,
        "baselines": baselines,
        "run_a_4dec_g64_qat": run_a_eval,
    }
    (out_root / "ITER2_SUMMARY.json").write_text(
        json.dumps(partial_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # -----------------------------------------------------------------------
    # Stage 2: Run B — distil-loop-small-2dec (sym_g64 + INT8 embed, QAT)
    # -----------------------------------------------------------------------
    print("\n=== Stage 2: Run B (distil-loop-small-2dec, sym_g64+INT8 embed, QAT) ===", flush=True)
    run_b_dir = out_root / "run_b_2dec_e8_qat"
    distill_hinglish_model(
        base_model=best_base,
        teacher_model=best_teacher,
        preset="distil-loop-small-2dec",
        out_dir=run_b_dir,
        max_samples=len(mixed_train),
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        lr=2.5e-4,
        enc_lr_mult=0.2,
        freeze_encoder_epochs=1,
        embed_bits=8,
        language="hi",
        alpha_kd=0.40,
        alpha_kd_end=0.08,
        enc_align_weight=0.1,
        label_smoothing=0.05,
        spec_augment=True,
        num_workers=num_workers,
        max_target_len=256,
        eval_max_new_tokens=224,
        eval_num_beams=1,
        group_size=64,
        embed_group_size=0,
        asymmetric_q4=False,
        qat_epochs=qat_epochs,
        device_str=device_str,
        use_amp=(device.type == "cuda"),
        augment=True,
        seed=seed,
        train_rows_override=mixed_train,
        val_rows_override=val_for_loop,
    )
    run_b_eval = _eval_q4_greedy_and_beam(
        run_b_dir, "hi", eval_splits, device, batch_size=batch_size, max_new_tokens=224
    )

    final_summary = {
        "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
        "selected_base": best_base,
        "selected_teacher": best_teacher,
        "iter1_reval": iter1_reval,
        "baselines": baselines,
        "run_a_4dec_g64_qat": run_a_eval,
        "run_b_2dec_e8_qat": run_b_eval,
    }
    (out_root / "ITER2_SUMMARY.json").write_text(
        json.dumps(final_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== ITERATION 2 FINAL SUMMARY ===", flush=True)
    print("| Model | Size | Clean WER | Noisy WER | Addyo-Clean WER |", flush=True)
    print("|---|---|---|---|---|", flush=True)
    for b in baselines:
        if "val_clean" not in b:
            continue
        print(
            f"| {b['model_id']} | {b['params_m']}M | {b['val_clean']['val_wer']:.3f} | "
            f"{b.get('val_noisy', {}).get('val_wer', 'n/a')} | {b.get('val_addyo_clean', {}).get('val_wer', 'n/a')} |",
            flush=True,
        )
    for name, ev in (("Run A 4dec (Q4+QAT)", run_a_eval), ("Run B 2dec (Q4+E8+QAT)", run_b_eval)):
        for mode in ("greedy", "beam4"):
            sub = ev[mode]
            print(
                f"| {name} [{mode}] | {ev['q4_mb']} MB | "
                f"{sub.get('val_clean', {}).get('val_wer', 'n/a')} | "
                f"{sub.get('val_noisy', {}).get('val_wer', 'n/a')} | "
                f"{sub.get('val_addyo_clean', {}).get('val_wer', 'n/a')} |",
                flush=True,
            )
    return out_root


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Hinglish <100 MB Iteration 2 Suite")
    parser.add_argument("--out", default="/content/drive/MyDrive/hinglish_experiments_v2")
    parser.add_argument("--iter1-dir", default="/content/drive/MyDrive/hinglish_experiments/exp_a_distil_loop_small")
    parser.add_argument("--agarwal-train", type=int, default=20000)
    parser.add_argument("--val-clean", type=int, default=200)
    parser.add_argument("--val-noisy", type=int, default=150)
    parser.add_argument("--val-addyo-clean", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--qat-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    run_iter2_suite(
        out_dir=args.out,
        iter1_dir=args.iter1_dir,
        agarwal_train=args.agarwal_train,
        val_clean=args.val_clean,
        val_noisy=args.val_noisy,
        val_addyo_clean=args.val_addyo_clean,
        epochs=args.epochs,
        qat_epochs=args.qat_epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        num_workers=args.num_workers,
        device_str=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
