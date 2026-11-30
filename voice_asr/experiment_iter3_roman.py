"""Iteration 3 Romanized Hinglish + Indian English < 100 MB Distillation Suite."""

from __future__ import annotations

import argparse
import gc
import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import torch
from torch.utils.data import DataLoader
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from voice_asr.distill import cer, entity_accuracy, wer
from voice_asr.distill_hinglish import (
    INVALID_TEXT_LITERALS,
    WhisperDistillDataset,
    _resolve_device,
    collate_whisper_distill,
    distill_hinglish_model,
    get_whisper_prompt_ids,
    load_raw_split_samples,
)
from voice_asr.features import SAMPLE_RATE
from voice_asr.loop_whisper import load_quantized_checkpoint
from voice_asr.tokenizer import normalize_text

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
TEACHER_APEX_ID = "Oriserve/Whisper-Hindi2Hinglish-Apex"
COMPETITOR_SWIFT_ID = "Oriserve/Whisper-Hindi2Hinglish-Swift"
BASE_WHISPER_SMALL_ID = "openai/whisper-small"


def is_valid_romanized_hinglish(text: str, duration_s: float) -> bool:
    """Reject empty, literal-null/nan, Devanagari-leaking, looping, or runaway Romanized pseudo-labels."""
    s = str(text or "").strip()
    if len(s) < 2 or s.lower() in INVALID_TEXT_LITERALS:
        return False
    if _DEVANAGARI_RE.search(s):
        return False
    words = s.lower().split()
    if len(words) >= 6:
        trigrams = Counter(" ".join(words[i : i + 3]) for i in range(len(words) - 2))
        if trigrams and max(trigrams.values()) >= 3:
            return False
    max_chars = max(40, int(28.0 * max(0.5, float(duration_s))))
    if len(s) > max_chars:
        return False
    return True


def _select_winning_preset(preset_arg: str, iter2_summary_path: str | Path) -> str:
    if preset_arg != "auto":
        return preset_arg
    p = Path(iter2_summary_path)
    if not p.exists():
        return "distil-loop-small-4dec"
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        a_rec = data.get("run_a_4dec_g64_qat") or {}
        b_rec = data.get("run_b_2dec_e8_qat") or {}
        if not b_rec:
            return "distil-loop-small-4dec"

        def _score(rec: dict[str, Any]) -> float:
            mode = rec.get("beam4") or rec.get("greedy") or {}
            cw = float((mode.get("val_clean") or {}).get("val_wer", 9.9))
            nw = float((mode.get("val_noisy") or {}).get("val_wer", cw))
            return 0.5 * cw + 0.5 * nw

        return "distil-loop-small-2dec" if _score(b_rec) < _score(a_rec) else "distil-loop-small-4dec"
    except Exception:
        return "distil-loop-small-4dec"


@torch.no_grad()
def _eval_roman_model_on_splits(
    model: WhisperForConditionalGeneration,
    processor: WhisperProcessor,
    prompt_ids: list[int],
    splits: dict[str, list[dict[str, Any]]],
    device: torch.device,
    batch_size: int = 16,
    max_new_tokens: int = 160,
    num_beams: int = 1,
    no_repeat_ngram_size: int = 5,
) -> dict[str, Any]:
    """Evaluate WER, CER, entity acc, Devanagari leakage %, and silence hallucination %."""
    model.eval()
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.forced_decoder_ids = None
        model.generation_config.begin_suppress_tokens = []
    if getattr(model, "config", None) is not None:
        model.config.forced_decoder_ids = None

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
        refs: list[str] = []
        hyps: list[str] = []
        t0 = time.perf_counter()

        for batch in loader:
            feats = batch["student_features"].to(device=device, dtype=model.dtype)
            call_kw: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "forced_decoder_ids": None,
                "begin_suppress_tokens": [],
                "decoder_input_ids": (
                    torch.tensor([prompt_ids], dtype=torch.long, device=device).expand(feats.size(0), -1)
                ),
            }
            if no_repeat_ngram_size > 0:
                call_kw["no_repeat_ngram_size"] = no_repeat_ngram_size
            if num_beams > 1:
                call_kw["num_beams"] = num_beams
                call_kw["early_stopping"] = True
            gen_ids = model.generate(feats, **call_kw)
            decoded = processor.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            refs.extend(batch["texts"])
            hyps.extend(normalize_text(d) for d in decoded)

        elapsed = time.perf_counter() - t0
        n_total = max(1, len(hyps))
        deva_pct = round(100.0 * sum(1 for h in hyps if _DEVANAGARI_RE.search(h)) / float(n_total), 2)
        non_empty_pct = round(100.0 * sum(1 for h in hyps if h.strip()) / float(n_total), 2)

        if split_name == "eval_silence_negatives":
            out[split_name] = {
                "silence_hallucination_pct": non_empty_pct,
                "devanagari_leak_pct": deva_pct,
                "eval_seconds": round(elapsed, 2),
                "samples": [{"ref": r, "hyp": h} for r, h in zip(refs[:4], hyps[:4])],
            }
        else:
            out[split_name] = {
                "val_wer": round(wer(refs, hyps), 4),
                "val_cer": round(cer(refs, hyps), 4),
                "entity_acc": round(entity_accuracy(refs, hyps), 4),
                "devanagari_leak_pct": deva_pct,
                "eval_seconds": round(elapsed, 2),
                "samples": [{"ref": r, "hyp": h} for r, h in zip(refs[:4], hyps[:4])],
            }
    return out


def _eval_hf_roman_baseline(
    model_id: str,
    splits: dict[str, list[dict[str, Any]]],
    device: torch.device,
    batch_size: int = 16,
    max_new_tokens: int = 160,
) -> dict[str, Any]:
    dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else (torch.float16 if device.type == "cuda" else torch.float32)
    )
    processor = WhisperProcessor.from_pretrained(model_id, language="en", task="transcribe")
    prompt_ids = get_whisper_prompt_ids(processor, language="en")
    model = WhisperForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
    params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
    res = _eval_roman_model_on_splits(
        model, processor, prompt_ids, splits, device, batch_size=batch_size, max_new_tokens=max_new_tokens
    )
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"model_id": model_id, "language": "en", "params_m": params_m, "prompt_ids": prompt_ids, **res}


@torch.no_grad()
def pseudo_label_romanized(
    teacher_id: str,
    rows: list[dict[str, Any]],
    cache_path: Path,
    device: torch.device,
    batch_size: int = 32,
    max_new_tokens: int = 160,
    filter_invalid: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Pseudo-label rows into Romanized Hinglish via teacher and persist resumable cache."""
    cache: dict[str, str] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    missing = [r for r in rows if r["uid"] not in cache]
    if missing:
        print(f"[pseudo] teacher={teacher_id} cached={len(rows) - len(missing)} to_label={len(missing)}", flush=True)
        dtype = (
            torch.bfloat16
            if (device.type == "cuda" and torch.cuda.is_bf16_supported())
            else (torch.float16 if device.type == "cuda" else torch.float32)
        )
        processor = WhisperProcessor.from_pretrained(teacher_id, language="en", task="transcribe")
        prompt_ids = get_whisper_prompt_ids(processor, language="en")
        teacher = WhisperForConditionalGeneration.from_pretrained(teacher_id, torch_dtype=dtype).to(device).eval()
        if getattr(teacher, "generation_config", None) is not None:
            teacher.generation_config.forced_decoder_ids = None
        teacher.config.forced_decoder_ids = None

        labeled_since_save = 0
        for i in range(0, len(missing), batch_size):
            chunk = missing[i : i + batch_size]
            feats = processor.feature_extractor(
                [r["array"] for r in chunk], sampling_rate=SAMPLE_RATE, return_tensors="pt"
            ).input_features.to(device=device, dtype=dtype)
            dec_in = torch.tensor([prompt_ids], dtype=torch.long, device=device).expand(feats.size(0), -1)
            gen_ids = teacher.generate(
                feats,
                decoder_input_ids=dec_in,
                max_new_tokens=max_new_tokens,
                no_repeat_ngram_size=5,
                forced_decoder_ids=None,
            )
            decoded = processor.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            for row, txt in zip(chunk, decoded):
                cache[row["uid"]] = normalize_text(txt)
            labeled_since_save += len(chunk)
            if labeled_since_save >= 1000 or (i + len(chunk)) >= len(missing):
                cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
                labeled_since_save = 0
                print(f"[pseudo] progress {min(i + len(chunk), len(missing))}/{len(missing)}", flush=True)

        del teacher
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out: list[dict[str, Any]] = []
    rejected = 0
    for row in rows:
        roman_txt = cache.get(row["uid"], "")
        dur_s = len(row["array"]) / float(SAMPLE_RATE)
        if filter_invalid and not is_valid_romanized_hinglish(roman_txt, dur_s):
            rejected += 1
            continue
        rec = {"array": row["array"], "text": roman_txt, "orig_text": row.get("text", ""), "uid": row["uid"]}
        out.append(rec)

    stats = {"total": len(rows), "kept": len(out), "rejected": rejected}
    print(f"[pseudo_summary] filter={filter_invalid} stats={stats}", flush=True)
    return out, stats


def _tag_rows(rows: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
    return [{"array": r["array"], "text": r["text"], "uid": f"{prefix}_{i}"} for i, r in enumerate(rows)]


def _load_resume_state(
    out_root: Path, student_dir: Path
) -> tuple[list[dict[str, Any]] | None, Path | None, float]:
    """Load saved Stage 0 baselines and Stage 1 best_fp16/best_wer when resuming."""
    baselines: list[dict[str, Any]] | None = None
    b_path = out_root / "stage0_roman_baselines.json"
    if b_path.exists():
        try:
            raw_b = json.loads(b_path.read_text(encoding="utf-8")).get("baselines")
            if isinstance(raw_b, list) and raw_b:
                baselines = raw_b
        except Exception:
            baselines = None

    init_ckpt = student_dir / "best_fp16"
    if not init_ckpt.exists():
        init_ckpt = None

    prior_best_wer = float("inf")
    m_path = student_dir / "metrics.json"
    if m_path.exists():
        try:
            hist = json.loads(m_path.read_text(encoding="utf-8")).get("history") or []
            wers = [float(h["val_wer"]) for h in hist if isinstance(h, dict) and "val_wer" in h]
            if wers:
                prior_best_wer = min(wers)
        except Exception:
            prior_best_wer = float("inf")

    return baselines, init_ckpt, prior_best_wer


def run_iter3_roman_suite(
    out_dir: str | Path = "/content/drive/MyDrive/hinglish_experiments_v3",
    iter2_summary: str | Path = "/content/drive/MyDrive/hinglish_experiments_v2/ITER2_SUMMARY.json",
    preset: str = "auto",
    indicvoices_train: int = 8000,
    nptel_train: int = 8000,
    mucs_train: int = 6000,
    epochs: int = 6,
    qat_epochs: int = 2,
    batch_size: int = 16,
    grad_accum: int = 2,
    num_workers: int = 4,
    resume: bool = False,
    lr: float | None = None,
    alpha_kd: float | None = None,
    freeze_encoder_epochs: int | None = None,
    device_str: str = "auto",
    seed: int = 42,
) -> Path:
    """Run Stage 0 baselines and Stage 1 Romanized Hinglish + Indian English distillation."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(device_str)
    t_start = time.perf_counter()

    chosen_preset = _select_winning_preset(preset, iter2_summary)
    print(f"[config] chosen_preset={chosen_preset} base={BASE_WHISPER_SMALL_ID} teacher={TEACHER_APEX_ID}", flush=True)

    print("\n=== Loading 4-Domain Hinglish + Indian English Datasets ===", flush=True)
    indic_all = _tag_rows(
        load_raw_split_samples("SPRINGLab/IndicVoices-R_Hindi", split="train", max_samples=indicvoices_train + 150, seed=seed),
        "indic",
    )
    eval_indicvoices_raw = indic_all[:150]
    indic_train_raw = indic_all[150 : 150 + indicvoices_train]

    nptel_train_rows = _tag_rows(
        load_raw_split_samples("skbose/indian-english-nptel-test", split="train", max_samples=nptel_train, seed=seed),
        "nptel_tr",
    )
    eval_nptel_en = _tag_rows(
        load_raw_split_samples("skbose/indian-english-nptel-test", split="test", max_samples=150, seed=seed),
        "nptel_ev",
    )

    mucs_train_raw = _tag_rows(
        load_raw_split_samples("dianavdavidson/MUCS-Hinglish", split="train", max_samples=mucs_train, seed=seed),
        "mucs_tr",
    )
    eval_mucs_raw = _tag_rows(
        load_raw_split_samples("dianavdavidson/MUCS-Hinglish", split="test", max_samples=150, seed=seed),
        "mucs_ev",
    )

    addyo_noisy = _tag_rows(
        load_raw_split_samples("addyo07/noisy-hinglish-asr", split="hinglish_noisy", max_samples=600, seed=seed),
        "addyo_hn",
    )
    eval_noisy_hinglish_raw = addyo_noisy[:150]
    addyo_roman_extra = list(addyo_noisy[150:])

    addyo_clean = _tag_rows(
        load_raw_split_samples("addyo07/noisy-hinglish-asr", split="hinglish_clean", max_samples=600, seed=seed),
        "addyo_hc",
    )
    addyo_roman_extra.extend(addyo_clean[100:])

    for sp_name, prefix in (("hi_conv_clean", "addyo_hic"), ("hi_conv_noisy", "addyo_hin")):
        addyo_roman_extra.extend(
            _tag_rows(
                load_raw_split_samples("addyo07/noisy-hinglish-asr", split=sp_name, max_samples=380, seed=seed),
                prefix,
            )
        )

    addyo_en_noisy = _tag_rows(
        load_raw_split_samples("addyo07/noisy-hinglish-asr", split="en_conv_noisy", max_samples=600, seed=seed),
        "addyo_en",
    )
    eval_noisy_en = addyo_en_noisy[:100]
    addyo_en_extra = list(addyo_en_noisy[100:])
    addyo_en_extra.extend(
        _tag_rows(
            load_raw_split_samples("addyo07/noisy-hinglish-asr", split="en_conv_clean", max_samples=380, seed=seed),
            "addyo_ec",
        )
    )

    neg_all = _tag_rows(
        load_raw_split_samples(
            "addyo07/noisy-hinglish-asr", split="negatives", max_samples=200, seed=seed, allow_empty_text=True
        ),
        "addyo_neg",
    )
    eval_silence_negatives = [{"array": r["array"], "text": "", "uid": r["uid"]} for r in neg_all[:50]]
    neg_train = [{"array": r["array"], "text": "", "uid": r["uid"]} for r in neg_all[50:]]

    # Pseudo-label Indic/MUCS/Hinglish splits via Oriserve/Whisper-Hindi2Hinglish-Apex (with persistent cache)
    cache_path = out_root / "pseudo_cache.json"
    roman_train_indic, st_indic = pseudo_label_romanized(
        TEACHER_APEX_ID, indic_train_raw, cache_path, device, filter_invalid=True
    )
    roman_train_mucs, st_mucs = pseudo_label_romanized(
        TEACHER_APEX_ID, mucs_train_raw, cache_path, device, filter_invalid=True
    )
    roman_train_addyo, st_addyo = pseudo_label_romanized(
        TEACHER_APEX_ID, addyo_roman_extra, cache_path, device, filter_invalid=True
    )

    eval_indicvoices, _ = pseudo_label_romanized(
        TEACHER_APEX_ID, eval_indicvoices_raw, cache_path, device, filter_invalid=False
    )
    eval_mucs, _ = pseudo_label_romanized(
        TEACHER_APEX_ID, eval_mucs_raw, cache_path, device, filter_invalid=False
    )
    eval_noisy_hinglish, _ = pseudo_label_romanized(
        TEACHER_APEX_ID, eval_noisy_hinglish_raw, cache_path, device, filter_invalid=False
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
        + neg_train * 2
    )
    random.Random(seed).shuffle(mixed_train)
    print(
        f"[data_ready] total_mixed_train={len(mixed_train)} (indic={len(roman_train_indic)}, "
        f"nptel={len(nptel_train_rows)}, mucs={len(roman_train_mucs)}, "
        f"addyo_hi*3={len(roman_train_addyo)*3}, addyo_en*3={len(addyo_en_extra)*3}, neg*2={len(neg_train)*2})",
        flush=True,
    )

    if chosen_preset == "distil-loop-small-2dec":
        q_cfg = {"embed_bits": 8, "group_size": 64, "embed_group_size": 0, "asymmetric_q4": False}
    else:
        q_cfg = {"embed_bits": 4, "group_size": 64, "embed_group_size": 32, "asymmetric_q4": True}

    student_dir = out_root / f"student_{chosen_preset}_roman_qat"
    combined_val = eval_nptel_en[:80] + eval_noisy_hinglish[:80]

    cached_baselines, init_ckpt, prior_best_wer = (
        _load_resume_state(out_root, student_dir) if resume else (None, None, float("inf"))
    )

    # -----------------------------------------------------------------------
    # Stage 0: Romanized Hinglish + Indian English Baselines (lang=en, no initial_prompt)
    # -----------------------------------------------------------------------
    if cached_baselines is not None:
        baselines = cached_baselines
        print(f"\n=== Stage 0: Reused {len(baselines)} Baselines from stage0_roman_baselines.json ===", flush=True)
    else:
        print("\n=== Stage 0: Benchmarking Romanized Hinglish & Indian English Baselines ===", flush=True)
        baselines = []
        for m_id in (BASE_WHISPER_SMALL_ID, COMPETITOR_SWIFT_ID, TEACHER_APEX_ID):
            try:
                rec = _eval_hf_roman_baseline(m_id, eval_splits, device, batch_size=batch_size, max_new_tokens=160)
                baselines.append(rec)
                print(
                    f"[baseline] {m_id} ({rec['params_m']}M) | "
                    f"nptel_en={rec['eval_nptel_en']['val_wer']:.3f} noisy_en={rec['eval_noisy_en']['val_wer']:.3f} "
                    f"noisy_hi={rec['eval_noisy_hinglish']['val_wer']:.3f} mucs={rec['eval_mucs']['val_wer']:.3f} "
                    f"indic={rec['eval_indicvoices']['val_wer']:.3f} "
                    f"silence_halluc={rec['eval_silence_negatives']['silence_hallucination_pct']}%",
                    flush=True,
                )
            except Exception as exc:
                print(f"[warn] Baseline {m_id} failed: {exc}", flush=True)
                baselines.append({"model_id": m_id, "error": str(exc)})

        (out_root / "stage0_roman_baselines.json").write_text(
            json.dumps(
                {
                    "pseudo_stats": {"indic": st_indic, "mucs": st_mucs, "addyo": st_addyo},
                    "baselines": baselines,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    # -----------------------------------------------------------------------
    # Stage 1: Distill < 100 MB Romanized Hinglish + Indian English Student
    # -----------------------------------------------------------------------
    resuming_ckpt = init_ckpt is not None
    eff_lr = (1.5e-4 if resuming_ckpt else 2.5e-4) if lr is None else lr
    eff_alpha_kd = (0.33 if resuming_ckpt else 0.45) if alpha_kd is None else alpha_kd
    eff_freeze = (0 if resuming_ckpt else 1) if freeze_encoder_epochs is None else freeze_encoder_epochs

    print(
        f"\n=== Stage 1: Training {chosen_preset} (resume={resuming_ckpt}, init_ckpt={init_ckpt}, "
        f"prior_best_wer={prior_best_wer}, epochs={epochs}, qat_epochs={qat_epochs}, "
        f"lr={eff_lr}, alpha_kd={eff_alpha_kd}->0.15, freeze_enc={eff_freeze}, q_cfg={q_cfg}, val={len(combined_val)}) ===",
        flush=True,
    )
    distill_hinglish_model(
        base_model=BASE_WHISPER_SMALL_ID,
        teacher_model=TEACHER_APEX_ID,
        preset=chosen_preset,
        out_dir=student_dir,
        max_samples=len(mixed_train),
        epochs=epochs,
        batch_size=batch_size,
        grad_accum=grad_accum,
        lr=eff_lr,
        enc_lr_mult=0.25,
        freeze_encoder_epochs=eff_freeze,
        embed_bits=q_cfg["embed_bits"],
        language="en",
        alpha_kd=eff_alpha_kd,
        alpha_kd_end=0.15,
        enc_align_weight=0.1,
        label_smoothing=0.05,
        spec_augment=True,
        num_workers=num_workers,
        max_target_len=160,
        eval_max_new_tokens=160,
        eval_num_beams=1,
        group_size=q_cfg["group_size"],
        embed_group_size=q_cfg["embed_group_size"],
        asymmetric_q4=q_cfg["asymmetric_q4"],
        qat_epochs=qat_epochs,
        init_checkpoint=init_ckpt,
        initial_best_wer=prior_best_wer,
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
        q4_model, processor, prompt_ids, eval_splits, device, batch_size=batch_size, max_new_tokens=160, num_beams=1
    )
    beam4 = _eval_roman_model_on_splits(
        q4_model,
        processor,
        prompt_ids,
        eval_splits,
        device,
        batch_size=max(1, batch_size // 2),
        max_new_tokens=160,
        num_beams=4,
    )
    del q4_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    summary = {
        "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
        "chosen_preset": chosen_preset,
        "q4_mb": q4_mb,
        "q_cfg": q_cfg,
        "pseudo_stats": {"indic": st_indic, "mucs": st_mucs, "addyo": st_addyo},
        "baselines": baselines,
        "student_q4": {"ckpt_dir": str(student_dir), "q4_mb": q4_mb, "greedy": greedy, "beam4": beam4},
    }
    (out_root / "ITER3_ROMAN_SUMMARY.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== ITERATION 3 ROMANIZED HINGLISH SUMMARY ===", flush=True)
    print("| Model | Size | NPTEL-En | Noisy-En | Noisy-Hi | MUCS-Hi | Indic-Hi | Silence Halluc% |", flush=True)
    print("|---|---|---|---|---|---|---|---|", flush=True)
    for b in baselines:
        if "eval_nptel_en" not in b:
            continue
        print(
            f"| {b['model_id']} | {b['params_m']}M | "
            f"{b['eval_nptel_en']['val_wer']:.3f} | {b['eval_noisy_en']['val_wer']:.3f} | "
            f"{b['eval_noisy_hinglish']['val_wer']:.3f} | {b['eval_mucs']['val_wer']:.3f} | "
            f"{b['eval_indicvoices']['val_wer']:.3f} | {b['eval_silence_negatives']['silence_hallucination_pct']}% |",
            flush=True,
        )
    for mode_name, sub in (("greedy", greedy), ("beam4", beam4)):
        print(
            f"| Iter3 {chosen_preset} [{mode_name}] | {q4_mb} MB | "
            f"{sub['eval_nptel_en']['val_wer']:.3f} | {sub['eval_noisy_en']['val_wer']:.3f} | "
            f"{sub['eval_noisy_hinglish']['val_wer']:.3f} | {sub['eval_mucs']['val_wer']:.3f} | "
            f"{sub['eval_indicvoices']['val_wer']:.3f} | {sub['eval_silence_negatives']['silence_hallucination_pct']}% |",
            flush=True,
        )
    return out_root


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Hinglish <100 MB Iteration 3 Romanized Suite")
    parser.add_argument("--out", default="/content/drive/MyDrive/hinglish_experiments_v3")
    parser.add_argument("--iter2-summary", default="/content/drive/MyDrive/hinglish_experiments_v2/ITER2_SUMMARY.json")
    parser.add_argument(
        "--preset",
        default="auto",
        choices=["auto", "distil-loop-small-4dec", "distil-loop-small-2dec"],
    )
    parser.add_argument("--indicvoices-train", type=int, default=8000)
    parser.add_argument("--nptel-train", type=int, default=8000)
    parser.add_argument("--mucs-train", type=int, default=6000)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--qat-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="Reuse stage0 baselines and resume Stage 1 from best_fp16")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--alpha-kd", type=float, default=None)
    parser.add_argument("--freeze-encoder-epochs", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    run_iter3_roman_suite(
        out_dir=args.out,
        iter2_summary=args.iter2_summary,
        preset=args.preset,
        indicvoices_train=args.indicvoices_train,
        nptel_train=args.nptel_train,
        mucs_train=args.mucs_train,
        epochs=args.epochs,
        qat_epochs=args.qat_epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        num_workers=args.num_workers,
        resume=args.resume,
        lr=args.lr,
        alpha_kd=args.alpha_kd,
        freeze_encoder_epochs=args.freeze_encoder_epochs,
        device_str=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
