"""Iteration 5: Production Generalization — Prompt Conditioning, Dual-Teacher KD & Workplace Coverage."""

from __future__ import annotations

import argparse
import asyncio
import gc
import io
import json
import random
import shutil
import subprocess
import tarfile
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from transformers import WhisperProcessor

from voice_asr.distill import cer, entity_accuracy, wer
from voice_asr.distill_hinglish import (
    _extract_content_words,
    _resample_np,
    _resolve_device,
    build_prompt_vocab_pool,
    distill_hinglish_model,
    get_prev_token_id,
    get_whisper_prompt_ids,
    load_raw_split_samples,
    sample_prompt_hint,
)
from voice_asr.experiment_iter3_roman import (
    _DEVANAGARI_RE,
    BASE_WHISPER_SMALL_ID,
    TEACHER_APEX_ID,
    _eval_roman_model_on_splits,
    _tag_rows,
    pseudo_label_romanized,
)
from voice_asr.experiment_iter4_scale import (
    filter_leakage_free_rows,
    generate_silence_noise_negatives,
)
from voice_asr.features import SAMPLE_RATE
from voice_asr.loop_whisper import load_quantized_checkpoint
from voice_asr.tokenizer import normalize_text

EN_TEACHER_TURBO_ID = "openai/whisper-large-v3-turbo"

GENERAL_INDIAN_NAMES: tuple[str, ...] = (
    "Aarav", "Aakash", "Abhishek", "Aditya", "Ajay", "Akash", "Akshay", "Alok", "Aman", "Amit",
    "Amrita", "Anand", "Ananya", "Anil", "Anirudh", "Ankita", "Ankit", "Anshul", "Anurag", "Anushka",
    "Aravind", "Arjun", "Arpit", "Arun", "Ashish", "Ashwini", "Atharva", "Ayush", "Bhavna", "Chaitanya",
    "Chetan", "Deepak", "Deepika", "Devika", "Dhruv", "Dinesh", "Divya", "Gaurav", "Gautam", "Harish",
    "Harsh", "Harshita", "Himanshu", "Ishaan", "Ishita", "Jatin", "Kajal", "Kalpana", "Kapil", "Karan",
    "Karthik", "Kavita", "Kavya", "Kiran", "Komal", "Krishna", "Kunal", "Lakshmi", "Madhav", "Mahesh",
    "Manish", "Manoj", "Mayank", "Meenakshi", "Meera", "Mohit", "Mukesh", "Nandini", "Naveen", "Neeraj",
    "Neha", "Nikhil", "Nilesh", "Nisha", "Nitin", "Pallavi", "Pankaj", "Pooja", "Pradeep", "Pranav",
    "Prashant", "Prateek", "Priya", "Priyanka", "Rahul", "Rajat", "Rajesh", "Rakesh", "Ramesh", "Rashmi",
    "Ravi", "Richa", "Rishabh", "Ritika", "Ritu", "Riya", "Rohan", "Rohit", "Sachin", "Sagar",
    "Sahil", "Sakshi", "Sameer", "Sandeep", "Sanjay", "Saurabh", "Shalini", "Shashank", "Shikha", "Shivam",
    "Shraddha", "Shreya", "Shruti", "Shubham", "Siddharth", "Simran", "Sneha", "Sonia", "Sourav", "Srishti",
    "Subham", "Suman", "Sumit", "Sunil", "Suraj", "Suresh", "Swati", "Swapnil", "Tanmay", "Tanvi",
    "Tarun", "Tushar", "Uday", "Vaibhav", "Varun", "Vidya", "Vikas", "Vikram", "Vinay", "Vineet",
    "Vishal", "Vivek", "Yash", "Yogesh",
)

GENERAL_WORKPLACE_TERMS: tuple[str, ...] = (
    "UPI", "BBPS", "NPCI", "GST", "SEBI", "RBI", "KYC", "CKYC", "ONDC", "NEFT",
    "IMPS", "RTGS", "AEPS", "NACH", "Razorpay", "Zerodha", "PhonePe", "Paytm", "Cred", "Groww",
    "Zomato", "Swiggy", "Flipkart", "Meesho", "Nifty", "Sensex", "FinTech", "SaaS", "B2B", "B2C",
    "API", "SDK", "CLI", "PR", "GitHub", "Jira", "Slack", "Notion", "Figma", "Confluence",
    "Kubernetes", "Docker", "Postgres", "Redis", "Kafka", "AWS", "GCP", "Terraform", "Cloudflare", "Vercel",
    "deploy", "deployment", "sprint", "standup", "retro", "staging", "production", "latency", "hotfix", "rollback",
    "webhook", "microservice", "dashboard", "pipeline", "throughput", "timeout", "retry", "payload", "schema", "endpoint",
    "KPI", "OKR", "SLA", "ETA", "MRR", "ARR", "CAC", "LTV", "EBITDA", "invoice",
    "settlement", "reconciliation", "chargeback", "refund", "disbursement", "onboarding", "compliance", "audit",
)

_TTS_VOICES: tuple[tuple[str, str], ...] = (
    ("en-IN-PrabhatNeural", "english"),
    ("en-IN-NeerjaNeural", "english"),
    ("hi-IN-MadhurNeural", "primary"),
    ("hi-IN-SwaraNeural", "primary"),
)

_HINGLISH_TEMPLATES: tuple[str, ...] = (
    "{name} ne {term} ka update group mein bhej diya hai.",
    "Aaj {name} ke saath {term} review meeting saadhe chaar baje hai.",
    "{term} integration mein thoda issue aa raha hai {name} check kar raha hai.",
    "Kal subah {name} aur {name2} {term} deploy kar denge.",
    "Kya {term} ka final report {name} ne share kar diya?",
    "{name} please {term} dashboard par numbers verify kar lena.",
    "Humein aaj shaam tak {term} flow live karna hai.",
    "{name} bol raha tha ki {term} pipeline abhi stable hai.",
)

_ENGLISH_TEMPLATES: tuple[str, ...] = (
    "Hi {name}, did we finish testing the {term} flow on staging today?",
    "{name} and {name2} are debugging the {term} latency issue right now.",
    "Let us schedule a quick sync with {name} to unblock {term} deployment.",
    "We need to review our {term} metrics before Friday evening.",
    "Please ping {name} on Slack once the {term} PR is merged.",
    "The {term} reconciliation job failed twice due to a timeout.",
    "Can {name} share the updated {term} API documentation in the channel?",
    "Let us wrap up the sprint review and verify every {term} alert.",
)


def _decode_audio_bytes(raw_bytes: bytes) -> np.ndarray | None:
    """Decode compressed TTS audio bytes (mp3/wav) into 16 kHz mono float32."""
    try:
        import soundfile as sf  # type: ignore[import-untyped]

        data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
        return _resample_np(data.mean(axis=1), int(sr), SAMPLE_RATE)
    except Exception:
        pass
    try:
        import av  # type: ignore[import-untyped]

        with av.open(io.BytesIO(raw_bytes)) as container:
            stream = next((s for s in container.streams if s.type == "audio"), None)
            if stream is not None:
                resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
                chunks: list[np.ndarray] = []
                for frame in container.decode(stream):
                    for rf in resampler.resample(frame):
                        chunks.append(rf.to_ndarray().reshape(-1))
                if chunks:
                    return np.concatenate(chunks).astype(np.float32)
    except Exception:
        pass
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp3") as fin, tempfile.NamedTemporaryFile(suffix=".wav") as fout:
                fin.write(raw_bytes)
                fin.flush()
                subprocess.run(
                    [ffmpeg, "-y", "-loglevel", "error", "-i", fin.name, "-ac", "1", "-ar", str(SAMPLE_RATE), fout.name],
                    check=True,
                )
                import soundfile as sf  # type: ignore[import-untyped]

                data, sr = sf.read(fout.name, dtype="float32", always_2d=True)
                return _resample_np(data.mean(axis=1), int(sr), SAMPLE_RATE)
        except Exception:
            return None
    return None


def generate_indian_workplace_synth(
    out_dir: str | Path,
    n_clips: int = 1200,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generate/load cached multi-speaker Indian workplace & proper-noun audio clips (fail-safe)."""
    if n_clips <= 0:
        return []
    cache_dir = Path(out_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "manifest.jsonl"

    rows: list[dict[str, Any]] = []
    if manifest_path.exists():
        try:
            import soundfile as sf  # type: ignore[import-untyped]

            for line in manifest_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                wav_p = cache_dir / rec["wav"]
                if wav_p.exists():
                    arr, sr = sf.read(wav_p, dtype="float32", always_2d=False)
                    arr = _resample_np(np.asarray(arr, dtype=np.float32), int(sr), SAMPLE_RATE)
                    if arr.size >= int(0.4 * SAMPLE_RATE):
                        rows.append({
                            "array": arr,
                            "text": str(rec["text"]),
                            "uid": str(rec["uid"]),
                            "kd_source": str(rec.get("kd_source", "primary")),
                        })
            if len(rows) >= n_clips:
                print(f"[synth_workplace] loaded {len(rows[:n_clips])} cached clips from {cache_dir}", flush=True)
                return rows[:n_clips]
        except Exception as exc:
            print(f"[synth_workplace] cache read warning: {exc}", flush=True)

    try:
        import edge_tts  # type: ignore[import-untyped]
        import soundfile as sf  # type: ignore[import-untyped]
    except Exception as exc:
        print(f"[synth_workplace] edge-tts unavailable ({exc}); skipping synthetic workplace clips.", flush=True)
        return rows

    rng = random.Random(seed)
    existing_uids = {r["uid"] for r in rows}
    specs: list[tuple[str, str, str, str]] = []
    for i in range(n_clips):
        uid = f"synth_wp_{i:04d}"
        name, name2 = rng.sample(GENERAL_INDIAN_NAMES, 2)
        term = rng.choice(GENERAL_WORKPLACE_TERMS)
        voice, kd_src = _TTS_VOICES[i % len(_TTS_VOICES)]
        tpl = rng.choice(_HINGLISH_TEMPLATES if kd_src == "primary" else _ENGLISH_TEMPLATES)
        text = normalize_text(tpl.format(name=name, name2=name2, term=term))
        if uid not in existing_uids:
            specs.append((uid, voice, kd_src, text))

    async def _synth_all() -> list[dict[str, Any]]:
        sem = asyncio.Semaphore(8)
        new_recs: list[dict[str, Any]] = []

        async def _one(uid: str, voice: str, kd_src: str, text: str) -> None:
            async with sem:
                try:
                    comm = edge_tts.Communicate(text, voice)
                    buf = bytearray()
                    async for chunk in comm.stream():
                        if chunk.get("type") == "audio":
                            buf.extend(chunk["data"])
                    arr = _decode_audio_bytes(bytes(buf))
                    if arr is None or arr.size < int(0.4 * SAMPLE_RATE) or arr.size > int(29.0 * SAMPLE_RATE):
                        return
                    wav_rel = f"{uid}.wav"
                    sf.write(cache_dir / wav_rel, arr, SAMPLE_RATE)
                    new_recs.append({"wav": wav_rel, "text": text, "uid": uid, "kd_source": kd_src, "array": arr})
                except Exception:
                    return

        await asyncio.gather(*(_one(u, v, k, t) for u, v, k, t in specs))
        return new_recs

    try:
        generated = asyncio.run(_synth_all())
        if generated:
            with manifest_path.open("a", encoding="utf-8") as mf:
                for rec in generated:
                    mf.write(
                        json.dumps(
                            {"wav": rec["wav"], "text": rec["text"], "uid": rec["uid"], "kd_source": rec["kd_source"]},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    rows.append({
                        "array": rec["array"],
                        "text": rec["text"],
                        "uid": rec["uid"],
                        "kd_source": rec["kd_source"],
                    })
        print(f"[synth_workplace] ready={len(rows)}/{n_clips} clips under {cache_dir}", flush=True)
    except Exception as exc:
        print(f"[synth_workplace] generation warning ({exc}); continuing with {len(rows)} clips.", flush=True)
    return rows[:n_clips]


@torch.no_grad()
def evaluate_prompt_conditioning(
    model: Any,
    processor: WhisperProcessor,
    prompt_ids: list[int],
    eval_splits: dict[str, list[dict[str, Any]]],
    vocab_pool: Sequence[str],
    device: torch.device,
    batch_size: int = 16,
    max_new_tokens: int = 160,
    num_beams: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate unprompted vs target-hinted vs distractor-only `<|startofprev|>` prompting."""
    model.eval()
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.forced_decoder_ids = None
        model.generation_config.begin_suppress_tokens = []
    if getattr(model, "config", None) is not None:
        model.config.forced_decoder_ids = None

    prev_id = get_prev_token_id(processor)
    rng = random.Random(seed)
    target_splits = ("eval_noisy_en", "eval_noisy_hinglish", "eval_silence_negatives")
    results: dict[str, Any] = {}

    def _run_prefixed(rows: list[dict[str, Any]], row_prefixes: list[list[int]]) -> list[str]:
        hyps = [""] * len(rows)
        buckets: dict[int, list[int]] = defaultdict(list)
        for i, pref in enumerate(row_prefixes):
            buckets[len(pref)].append(i)
        for pref_len, idxs in buckets.items():
            for start in range(0, len(idxs), batch_size):
                sub_idxs = idxs[start : start + batch_size]
                feats = processor.feature_extractor(
                    [rows[j]["array"] for j in sub_idxs],
                    sampling_rate=SAMPLE_RATE,
                    return_tensors="pt",
                ).input_features.to(device=device, dtype=model.dtype)
                dec_in = torch.tensor([row_prefixes[j] for j in sub_idxs], dtype=torch.long, device=device)
                call_kw: dict[str, Any] = {
                    "max_new_tokens": max_new_tokens,
                    "forced_decoder_ids": None,
                    "begin_suppress_tokens": [],
                    "no_repeat_ngram_size": 5,
                    "decoder_input_ids": dec_in,
                }
                if num_beams > 1:
                    call_kw["num_beams"] = num_beams
                    call_kw["early_stopping"] = True
                gen_ids = model.generate(feats, **call_kw)
                decoded = processor.tokenizer.batch_decode(gen_ids[:, pref_len:], skip_special_tokens=True)
                for j, hyp_txt in zip(sub_idxs, decoded):
                    hyps[j] = normalize_text(hyp_txt)
        return hyps

    for split_name in target_splits:
        rows = eval_splits.get(split_name) or []
        if not rows:
            continue
        refs = [str(r.get("text", "")) for r in rows]

        unprompted_hyps = _run_prefixed(rows, [list(prompt_ids) for _ in rows])
        unp_mean_len = sum(len(h) for h in unprompted_hyps) / float(max(1, len(unprompted_hyps)))

        # Build distractor-only prefixes for all splits (including silence)
        dist_prefixes: list[list[int]] = []
        for ref in refs:
            if prev_id is not None and vocab_pool:
                hint = sample_prompt_hint(ref, vocab_pool, rng, positive_prob=0.0)
                h_ids = processor.tokenizer(hint, add_special_tokens=False, truncation=True, max_length=32).input_ids if hint else []
                pref = ([prev_id] + list(h_ids) + list(prompt_ids)) if h_ids else list(prompt_ids)
            else:
                pref = list(prompt_ids)
            dist_prefixes.append(pref)
        dist_hyps = _run_prefixed(rows, dist_prefixes)

        if split_name == "eval_silence_negatives":
            results[split_name] = {
                "unprompted_silence_halluc_pct": round(100.0 * sum(1 for h in unprompted_hyps if h.strip()) / float(len(rows)), 2),
                "prompted_silence_halluc_pct": round(100.0 * sum(1 for h in dist_hyps if h.strip()) / float(len(rows)), 2),
                "samples": [{"hyp_dist": h} for h in dist_hyps[:4]],
            }
            continue

        # Target-word recall + target-hinted eval for speech splits
        target_prefixes: list[list[int]] = []
        chosen_targets: list[list[str]] = []
        for ref in refs:
            cwords = sorted(_extract_content_words(ref), key=lambda w: (-len(w), w.lower()))
            t_pick = cwords[: min(2, len(cwords))]
            chosen_targets.append(t_pick)
            if prev_id is not None and vocab_pool and t_pick:
                dist = sample_prompt_hint(ref, vocab_pool, rng, positive_prob=0.0)
                hint_words = t_pick + ([d.strip() for d in dist.split(",")[:5]] if dist else [])
                rng.shuffle(hint_words)
                h_ids = processor.tokenizer(", ".join(hint_words), add_special_tokens=False, truncation=True, max_length=32).input_ids
                pref = ([prev_id] + list(h_ids) + list(prompt_ids)) if h_ids else list(prompt_ids)
            else:
                pref = list(prompt_ids)
            target_prefixes.append(pref)
        tgt_hyps = _run_prefixed(rows, target_prefixes)

        def _recall(hyps_list: list[str]) -> float:
            hits, total = 0, 0
            for twords, h in zip(chosen_targets, hyps_list):
                hl = h.lower()
                for tw in twords:
                    total += 1
                    if tw.lower() in hl:
                        hits += 1
            return round(float(hits) / float(max(1, total)), 4)

        tgt_mean_len = sum(len(h) for h in tgt_hyps) / float(max(1, len(tgt_hyps)))
        dist_mean_len = sum(len(h) for h in dist_hyps) / float(max(1, len(dist_hyps)))

        results[split_name] = {
            "unprompted": {
                "val_wer": round(wer(refs, unprompted_hyps), 4),
                "val_cer": round(cer(refs, unprompted_hyps), 4),
                "target_word_recall": _recall(unprompted_hyps),
            },
            "prompt_with_targets": {
                "val_wer": round(wer(refs, tgt_hyps), 4),
                "val_cer": round(cer(refs, tgt_hyps), 4),
                "target_word_recall": _recall(tgt_hyps),
                "avg_char_len_ratio": round(tgt_mean_len / max(1.0, unp_mean_len), 3),
            },
            "prompt_distractors_only": {
                "val_wer": round(wer(refs, dist_hyps), 4),
                "val_cer": round(cer(refs, dist_hyps), 4),
                "devanagari_leak_pct": round(100.0 * sum(1 for h in dist_hyps if _DEVANAGARI_RE.search(h)) / float(len(rows)), 2),
                "avg_char_len_ratio": round(dist_mean_len / max(1.0, unp_mean_len), 3),
            },
        }
    return results


def _tag_kd_source(rows: list[dict[str, Any]], kd_source: str) -> list[dict[str, Any]]:
    return [{**r, "kd_source": kd_source} for r in rows]


def _pack_q4_bundle(student_dir: Path, bundle_path: Path) -> Path:
    bundle_files = (
        "model_q4.safetensors", "config.json", "generation_config.json", "tokenizer.json",
        "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json",
        "added_tokens.json", "normalizer.json", "preprocessor_config.json", "metrics.json",
    )
    with tarfile.open(bundle_path, "w") as tf:
        for fname in bundle_files:
            fp = student_dir / fname
            if fp.exists():
                tf.add(fp, arcname=fname)
    return bundle_path


def run_iter5_prod_suite(
    out_dir: str | Path = "/content/drive/MyDrive/hinglish_experiments_v5",
    iter4_dir: str | Path = "/content/drive/MyDrive/hinglish_experiments_v4",
    indicvoices_train: int = 22000,
    nptel_train: int = 20000,
    mucs_train: int = 20000,
    synth_names_clips: int = 1200,
    epochs: int = 4,
    qat_epochs: int = 2,
    batch_size: int = 48,
    grad_accum: int = 1,
    num_workers: int = 8,
    lr: float = 6.0e-5,
    prompt_cond_prob: float = 0.35,
    en_teacher_model: str = EN_TEACHER_TURBO_ID,
    device_str: str = "auto",
    seed: int = 42,
) -> Path:
    """Train & evaluate Iteration 5: prompt-conditioned, dual-teacher QAT LoopedWhisper (< 100 MB)."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    iter4_root = Path(iter4_dir)
    device = _resolve_device(device_str)
    t_start = time.perf_counter()

    iter4_sdir = iter4_root / "student_distil-loop-small-4dec_v4"
    init_ckpt = next((p for p in (iter4_sdir / "best_fp16", iter4_sdir / "best_qat_fp16") if p.exists()), None)

    print("=== Loading Zero-Leakage 65k + Synthetic Workplace Corpora ===", flush=True)
    indic_all = _tag_rows(
        load_raw_split_samples("SPRINGLab/IndicVoices-R_Hindi", split="train", max_samples=indicvoices_train + 150, seed=seed),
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
    nptel_train_rows = _tag_kd_source(
        filter_leakage_free_rows(
            _tag_rows(
                load_raw_split_samples("skbose/indian-english-nptel-test", split="train", max_samples=nptel_train, seed=seed),
                "nptel_tr",
            ),
            nptel_eval_texts,
        ),
        "english",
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
    addyo_roman_extra.extend(
        filter_leakage_free_rows(
            _tag_rows(load_raw_split_samples("addyo07/noisy-hinglish-asr", split="hinglish_clean", max_samples=600, seed=seed), "addyo_hc"),
            heldout_hi_texts,
        )
    )
    for sp_name, prefix in (("hi_conv_clean", "addyo_hic"), ("hi_conv_noisy", "addyo_hin")):
        addyo_roman_extra.extend(
            filter_leakage_free_rows(
                _tag_rows(load_raw_split_samples("addyo07/noisy-hinglish-asr", split=sp_name, max_samples=400, seed=seed), prefix),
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
            _tag_rows(load_raw_split_samples("addyo07/noisy-hinglish-asr", split="en_conv_clean", max_samples=600, seed=seed), "addyo_ec"),
            heldout_en_texts,
        )
    )
    addyo_en_extra = _tag_kd_source(addyo_en_extra, "english")

    neg_all = _tag_rows(
        load_raw_split_samples("addyo07/noisy-hinglish-asr", split="negatives", max_samples=300, seed=seed, allow_empty_text=True),
        "addyo_neg",
    )
    eval_silence_negatives = [{"array": r["array"], "text": "", "uid": r["uid"]} for r in neg_all[:50]]
    real_neg_train = [{"array": r["array"], "text": "", "uid": r["uid"], "kd_source": "none"} for r in neg_all[50:]]
    synth_neg_train = _tag_kd_source(generate_silence_noise_negatives(n_clips=500, seed=seed), "none")

    cache_path = out_root / "pseudo_cache.json"
    iter4_cache = iter4_root / "pseudo_cache.json"
    if not cache_path.exists() and iter4_cache.exists() and (indicvoices_train, nptel_train, mucs_train, seed) == (22000, 20000, 20000, 42):
        shutil.copy2(iter4_cache, cache_path)
        print(f"[pseudo_cache] reused deterministic Iter-4 cache from {iter4_cache}", flush=True)

    roman_train_indic, st_indic = pseudo_label_romanized(TEACHER_APEX_ID, indic_train_raw, cache_path, device, batch_size=64, filter_invalid=True)
    roman_train_mucs, st_mucs = pseudo_label_romanized(TEACHER_APEX_ID, mucs_train_raw, cache_path, device, batch_size=64, filter_invalid=True)
    roman_train_addyo, st_addyo = pseudo_label_romanized(TEACHER_APEX_ID, addyo_roman_extra, cache_path, device, batch_size=64, filter_invalid=True)
    eval_indicvoices, _ = pseudo_label_romanized(TEACHER_APEX_ID, eval_indicvoices_raw, cache_path, device, batch_size=64, filter_invalid=False)
    eval_mucs, _ = pseudo_label_romanized(TEACHER_APEX_ID, eval_mucs_raw, cache_path, device, batch_size=64, filter_invalid=False)
    eval_noisy_hinglish, _ = pseudo_label_romanized(TEACHER_APEX_ID, eval_noisy_hinglish_raw, cache_path, device, batch_size=64, filter_invalid=False)

    synth_wp_rows = generate_indian_workplace_synth(out_root / "synth_workplace_cache", n_clips=synth_names_clips, seed=seed)

    mixed_train = (
        _tag_kd_source(roman_train_indic, "primary")
        + nptel_train_rows
        + _tag_kd_source(roman_train_mucs, "primary")
        + _tag_kd_source(roman_train_addyo, "primary") * 3
        + addyo_en_extra * 3
        + synth_wp_rows * 2
        + real_neg_train * 6
        + synth_neg_train
    )
    random.Random(seed).shuffle(mixed_train)
    prompt_vocab_pool = build_prompt_vocab_pool(
        mixed_train,
        extra_terms=list(GENERAL_INDIAN_NAMES) + list(GENERAL_WORKPLACE_TERMS),
    )

    eval_splits = {
        "eval_nptel_en": eval_nptel_en,
        "eval_noisy_en": eval_noisy_en,
        "eval_noisy_hinglish": eval_noisy_hinglish,
        "eval_mucs": eval_mucs,
        "eval_indicvoices": eval_indicvoices,
        "eval_silence_negatives": eval_silence_negatives,
    }
    print(
        f"[iter5_data] mixed_train={len(mixed_train)} synth_wp={len(synth_wp_rows)}*2 "
        f"vocab_pool={len(prompt_vocab_pool)} init_ckpt={init_ckpt}",
        flush=True,
    )

    student_dir = out_root / "student_distil-loop-small-4dec_v5"
    distill_hinglish_model(
        base_model=BASE_WHISPER_SMALL_ID,
        teacher_model=TEACHER_APEX_ID,
        en_teacher_model=en_teacher_model,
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
        init_checkpoint=init_ckpt,
        device_str=device_str,
        use_amp=(device.type == "cuda"),
        augment=True,
        seed=seed,
        train_rows_override=mixed_train,
        val_rows_override=eval_nptel_en[:80] + eval_noisy_hinglish[:80],
        prompt_cond_prob=prompt_cond_prob,
        prompt_vocab_pool=prompt_vocab_pool,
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

    greedy = _eval_roman_model_on_splits(q4_model, processor, prompt_ids, eval_splits, device, batch_size=32, num_beams=1)
    beam4 = _eval_roman_model_on_splits(q4_model, processor, prompt_ids, eval_splits, device, batch_size=16, num_beams=4)
    prompt_eval = evaluate_prompt_conditioning(
        q4_model, processor, prompt_ids, eval_splits, prompt_vocab_pool, device, batch_size=16, num_beams=4, seed=seed
    )
    del q4_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    bundle_path = _pack_q4_bundle(student_dir, out_root / "iter5_q4_bundle.tar")
    summary = {
        "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
        "q4_mb": q4_mb,
        "bundle_tar": str(bundle_path),
        "train_clips": len(mixed_train),
        "synth_workplace_clips": len(synth_wp_rows),
        "prompt_cond_prob": prompt_cond_prob,
        "en_teacher_model": en_teacher_model,
        "pseudo_stats": {"indic": st_indic, "mucs": st_mucs, "addyo": st_addyo},
        "iter5_q4": {"ckpt_dir": str(student_dir), "q4_mb": q4_mb, "greedy": greedy, "beam4": beam4},
        "prompt_conditioning_eval": prompt_eval,
    }
    (out_root / "iter5_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== ITERATION 5 FINAL SUMMARY ===", flush=True)
    print(f"Model size: {q4_mb} MB | Bundle: {bundle_path}", flush=True)
    for m, sub in (("greedy", greedy), ("beam4", beam4)):
        print(
            f"[iter5 {m}] nptel_en={sub['eval_nptel_en']['val_wer']:.4f} "
            f"noisy_en={sub['eval_noisy_en']['val_wer']:.4f} noisy_hi={sub['eval_noisy_hinglish']['val_wer']:.4f} "
            f"mucs={sub['eval_mucs']['val_wer']:.4f} indic={sub['eval_indicvoices']['val_wer']:.4f} "
            f"sil={sub['eval_silence_negatives']['silence_hallucination_pct']}%",
            flush=True,
        )
    print("Prompt conditioning eval:", json.dumps(prompt_eval, indent=2), flush=True)
    return out_root


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Hinglish <100 MB Iteration 5 Production Generalization Suite")
    parser.add_argument("--out-dir", default="/content/drive/MyDrive/hinglish_experiments_v5")
    parser.add_argument("--iter4-dir", default="/content/drive/MyDrive/hinglish_experiments_v4")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--qat-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=6.0e-5)
    parser.add_argument("--prompt-cond-prob", type=float, default=0.35)
    parser.add_argument("--synth-names-clips", type=int, default=1200)
    parser.add_argument("--en-teacher", default=EN_TEACHER_TURBO_ID)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    run_iter5_prod_suite(
        out_dir=args.out_dir,
        iter4_dir=args.iter4_dir,
        synth_names_clips=args.synth_names_clips,
        epochs=args.epochs,
        qat_epochs=args.qat_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        prompt_cond_prob=args.prompt_cond_prob,
        en_teacher_model=args.en_teacher,
        device_str=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
