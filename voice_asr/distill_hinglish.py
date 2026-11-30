"""Colab Pro & local Hinglish distillation pipeline for < 100 MB LoopedWhisper."""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import re
import time
import wave
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import (
    WhisperConfig,
    WhisperFeatureExtractor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

from voice_asr.distill import cer, entity_accuracy, wer
from voice_asr.features import SAMPLE_RATE, IndianAudioAugmentor, load_audio_16k
from voice_asr.loop_whisper import (
    LOOP_WHISPER_PRESETS,
    LoopedWhisperForConditionalGeneration,
    load_quantized_checkpoint,
    qat_functional_forward,
    save_quantized_checkpoint,
)
from voice_asr.tokenizer import normalize_text


_STOPWORDS = frozenset({
    "that", "this", "with", "from", "have", "will", "what", "when", "where", "which", "your",
    "they", "them", "then", "there", "these", "those", "were", "been", "being", "about",
    "would", "could", "should", "into", "just", "like", "more", "some", "very", "also",
    "only", "than", "such", "here", "make", "made", "know", "take", "well",
    "hain", "nahin", "nahi", "karna", "karte", "raha", "rahe", "rahi", "mera", "meri",
    "mere", "mujhe", "uska", "uski", "iske", "liye", "wala", "wale", "wali", "kyonki",
    "lekin", "matlab", "accha", "achchha", "theek", "thik", "bahut", "hota", "hoti", "hote",
})

INVALID_TEXT_LITERALS = frozenset({"nan", "none", "null", "n/a", "na"})


def is_artifact_text(val: Any) -> bool:
    """Return True if a raw dataset value is null, NaN, or a stringified null literal."""
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    return str(val).strip().lower() in INVALID_TEXT_LITERALS


def _resample_np(arr: np.ndarray, orig_sr: int, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    if orig_sr == target_sr or arr.size == 0:
        return arr.astype(np.float32)
    t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).view(1, 1, -1)
    new_len = max(1, int(round(arr.size * (target_sr / float(orig_sr)))))
    out = F.interpolate(t, size=new_len, mode="linear", align_corners=False)
    return out.view(-1).numpy()


def _fetch_hf_rows(
    source: str,
    split: str = "train",
    config_name: str | None = None,
    max_samples: int = 4000,
    allow_empty_text: bool = False,
) -> list[dict[str, Any]]:
    from datasets import Audio, load_dataset

    ds_kw: dict[str, Any] = {"split": split, "streaming": True}
    if config_name:
        ds_kw["name"] = config_name
    ds = load_dataset(source, **ds_kw)
    if "audio" in ds.column_names:
        # decode=False avoids torchcodec dependency issues and lets soundfile/wave decode cleanly
        ds = ds.cast_column("audio", Audio(decode=False))

    rows: list[dict[str, Any]] = []
    text_cols = (
        "transcription_normalised",
        "text",
        "sentence",
        "transcription",
        "transcript",
        "normalized_text",
        "verbatim",
    )
    for idx, item in enumerate(ds):
        if len(rows) >= max_samples or idx >= max_samples * 3:
            break
        try:
            audio_obj = item.get("audio")
            if audio_obj is None:
                continue
            if isinstance(audio_obj, dict) and "array" in audio_obj:
                arr = np.asarray(audio_obj["array"], dtype=np.float32)
                sr = int(audio_obj.get("sampling_rate", SAMPLE_RATE))
            elif isinstance(audio_obj, dict) and (audio_obj.get("bytes") or audio_obj.get("path")):
                raw_bytes = audio_obj.get("bytes")
                if raw_bytes is not None:
                    try:
                        import soundfile as sf  # type: ignore[import-untyped]

                        data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
                        arr = data.mean(axis=1)
                    except Exception:
                        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
                            sr = wf.getframerate()
                            ch = wf.getnchannels()
                            sw = wf.getsampwidth()
                            raw_pcm = wf.readframes(wf.getnframes())
                        if sw == 2:
                            arr = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0
                        else:
                            continue
                        if ch > 1:
                            arr = arr.reshape(-1, ch).mean(axis=1)
                else:
                    arr = load_audio_16k(audio_obj["path"]).numpy()
                    sr = SAMPLE_RATE
            elif hasattr(audio_obj, "get_all_samples"):
                samples = audio_obj.get_all_samples()
                arr = samples.data.detach().cpu().float().numpy()
                sr = int(getattr(samples, "sample_rate", SAMPLE_RATE))
            else:
                continue

            if arr.ndim > 1:
                arr = arr.mean(axis=0 if arr.shape[0] <= 8 and arr.shape[0] < arr.shape[-1] else -1)
            arr = _resample_np(arr, int(sr), SAMPLE_RATE)
            dur = len(arr) / float(SAMPLE_RATE)
            if dur < 0.4 or dur > 29.5:
                continue
            txt = ""
            for col in text_cols:
                if col in item and not is_artifact_text(item[col]) and str(item[col]).strip():
                    txt = str(item[col])
                    break
            txt = re.sub(r"<[^>]+>", " ", txt)
            txt = normalize_text(txt)
            if not allow_empty_text and (len(txt) < 2 or txt.lower() in INVALID_TEXT_LITERALS):
                continue
            rows.append({"array": arr, "text": txt})
            if len(rows) % 1000 == 0:
                print(f"[dataset] loaded {len(rows)}/{max_samples} utterances from {source}/{split}", flush=True)
        except Exception:
            continue
    return rows


def load_raw_split_samples(
    source: str,
    split: str = "train",
    config_name: str | None = None,
    max_samples: int = 500,
    seed: int = 42,
    allow_empty_text: bool = False,
) -> list[dict[str, Any]]:
    """Load up to ``max_samples`` normalized rows from a single HF split without splitting train/val."""
    rows = _fetch_hf_rows(
        source=source,
        split=split,
        config_name=config_name,
        max_samples=max_samples,
        allow_empty_text=allow_empty_text,
    )
    if not rows:
        raise RuntimeError(f"No valid Hinglish speech rows loaded from {source!r} split={split!r}")
    random.Random(seed).shuffle(rows)
    return rows


def load_hinglish_samples(
    source: str,
    split: str = "train",
    config_name: str | None = None,
    max_samples: int = 4000,
    val_ratio: float = 0.08,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load Hinglish speech rows from a local JSONL manifest or a HuggingFace dataset."""
    src_path = Path(source)
    rows: list[dict[str, Any]] = []

    if src_path.exists():
        manifest = src_path / "train.jsonl" if src_path.is_dir() else src_path
        val_manifest = src_path / "val.jsonl" if src_path.is_dir() else None
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            ap = Path(r["audio"])
            if not ap.is_absolute():
                ap = manifest.parent / ap
            wav = load_audio_16k(ap).numpy()
            dur = len(wav) / float(SAMPLE_RATE)
            if 0.4 <= dur <= 29.5 and not is_artifact_text(r.get("text")) and str(r.get("text", "")).strip():
                rows.append({"array": wav, "text": normalize_text(r["text"])})
            if len(rows) >= max_samples:
                break

        if val_manifest is not None and val_manifest.exists():
            val_rows: list[dict[str, Any]] = []
            for line in val_manifest.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                ap = Path(r["audio"])
                if not ap.is_absolute():
                    ap = val_manifest.parent / ap
                wav = load_audio_16k(ap).numpy()
                if not is_artifact_text(r.get("text")) and str(r.get("text", "")).strip():
                    val_rows.append({"array": wav, "text": normalize_text(r["text"])})
            if val_rows:
                return rows, val_rows
    else:
        rows = _fetch_hf_rows(source=source, split=split, config_name=config_name, max_samples=max_samples)

    if not rows:
        raise RuntimeError(f"No valid Hinglish speech rows loaded from {source!r}")

    rng = random.Random(seed)
    rng.shuffle(rows)
    if val_ratio <= 0.0:
        return rows, []
    n_val = max(1, int(round(len(rows) * val_ratio))) if len(rows) > 1 else 0
    val_rows = rows[:n_val]
    train_rows = rows[n_val:] if n_val < len(rows) else rows
    return train_rows, val_rows


def get_whisper_prompt_ids(processor: Any, language: str | None = "hi") -> list[int]:
    """Return exact 4-token Whisper prompt ``[sot, lang?, transcribe, notimestamps]``."""
    tok = processor.tokenizer
    sot = int(tok.convert_tokens_to_ids("<|startoftranscript|>"))
    notimestamps = int(tok.convert_tokens_to_ids("<|notimestamps|>"))
    transcribe = int(tok.convert_tokens_to_ids("<|transcribe|>"))
    if language and language.lower() != "none":
        lang_tok = f"<|{language.lower()}|>"
        lang_id = tok.convert_tokens_to_ids(lang_tok)
        if lang_id is not None and lang_id != tok.unk_token_id:
            return [sot, int(lang_id), transcribe, notimestamps]
        pairs = processor.get_decoder_prompt_ids(language=language, task="transcribe")
        ids = [sot] + [int(tid) for _, tid in sorted(pairs)]
        if notimestamps not in ids:
            ids.append(notimestamps)
        return ids
    return [sot, transcribe, notimestamps]


def get_prev_token_id(processor: Any) -> int | None:
    """Return Whisper `<|startofprev|>` token ID when present in tokenizer."""
    tok = processor.tokenizer
    prev_id = tok.convert_tokens_to_ids("<|startofprev|>")
    if prev_id is None or prev_id == getattr(tok, "unk_token_id", None):
        return None
    return int(prev_id)


def _extract_content_words(text: str) -> list[str]:
    words: list[str] = []
    seen: set[str] = set()
    for raw_w in re.findall(r"[A-Za-z0-9][A-Za-z0-9'.-]{2,}", text or ""):
        w = raw_w.strip("'.-")
        wl = w.lower()
        if len(w) < 4 or wl in _STOPWORDS or wl in INVALID_TEXT_LITERALS or wl in seen:
            continue
        seen.add(wl)
        words.append(w)
    return words


def build_prompt_vocab_pool(
    rows: Sequence[dict[str, Any]],
    extra_terms: Sequence[str] = (),
    max_pool: int = 8000,
) -> list[str]:
    """Build a deduplicated pool of Latin content words & workplace terms for prompt hints."""
    pool: list[str] = []
    seen: set[str] = set()
    for term in extra_terms:
        t = str(term or "").strip()
        tl = t.lower()
        if len(t) >= 2 and tl not in INVALID_TEXT_LITERALS and tl not in seen:
            seen.add(tl)
            pool.append(t)
    for row in rows:
        for w in _extract_content_words(str(row.get("text", ""))):
            wl = w.lower()
            if wl not in seen:
                seen.add(wl)
                pool.append(w)
                if len(pool) >= max_pool:
                    return pool
    return pool[:max_pool]


def sample_prompt_hint(
    raw_txt: str,
    vocab_pool: Sequence[str],
    rng: random.Random,
    positive_prob: float = 0.75,
) -> str:
    """Sample a mixed target+distractor (or distractor-only) comma-separated Whisper prompt hint."""
    if not vocab_pool:
        return ""
    content_words = _extract_content_words(raw_txt)
    txt_lower = (raw_txt or "").lower()

    chosen: list[str] = []
    chosen_lower: set[str] = set()
    if raw_txt.strip() and content_words and rng.random() < positive_prob:
        # Prefer longer / less generic words as target hints, keeping capitalization if present.
        ranked = sorted(content_words, key=lambda w: (-len(w), w.lower()))[: max(4, len(content_words) // 2)]
        k_pos = min(len(ranked), rng.randint(1, min(3, len(ranked))))
        for w in rng.sample(ranked, k=k_pos):
            chosen.append(w)
            chosen_lower.add(w.lower())
        k_dist = rng.randint(3, 6)
    else:
        k_dist = rng.randint(4, 8)

    pool_n = len(vocab_pool)
    attempts = 0
    while len([c for c in chosen if c.lower() not in content_words_set(raw_txt)]) < k_dist and attempts < k_dist * 6:
        attempts += 1
        cand = vocab_pool[rng.randrange(pool_n)]
        cl = cand.lower()
        if cl in chosen_lower or (txt_lower and cl in txt_lower):
            continue
        chosen.append(cand)
        chosen_lower.add(cl)

    if not chosen:
        return ""
    rng.shuffle(chosen)
    return ", ".join(chosen)


def content_words_set(raw_txt: str) -> set[str]:
    return {w.lower() for w in _extract_content_words(raw_txt)}


def _apply_whisper_spec_augment(
    mel: torch.Tensor, max_freq_masks: int = 2, max_freq_width: int = 12, max_time_masks: int = 2, max_time_width: int = 60
) -> torch.Tensor:
    """Apply frequency & time masking to student Whisper log-mel features `[M, T]`."""
    out = mel.clone()
    n_mels, n_frames = out.shape
    fill = float(out.mean().item())
    for _ in range(random.randint(0, max_freq_masks)):
        w = random.randint(1, min(max_freq_width, max(1, n_mels // 4)))
        f0 = random.randint(0, max(0, n_mels - w))
        out[f0 : f0 + w, :] = fill
    t_cap = min(max_time_width, max(1, n_frames // 5))
    for _ in range(random.randint(0, max_time_masks)):
        w = random.randint(1, t_cap)
        t0 = random.randint(0, max(0, n_frames - w))
        out[:, t0 : t0 + w] = fill
    return out


class WhisperDistillDataset(Dataset):
    """Stores clean waveform arrays + target token IDs (augments student waveforms on the fly)."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: Any,
        feature_extractor: Any,
        augmentor: IndianAudioAugmentor | None = None,
        max_target_len: int = 256,
        teacher_feature_extractor: Any = None,
        prompt_ids: list[int] | None = None,
        spec_augment: bool = False,
        prompt_cond_prob: float = 0.0,
        prompt_vocab_pool: Sequence[str] | None = None,
        prev_token_id: int | None = None,
        prompt_max_tokens: int = 32,
    ) -> None:
        self.rows = rows
        self.tokenizer = tokenizer
        self.feature_extractor = feature_extractor
        self.teacher_feature_extractor = teacher_feature_extractor or feature_extractor
        self.augmentor = augmentor
        self.max_target_len = max_target_len
        self.prompt_ids = list(prompt_ids) if prompt_ids else None
        self.spec_augment = spec_augment
        self.prompt_cond_prob = float(prompt_cond_prob)
        self.prompt_vocab_pool = list(prompt_vocab_pool) if prompt_vocab_pool else []
        self.prev_token_id = int(prev_token_id) if prev_token_id is not None else None
        self.prompt_max_tokens = int(prompt_max_tokens)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        clean_wav = row["array"]
        if self.augmentor is not None:
            student_wav = self.augmentor(torch.from_numpy(clean_wav)).numpy()
        else:
            student_wav = clean_wav

        student_mel = self.feature_extractor(
            student_wav, sampling_rate=SAMPLE_RATE, return_tensors="pt"
        ).input_features.squeeze(0)
        if self.spec_augment:
            student_mel = _apply_whisper_spec_augment(student_mel)
        clean_mel = self.teacher_feature_extractor(
            clean_wav, sampling_rate=SAMPLE_RATE, return_tensors="pt"
        ).input_features.squeeze(0)

        kd_source = str(row.get("kd_source", "primary"))
        if self.prompt_ids:
            prefix_ids = list(self.prompt_ids)
            raw_txt = str(row.get("text", "")).strip()
            if (
                self.prompt_cond_prob > 0.0
                and self.prev_token_id is not None
                and self.prompt_vocab_pool
                and random.random() < self.prompt_cond_prob
            ):
                hint_str = sample_prompt_hint(raw_txt, self.prompt_vocab_pool, random)
                if hint_str:
                    hint_ids = self.tokenizer(
                        hint_str,
                        add_special_tokens=False,
                        truncation=True,
                        max_length=self.prompt_max_tokens,
                    ).input_ids
                    if hint_ids:
                        prefix_ids = [self.prev_token_id] + list(hint_ids) + prefix_ids
            max_txt = max(8, self.max_target_len - len(prefix_ids) - 1)
            text_ids = (
                []
                if not raw_txt
                else self.tokenizer(
                    raw_txt,
                    add_special_tokens=False,
                    truncation=True,
                    max_length=max_txt,
                ).input_ids
            )
            eos_id = getattr(self.tokenizer, "eos_token_id", None)
            tok_ids = prefix_ids + list(text_ids) + ([int(eos_id)] if eos_id is not None else [])
            prompt_len = len(prefix_ids)
        else:
            tok_ids = self.tokenizer(
                row["text"],
                truncation=True,
                max_length=self.max_target_len,
            ).input_ids
            prompt_len = 1

        return {
            "student_features": student_mel,
            "teacher_features": clean_mel,
            "labels": torch.tensor(tok_ids, dtype=torch.long),
            "prompt_len": prompt_len,
            "kd_source": kd_source,
            "text": row["text"],
        }


def collate_whisper_distill(batch: list[dict[str, Any]], pad_token_id: int) -> dict[str, Any]:
    student_feats = torch.stack([b["student_features"] for b in batch], dim=0)
    teacher_feats = torch.stack([b["teacher_features"] for b in batch], dim=0)
    max_len = max(b["labels"].numel() for b in batch)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    dec_in = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)

    for i, b in enumerate(batch):
        ids = b["labels"]
        n = ids.numel()
        p_len = int(b.get("prompt_len", 1))
        if n > 1 and (int(ids[0].item()) == pad_token_id or p_len > 1):
            dec_in[i, : n - 1] = ids[:-1]
            labels[i, : n - 1] = ids[1:]
            if p_len > 1:
                labels[i, : min(n - 1, p_len - 1)] = -100
        else:
            labels[i, :n] = ids
            dec_in[i, 0] = pad_token_id
            if n > 1:
                dec_in[i, 1:n] = ids[:-1]

    return {
        "student_features": student_feats,
        "teacher_features": teacher_feats,
        "labels": labels,
        "decoder_input_ids": dec_in,
        "kd_sources": [str(b.get("kd_source", "primary")) for b in batch],
        "texts": [b["text"] for b in batch],
    }


def _compute_kl_and_enc_loss(
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    teacher_logits: torch.Tensor | None = None,
    student_enc: torch.Tensor | None = None,
    teacher_enc: torch.Tensor | None = None,
    enc_proj: nn.Module | None = None,
    temperature: float = 2.0,
    enc_align_weight: float = 0.1,
    sample_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute optionally sample-weighted token KL divergence and encoder alignment loss."""
    loss_kl = torch.zeros((), device=student_logits.device, dtype=torch.float32)
    if teacher_logits is not None:
        s_v = student_logits.size(-1)
        t_v = teacher_logits.size(-1)
        v_kl = 50258 if (s_v != t_v and min(s_v, t_v) >= 50258) else min(s_v, t_v)
        valid_mask = ((labels != -100) & (labels < v_kl)).float()
        if sample_weights is not None:
            valid_mask = valid_mask * sample_weights.unsqueeze(1)
        denom = valid_mask.sum()
        if float(denom.item()) > 0.0:
            s_log_p = F.log_softmax(student_logits[..., :v_kl].float() / temperature, dim=-1)
            t_prob = F.softmax(teacher_logits[..., :v_kl].detach().float() / temperature, dim=-1)
            kl_tok = F.kl_div(s_log_p, t_prob, reduction="none").sum(dim=-1)
            loss_kl = ((kl_tok * valid_mask).sum() / denom.clamp(min=1.0)) * (temperature ** 2)

    loss_enc = torch.zeros((), device=student_logits.device, dtype=torch.float32)
    if student_enc is not None and teacher_enc is not None and enc_align_weight > 0.0:
        s_enc = enc_proj(student_enc.float()) if enc_proj is not None else student_enc.float()
        t_enc = teacher_enc.detach().float()
        if sample_weights is not None:
            w_sum = sample_weights.sum()
            if float(w_sum.item()) > 0.0:
                cos_per = (1.0 - F.cosine_similarity(s_enc, t_enc, dim=-1)).mean(dim=-1)
                mse_per = ((s_enc - t_enc) ** 2).mean(dim=(-1, -2))
                loss_enc = (0.5 * (cos_per + 0.1 * mse_per) * sample_weights).sum() / w_sum.clamp(min=1.0)
        else:
            cos_loss = (1.0 - F.cosine_similarity(s_enc, t_enc, dim=-1)).mean()
            mse_loss = F.mse_loss(s_enc, t_enc)
            loss_enc = 0.5 * (cos_loss + 0.1 * mse_loss)

    return loss_kl, loss_enc


def compute_whisper_distill_loss(
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    teacher_logits: torch.Tensor | None = None,
    student_enc: torch.Tensor | None = None,
    teacher_enc: torch.Tensor | None = None,
    enc_proj: nn.Module | None = None,
    alpha_kd: float = 0.5,
    temperature: float = 2.0,
    enc_align_weight: float = 0.1,
    label_smoothing: float = 0.05,
    sample_kd_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combined CE + Teacher KL + Optional Encoder Representation Alignment."""
    vocab_size = student_logits.size(-1)
    loss_ce = F.cross_entropy(
        student_logits.float().reshape(-1, vocab_size),
        labels.reshape(-1),
        ignore_index=-100,
        label_smoothing=label_smoothing,
    )

    w: torch.Tensor | None = None
    active_frac = 1.0
    if sample_kd_weights is not None:
        w = sample_kd_weights.to(device=student_logits.device, dtype=torch.float32).clamp(0.0, 1.0)
        active_frac = float(w.mean().item())

    loss_kl, loss_enc = _compute_kl_and_enc_loss(
        student_logits=student_logits,
        labels=labels,
        teacher_logits=teacher_logits if alpha_kd > 0.0 else None,
        student_enc=student_enc,
        teacher_enc=teacher_enc,
        enc_proj=enc_proj,
        temperature=temperature,
        enc_align_weight=enc_align_weight,
        sample_weights=w,
    )

    if teacher_logits is None:
        total = loss_ce + (enc_align_weight * active_frac) * loss_enc
    else:
        eff_alpha = alpha_kd * active_frac
        total = (1.0 - eff_alpha) * loss_ce + eff_alpha * loss_kl + (enc_align_weight * active_frac) * loss_enc

    return total, {
        "loss_ce": float(loss_ce.item()),
        "loss_kl": float(loss_kl.item()),
        "loss_enc": float(loss_enc.item()),
    }


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


@torch.no_grad()
def evaluate_loop_whisper(
    model: WhisperForConditionalGeneration,
    loader: DataLoader,
    tokenizer: Any,
    device: torch.device,
    max_new_tokens: int = 224,
    prompt_ids: list[int] | None = None,
    num_beams: int = 1,
    no_repeat_ngram_size: int = 5,
    allow_empty_eos: bool = True,
) -> dict[str, Any]:
    """Evaluate Hinglish WER, CER, entity accuracy, and damp gate means."""
    model.eval()
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.forced_decoder_ids = None
        if allow_empty_eos:
            model.generation_config.begin_suppress_tokens = []
    if getattr(model, "config", None) is not None:
        model.config.forced_decoder_ids = None

    refs: list[str] = []
    hyps: list[str] = []
    t0 = time.perf_counter()

    if prompt_ids is None:
        try:
            sp = tokenizer("", add_special_tokens=True).input_ids
            prompt_ids = list(sp[:-1]) if len(sp) >= 2 else []
        except Exception:
            prompt_ids = []

    for batch in loader:
        feats = batch["student_features"].to(device=device, dtype=model.dtype)
        call_kw: dict[str, Any] = {"max_new_tokens": max_new_tokens, "forced_decoder_ids": None}
        if allow_empty_eos:
            call_kw["begin_suppress_tokens"] = []
        if no_repeat_ngram_size > 0:
            call_kw["no_repeat_ngram_size"] = no_repeat_ngram_size
        if num_beams > 1:
            call_kw["num_beams"] = num_beams
            call_kw["early_stopping"] = True
        if prompt_ids:
            call_kw["decoder_input_ids"] = (
                torch.tensor([prompt_ids], dtype=torch.long, device=device).expand(feats.size(0), -1)
            )
        gen_ids = model.generate(feats, **call_kw)
        decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        refs.extend(batch["texts"])
        hyps.extend(normalize_text(d) for d in decoded)

    elapsed = time.perf_counter() - t0
    enc_gates = getattr(getattr(model.model, "encoder", None), "last_gate_means", [])
    dec_gates = getattr(getattr(model.model, "decoder", None), "last_gate_means", [])
    return {
        "val_wer": round(wer(refs, hyps), 4),
        "val_cer": round(cer(refs, hyps), 4),
        "entity_acc": round(entity_accuracy(refs, hyps), 4),
        "enc_gates": [round(g, 4) for g in enc_gates],
        "dec_gates": [round(g, 4) for g in dec_gates],
        "eval_seconds": round(elapsed, 2),
        "samples": [{"ref": r, "hyp": h} for r, h in zip(refs[:3], hyps[:3])],
    }


def _run_teacher_kd_subbatch(
    t_model: WhisperForConditionalGeneration,
    proj: nn.Module | None,
    idx_list: list[int],
    t_feats: torch.Tensor,
    dec_in: torch.Tensor,
    labels: torch.Tensor,
    s_logits: torch.Tensor,
    s_enc: torch.Tensor | None,
    student_vocab_size: int,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    cur_alpha_kd: float,
    enc_align_weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run frozen teacher forward on a gated subset of the batch and return (kl, enc_align)."""
    idx_t = torch.tensor(idx_list, dtype=torch.long, device=t_feats.device)
    sub_dec_in = dec_in.index_select(0, idx_t)
    sub_t_dec_in = (
        torch.where(sub_dec_in >= 50358, sub_dec_in + 1, sub_dec_in)
        if (t_model.config.vocab_size == 51866 and student_vocab_size == 51865)
        else sub_dec_in
    )
    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
            sub_t_out = t_model(
                input_features=t_feats.index_select(0, idx_t),
                decoder_input_ids=sub_t_dec_in,
                use_cache=False,
            )
    return _compute_kl_and_enc_loss(
        student_logits=s_logits.index_select(0, idx_t),
        labels=labels.index_select(0, idx_t),
        teacher_logits=sub_t_out.logits if cur_alpha_kd > 0.0 else None,
        student_enc=(s_enc.index_select(0, idx_t) if s_enc is not None else None),
        teacher_enc=sub_t_out.encoder_last_hidden_state,
        enc_proj=proj,
        enc_align_weight=enc_align_weight,
    )


def distill_hinglish_model(
    base_model: str = "openai/whisper-small",
    teacher_model: str | None = "hinglish-asr-dataset/whisper-large-v3-hinglish-v2",
    dataset_name: str = "agarwalayushi/hinglish",
    dataset_config: str | None = None,
    split: str = "train",
    preset: str = "distil-loop-small",
    out_dir: str | Path = "/content/hinglish_loop_whisper",
    max_samples: int = 3000,
    epochs: int = 5,
    batch_size: int = 8,
    grad_accum: int = 2,
    lr: float = 3e-4,
    enc_lr_mult: float = 0.15,
    freeze_encoder_epochs: int = 1,
    embed_bits: int = 4,
    language: str = "hi",
    alpha_kd: float = 0.5,
    alpha_kd_end: float | None = None,
    enc_align_weight: float = 0.1,
    label_smoothing: float = 0.05,
    spec_augment: bool = True,
    num_workers: int = 4,
    max_target_len: int = 256,
    eval_max_new_tokens: int = 224,
    eval_num_beams: int = 1,
    group_size: int = 64,
    embed_group_size: int = 32,
    asymmetric_q4: bool = True,
    qat_epochs: int = 0,
    init_checkpoint: str | Path | None = None,
    initial_best_wer: float = float("inf"),
    device_str: str = "auto",
    use_amp: bool = False,
    augment: bool = True,
    seed: int = 42,
    train_rows_override: list[dict[str, Any]] | None = None,
    val_rows_override: list[dict[str, Any]] | None = None,
    en_teacher_model: str | None = None,
    prompt_cond_prob: float = 0.0,
    prompt_vocab_pool: Sequence[str] | None = None,
) -> Path:
    """Distill a Hinglish Whisper teacher into a <100 MB LoopedWhisper student."""
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(device_str)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    lang_arg = None if language.lower() == "none" else language
    processor = (
        WhisperProcessor.from_pretrained(base_model, language=lang_arg, task="transcribe")
        if lang_arg
        else WhisperProcessor.from_pretrained(base_model)
    )
    processor.save_pretrained(out_root)
    prompt_ids = get_whisper_prompt_ids(processor, language=language)

    if init_checkpoint is not None:
        student = LoopedWhisperForConditionalGeneration.from_pretrained(init_checkpoint).to(
            device=device, dtype=torch.float32
        )
    else:
        student = LoopedWhisperForConditionalGeneration.from_pretrained_whisper(base_model, preset).to(
            device=device, dtype=torch.float32
        )
    if getattr(student, "generation_config", None) is not None:
        student.generation_config.forced_decoder_ids = None
        student.generation_config.begin_suppress_tokens = []
    student.config.forced_decoder_ids = None
    student.config.begin_suppress_tokens = []
    summary = student.summary()
    print(
        f"[student] base={base_model} preset={preset} lang={language} prompt_ids={prompt_ids} "
        f"device={device} group_size={group_size} embed_bits={embed_bits} embed_group={embed_group_size} "
        f"asym={asymmetric_q4} qat_epochs={qat_epochs} summary={summary}",
        flush=True,
    )

    teacher: WhisperForConditionalGeneration | None = None
    teacher_fe: Any = None
    enc_proj: nn.Module | None = None
    t_dtype = (
        (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if device.type == "cuda"
        else torch.float32
    )
    if teacher_model and teacher_model.lower() != "none":
        teacher_fe = WhisperFeatureExtractor.from_pretrained(teacher_model)
        teacher = (
            WhisperForConditionalGeneration.from_pretrained(teacher_model, torch_dtype=t_dtype)
            .to(device)
            .eval()
        )
        for p in teacher.parameters():
            p.requires_grad_(False)
        if teacher.config.d_model != student.config.d_model:
            enc_proj = nn.Linear(student.config.d_model, teacher.config.d_model, bias=False).to(device)

    en_teacher: WhisperForConditionalGeneration | None = None
    en_enc_proj: nn.Module | None = None
    if en_teacher_model and en_teacher_model.lower() != "none":
        en_teacher_fe = WhisperFeatureExtractor.from_pretrained(en_teacher_model)
        if teacher_fe is None:
            teacher_fe = en_teacher_fe
        elif int(getattr(en_teacher_fe, "feature_size", 0)) != int(getattr(teacher_fe, "feature_size", 0)):
            raise ValueError(
                f"en_teacher feature_size={en_teacher_fe.feature_size} != primary teacher feature_size={teacher_fe.feature_size}"
            )
        en_teacher = (
            WhisperForConditionalGeneration.from_pretrained(en_teacher_model, torch_dtype=t_dtype)
            .to(device)
            .eval()
        )
        for p in en_teacher.parameters():
            p.requires_grad_(False)
        if en_teacher.config.d_model != student.config.d_model:
            en_enc_proj = nn.Linear(student.config.d_model, en_teacher.config.d_model, bias=False).to(device)
        print(
            f"[dual_teacher] primary={teacher_model} en_teacher={en_teacher_model} "
            f"prompt_cond_prob={prompt_cond_prob:.2f} pool={len(prompt_vocab_pool or [])}",
            flush=True,
        )

    if train_rows_override is not None and val_rows_override is not None:
        train_rows, val_rows = train_rows_override, val_rows_override
    else:
        train_rows, val_rows = load_hinglish_samples(
            source=dataset_name,
            split=split,
            config_name=dataset_config,
            max_samples=max_samples,
            seed=seed,
        )

    prev_token_id = get_prev_token_id(processor)
    eff_vocab_pool = (
        list(prompt_vocab_pool)
        if prompt_vocab_pool is not None
        else (build_prompt_vocab_pool(train_rows) if prompt_cond_prob > 0.0 else None)
    )

    augmentor = IndianAudioAugmentor() if augment else None
    train_ds = WhisperDistillDataset(
        train_rows,
        processor.tokenizer,
        processor.feature_extractor,
        augmentor,
        max_target_len=max_target_len,
        teacher_feature_extractor=teacher_fe,
        prompt_ids=prompt_ids,
        spec_augment=spec_augment,
        prompt_cond_prob=prompt_cond_prob,
        prompt_vocab_pool=eff_vocab_pool,
        prev_token_id=prev_token_id,
    )
    val_ds = WhisperDistillDataset(
        val_rows,
        processor.tokenizer,
        processor.feature_extractor,
        None,
        max_target_len=max_target_len,
        teacher_feature_extractor=teacher_fe,
        prompt_ids=prompt_ids,
        spec_augment=False,
    )

    pad_id = student.config.decoder_start_token_id or processor.tokenizer.pad_token_id
    collate_fn = lambda b: collate_whisper_distill(b, pad_token_id=int(pad_id))
    effective_workers = num_workers if (device.type == "cuda" and len(train_ds) >= 64) else 0
    loader_kw: dict[str, Any] = {
        "batch_size": batch_size,
        "collate_fn": collate_fn,
        "num_workers": effective_workers,
        "pin_memory": (device.type == "cuda"),
    }
    if effective_workers > 0:
        loader_kw["persistent_workers"] = True
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)

    enc_params = list(student.model.encoder.parameters())
    dec_params = [p for n, p in student.named_parameters() if not n.startswith("model.encoder.")]
    if enc_proj is not None:
        dec_params.extend(list(enc_proj.parameters()))
    if en_enc_proj is not None:
        dec_params.extend(list(en_enc_proj.parameters()))
    all_params = dec_params + enc_params

    optimizer = torch.optim.AdamW(
        [
            {"params": dec_params, "lr": lr},
            {"params": enc_params, "lr": lr * enc_lr_mult},
        ],
        weight_decay=1e-2,
    )
    total_steps = max(1, math.ceil(len(train_loader) / max(1, grad_accum)) * epochs)
    warmup_steps = max(1, int(0.08 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    amp_enabled = use_amp and device.type == "cuda"
    bf16_ok = amp_enabled and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and not bf16_ok))

    best_wer = float(initial_best_wer)
    best_qat_wer = float("inf")
    qat_epoch_dirs: list[Path] = []
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        enc_frozen = epoch <= freeze_encoder_epochs
        is_qat = qat_epochs > 0 and epoch > (epochs - qat_epochs)
        if alpha_kd_end is not None and epochs > 1:
            frac = float(epoch - 1) / float(epochs - 1)
            cur_alpha_kd = alpha_kd + frac * (alpha_kd_end - alpha_kd)
        else:
            cur_alpha_kd = alpha_kd

        for p in enc_params:
            p.requires_grad_(not enc_frozen)

        student.train()
        if enc_proj is not None:
            enc_proj.train()
        if en_enc_proj is not None:
            en_enc_proj.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        n_batches = 0
        t0 = time.perf_counter()

        for step_idx, batch in enumerate(train_loader, start=1):
            s_feats = batch["student_features"].to(device, non_blocking=(device.type == "cuda"))
            t_feats = batch["teacher_features"].to(device, non_blocking=(device.type == "cuda"))
            labels = batch["labels"].to(device, non_blocking=(device.type == "cuda"))
            dec_in = batch["decoder_input_ids"].to(device, non_blocking=(device.type == "cuda"))
            kd_sources = batch.get("kd_sources") or ["primary"] * s_feats.size(0)
            all_primary = all(src == "primary" for src in kd_sources) and en_teacher is None

            t_logits = None
            t_enc = None
            kd_active = (cur_alpha_kd > 0.0 or enc_align_weight > 0.0) and (
                teacher is not None or en_teacher is not None
            )
            if all_primary and teacher is not None and kd_active:
                t_dec_in = (
                    torch.where(dec_in >= 50358, dec_in + 1, dec_in)
                    if (teacher.config.vocab_size == 51866 and student.config.vocab_size == 51865)
                    else dec_in
                )
                with torch.no_grad():
                    with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                        t_out = teacher(
                            input_features=t_feats,
                            decoder_input_ids=t_dec_in,
                            use_cache=False,
                        )
                        t_logits = t_out.logits
                        t_enc = t_out.encoder_last_hidden_state

            with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                if is_qat:
                    s_out = qat_functional_forward(
                        student,
                        input_features=s_feats,
                        decoder_input_ids=dec_in,
                        use_cache=False,
                        linear_group_size=group_size,
                        embed_group_size=embed_group_size,
                        embed_bits=embed_bits,
                        asymmetric=asymmetric_q4,
                    )
                else:
                    s_out = student(
                        input_features=s_feats,
                        decoder_input_ids=dec_in,
                        use_cache=False,
                    )

                if all_primary or not kd_active:
                    loss, loss_parts = compute_whisper_distill_loss(
                        student_logits=s_out.logits,
                        labels=labels,
                        teacher_logits=t_logits,
                        student_enc=s_out.encoder_last_hidden_state,
                        teacher_enc=t_enc,
                        enc_proj=enc_proj,
                        alpha_kd=cur_alpha_kd,
                        enc_align_weight=enc_align_weight,
                        label_smoothing=label_smoothing,
                    )
                else:
                    vocab_size = s_out.logits.size(-1)
                    loss_ce = F.cross_entropy(
                        s_out.logits.float().reshape(-1, vocab_size),
                        labels.reshape(-1),
                        ignore_index=-100,
                        label_smoothing=label_smoothing,
                    )
                    primary_idx = [i for i, src in enumerate(kd_sources) if src == "primary"]
                    en_idx = [i for i, src in enumerate(kd_sources) if src == "english"]
                    kd_terms: list[tuple[int, torch.Tensor, torch.Tensor]] = []
                    if primary_idx and teacher is not None:
                        p_kl, p_enc = _run_teacher_kd_subbatch(
                            teacher,
                            enc_proj,
                            primary_idx,
                            t_feats,
                            dec_in,
                            labels,
                            s_out.logits,
                            s_out.encoder_last_hidden_state,
                            student.config.vocab_size,
                            amp_enabled,
                            amp_dtype,
                            cur_alpha_kd,
                            enc_align_weight,
                        )
                        kd_terms.append((len(primary_idx), p_kl, p_enc))
                    if en_idx and en_teacher is not None:
                        e_kl, e_enc = _run_teacher_kd_subbatch(
                            en_teacher,
                            en_enc_proj,
                            en_idx,
                            t_feats,
                            dec_in,
                            labels,
                            s_out.logits,
                            s_out.encoder_last_hidden_state,
                            student.config.vocab_size,
                            amp_enabled,
                            amp_dtype,
                            cur_alpha_kd,
                            enc_align_weight,
                        )
                        kd_terms.append((len(en_idx), e_kl, e_enc))

                    bsz = max(1, s_feats.size(0))
                    active_n = sum(n for n, _, _ in kd_terms)
                    loss_kl = torch.zeros((), device=device, dtype=torch.float32)
                    loss_enc = torch.zeros((), device=device, dtype=torch.float32)
                    if active_n > 0:
                        loss_kl = sum((float(n) / float(active_n)) * kl for n, kl, _ in kd_terms)
                        loss_enc = sum((float(n) / float(active_n)) * el for n, _, el in kd_terms)
                    kd_frac = float(active_n) / float(bsz)
                    eff_alpha = cur_alpha_kd * kd_frac
                    loss = (
                        (1.0 - eff_alpha) * loss_ce
                        + eff_alpha * loss_kl
                        + (enc_align_weight * kd_frac) * loss_enc
                    )
                    loss_parts = {
                        "loss_ce": float(loss_ce.item()),
                        "loss_kl": float(loss_kl.item()),
                        "loss_enc": float(loss_enc.item()),
                    }
                scaled_loss = loss / float(max(1, grad_accum))

            scaler.scale(scaled_loss).backward()
            epoch_loss += float(loss.item())
            n_batches += 1

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            if step_idx % 20 == 0 or step_idx == len(train_loader):
                print(
                    f"[epoch {epoch:02d} step {step_idx}/{len(train_loader)} enc_frozen={enc_frozen} "
                    f"qat={is_qat} alpha_kd={cur_alpha_kd:.2f}] loss={float(loss.item()):.4f} "
                    f"ce={loss_parts['loss_ce']:.4f} kl={loss_parts['loss_kl']:.4f}",
                    flush=True,
                )

        avg_loss = epoch_loss / float(max(1, n_batches))
        val_metrics = evaluate_loop_whisper(
            student,
            val_loader,
            processor.tokenizer,
            device,
            max_new_tokens=eval_max_new_tokens,
            prompt_ids=prompt_ids,
            num_beams=eval_num_beams,
        )
        dt = time.perf_counter() - t0
        row = {
            "epoch": epoch,
            "qat": is_qat,
            "alpha_kd": round(cur_alpha_kd, 4),
            "train_loss": round(avg_loss, 4),
            "elapsed_s": round(dt, 2),
            **val_metrics,
        }
        history.append(row)
        print(
            f"[epoch {epoch:02d}/{epochs:02d} qat={is_qat}] loss={avg_loss:.4f} "
            f"val_wer={val_metrics['val_wer']:.3f} val_cer={val_metrics['val_cer']:.3f} "
            f"ent={val_metrics['entity_acc']:.3f} dec_gates={val_metrics['dec_gates']} ({dt:.1f}s)",
            flush=True,
        )
        for s_idx, s in enumerate(val_metrics["samples"][:2]):
            print(f"  sample[{s_idx}] ref={s['ref']!r} | hyp={s['hyp']!r}", flush=True)

        if not is_qat and val_metrics["val_wer"] <= best_wer:
            best_wer = val_metrics["val_wer"]
            best_dir = out_root / "best_fp16"
            best_dir.mkdir(parents=True, exist_ok=True)
            student.to(torch.float16).save_pretrained(best_dir)
            student.to(device=device, dtype=torch.float32)
            processor.save_pretrained(best_dir)
            q8_path = save_quantized_checkpoint(student, out_root, bits=8, embed_bits=8)
            q4_path = save_quantized_checkpoint(
                student,
                out_root,
                bits=4,
                embed_bits=embed_bits,
                group_size=group_size,
                embed_group_size=embed_group_size,
                asymmetric=asymmetric_q4,
            )
            sizes = {
                "q8_mb": round(q8_path.stat().st_size / (1024 * 1024), 3),
                "q4_mb": round(q4_path.stat().st_size / (1024 * 1024), 3),
            }
            (out_root / "metrics.json").write_text(
                json.dumps({"summary": summary, "sizes": sizes, "history": history}, indent=2),
                encoding="utf-8",
            )
            print(f"[saved_drive] epoch={epoch} best_wer={best_wer:.3f} sizes={sizes}", flush=True)
        elif is_qat:
            ep_dir = out_root / f"qat_ep_{epoch}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            student.to(torch.float16).save_pretrained(ep_dir)
            student.to(device=device, dtype=torch.float32)
            processor.save_pretrained(ep_dir)
            qat_epoch_dirs.append(ep_dir)
            if val_metrics["val_wer"] <= best_qat_wer:
                best_qat_wer = val_metrics["val_wer"]
                qat_dir = out_root / "best_qat_fp16"
                qat_dir.mkdir(parents=True, exist_ok=True)
                student.to(torch.float16).save_pretrained(qat_dir)
                student.to(device=device, dtype=torch.float32)
                processor.save_pretrained(qat_dir)
                print(f"[saved_qat] epoch={epoch} best_qat_fp16_wer={best_qat_wer:.3f}", flush=True)

    # Build 50/50 weight-averaged QAT model soup over the last 2 QAT epochs when available
    if len(qat_epoch_dirs) >= 2:
        import shutil

        soup_dir = out_root / "qat_soup_fp16"
        soup_dir.mkdir(parents=True, exist_ok=True)
        m1 = LoopedWhisperForConditionalGeneration.from_pretrained(qat_epoch_dirs[-2]).cpu()
        m2 = LoopedWhisperForConditionalGeneration.from_pretrained(qat_epoch_dirs[-1]).cpu()
        sd1 = m1.state_dict()
        sd2 = m2.state_dict()
        avg_sd = {
            k: (0.5 * (sd1[k].float() + sd2[k].float()) if sd1[k].is_floating_point() else sd1[k])
            for k in sd1
        }
        m1.load_state_dict(avg_sd, strict=True)
        m1.tie_weights()
        m1.to(torch.float16).save_pretrained(soup_dir)
        processor.save_pretrained(soup_dir)
        del m1, m2, sd1, sd2, avg_sd
        for ep_dir in qat_epoch_dirs:
            shutil.rmtree(ep_dir, ignore_errors=True)
        print(f"[qat_soup] averaged last 2 QAT epochs into {soup_dir.name}", flush=True)
    elif len(qat_epoch_dirs) == 1:
        import shutil

        shutil.rmtree(qat_epoch_dirs[0], ignore_errors=True)

    # Pack best FP16, best QAT FP16, and QAT soup -> pick whichever gives lower reloaded Q4 val_wer
    q_dtype = torch.float16 if device.type == "cuda" else torch.float32
    candidate_dirs = [
        d for d in (out_root / "best_fp16", out_root / "best_qat_fp16", out_root / "qat_soup_fp16") if d.exists()
    ]
    if not candidate_dirs:
        q8_path = save_quantized_checkpoint(student, out_root, bits=8, embed_bits=8)
        q4_path = save_quantized_checkpoint(
            student,
            out_root,
            bits=4,
            embed_bits=embed_bits,
            group_size=group_size,
            embed_group_size=embed_group_size,
            asymmetric=asymmetric_q4,
        )
        processor.save_pretrained(out_root)
        q4_model = load_quantized_checkpoint(out_root, bits=4, dtype=q_dtype, device=device)
        q4_eval = evaluate_loop_whisper(
            q4_model,
            val_loader,
            processor.tokenizer,
            device,
            max_new_tokens=eval_max_new_tokens,
            prompt_ids=prompt_ids,
            num_beams=eval_num_beams,
        )
    else:
        best_q4_eval: dict[str, Any] | None = None
        best_q4_src: Path | None = None
        for cand_dir in candidate_dirs:
            cand_model = LoopedWhisperForConditionalGeneration.from_pretrained(cand_dir)
            save_quantized_checkpoint(
                cand_model,
                out_root,
                bits=4,
                embed_bits=embed_bits,
                group_size=group_size,
                embed_group_size=embed_group_size,
                asymmetric=asymmetric_q4,
            )
            q4_m = load_quantized_checkpoint(out_root, bits=4, dtype=q_dtype, device=device)
            ev = evaluate_loop_whisper(
                q4_m,
                val_loader,
                processor.tokenizer,
                device,
                max_new_tokens=eval_max_new_tokens,
                prompt_ids=prompt_ids,
                num_beams=eval_num_beams,
            )
            print(f"[quant_candidate] src={cand_dir.name} q4_val_wer={ev['val_wer']:.4f}", flush=True)
            if best_q4_eval is None or ev["val_wer"] < best_q4_eval["val_wer"]:
                best_q4_eval = ev
                best_q4_src = cand_dir
        assert best_q4_eval is not None and best_q4_src is not None
        winner_model = LoopedWhisperForConditionalGeneration.from_pretrained(best_q4_src)
        q8_path = save_quantized_checkpoint(winner_model, out_root, bits=8, embed_bits=8)
        q4_path = save_quantized_checkpoint(
            winner_model,
            out_root,
            bits=4,
            embed_bits=embed_bits,
            group_size=group_size,
            embed_group_size=embed_group_size,
            asymmetric=asymmetric_q4,
        )
        q4_eval = best_q4_eval
        processor.save_pretrained(out_root)

    sizes = {
        "q8_mb": round(q8_path.stat().st_size / (1024 * 1024), 3),
        "q4_mb": round(q4_path.stat().st_size / (1024 * 1024), 3),
    }
    print(f"[quantized] {sizes} q4_eval_wer={q4_eval['val_wer']:.3f} q4_eval_cer={q4_eval['val_cer']:.3f}", flush=True)
    (out_root / "metrics.json").write_text(
        json.dumps(
            {
                "summary": summary,
                "sizes": sizes,
                "prompt_ids": prompt_ids,
                "q4_eval": q4_eval,
                "history": history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out_root


def run_smoke_distill(out_dir: str | Path, steps: int = 8) -> dict[str, Any]:
    """Fast offline CPU smoke run verifying Hinglish KD + CE + encoder align + Q4/Q8 export."""
    torch.manual_seed(42)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    teacher_cfg = WhisperConfig(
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
    teacher = WhisperForConditionalGeneration(teacher_cfg).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = LoopedWhisperForConditionalGeneration.from_pretrained_whisper(teacher, "tiny-smoke")
    summary = student.summary()

    # Fixed tiny synthetic batch to verify loss drops cleanly
    mel = torch.randn(2, 80, 100)
    labels = torch.tensor([[5, 12, 23, 2, -100], [9, 17, 44, 31, 2]], dtype=torch.long)
    dec_in = torch.tensor([[1, 5, 12, 23, 2], [1, 9, 17, 44, 31]], dtype=torch.long)

    optimizer = torch.optim.AdamW(student.parameters(), lr=3e-3)
    losses: list[float] = []

    with torch.no_grad():
        t_out = teacher(input_features=mel, decoder_input_ids=dec_in, use_cache=False)

    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        s_out = student(input_features=mel, decoder_input_ids=dec_in, use_cache=False)
        loss, _ = compute_whisper_distill_loss(
            student_logits=s_out.logits,
            labels=labels,
            teacher_logits=t_out.logits,
            student_enc=s_out.encoder_last_hidden_state,
            teacher_enc=t_out.encoder_last_hidden_state,
            alpha_kd=0.5,
            enc_align_weight=0.1,
        )
        loss.backward()
        optimizer.step()
        losses.append(round(float(loss.item()), 4))

    q8_path = save_quantized_checkpoint(student, out_root, bits=8)
    q4_path = save_quantized_checkpoint(student, out_root, bits=4)

    q4_model = load_quantized_checkpoint(out_root, bits=4).eval()
    with torch.no_grad():
        gen_ids = q4_model.generate(mel[:1], max_new_tokens=6)

    report = {
        "summary": summary,
        "losses": losses,
        "q8_mb": round(q8_path.stat().st_size / (1024 * 1024), 4),
        "q4_mb": round(q4_path.stat().st_size / (1024 * 1024), 4),
        "generated_shape": list(gen_ids.shape),
    }
    (out_root / "smoke_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Hinglish <100 MB LoopedWhisper Distillation")
    parser.add_argument("--smoke", action="store_true", help="Run fast offline CPU smoke distillation")
    parser.add_argument("--base-model", default="openai/whisper-small")
    parser.add_argument("--teacher", default="hinglish-asr-dataset/whisper-large-v3-hinglish-v2")
    parser.add_argument("--dataset", default="agarwalayushi/hinglish")
    parser.add_argument("--config", default=None)
    parser.add_argument("--split", default="train")
    parser.add_argument("--preset", default="distil-loop-small", choices=sorted(LOOP_WHISPER_PRESETS))
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-samples", type=int, default=3000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--enc-lr-mult", type=float, default=0.15)
    parser.add_argument("--freeze-encoder-epochs", type=int, default=1)
    parser.add_argument("--embed-bits", type=int, default=4, choices=[4, 8])
    parser.add_argument("--language", default="hi")
    parser.add_argument("--alpha-kd", type=float, default=0.5)
    parser.add_argument("--enc-align-weight", type=float, default=0.1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--no-augment", action="store_true")
    args = parser.parse_args(argv)

    if args.smoke:
        run_smoke_distill(out_dir=args.out)
        return

    distill_hinglish_model(
        base_model=args.base_model,
        teacher_model=args.teacher,
        dataset_name=args.dataset,
        dataset_config=args.config,
        split=args.split,
        preset=args.preset,
        out_dir=args.out,
        max_samples=args.max_samples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        enc_lr_mult=args.enc_lr_mult,
        freeze_encoder_epochs=args.freeze_encoder_epochs,
        embed_bits=args.embed_bits,
        language=args.language,
        alpha_kd=args.alpha_kd,
        enc_align_weight=args.enc_align_weight,
        device_str=args.device,
        use_amp=args.amp,
        augment=not args.no_augment,
    )


if __name__ == "__main__":
    main()
