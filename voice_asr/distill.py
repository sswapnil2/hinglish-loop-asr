"""Teacher pseudo-labeling, noisy-student distillation, training, and evaluation for SC-Loop-ASR."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import time
import zlib
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from voice_asr.features import (
    SAMPLE_RATE,
    IndianAudioAugmentor,
    LogMelExtractor,
    SpecAugment,
    load_audio_16k,
    save_wav_16k,
)
from voice_asr.model import SCLoopConformerCTC, SCLoopConformerConfig, make_config
from voice_asr.tokenizer import (
    CharCTCTokenizer,
    SentencePieceCTCTokenizer,
    load_tokenizer,
    normalize_text,
)

# ---------------------------------------------------------------------------
# Metrics: CER, WER, and Indian Entity (numbers/amounts/times) Accuracy
# ---------------------------------------------------------------------------


def levenshtein_distance(a: Sequence[Any], b: Sequence[Any]) -> int:
    """Compute Levenshtein edit distance in O(len(b)) memory."""
    if len(a) < len(b):
        a, b = b, a
    if len(b) == 0:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, item_a in enumerate(a, start=1):
        curr = [i]
        for j, item_b in enumerate(b, start=1):
            cost = 0 if item_a == item_b else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def cer(refs: Sequence[str], hyps: Sequence[str]) -> float:
    """Corpus Character Error Rate (0.0 = exact match)."""
    total_edits = 0
    total_chars = 0
    for r, h in zip(refs, hyps):
        r_n = normalize_text(r)
        h_n = normalize_text(h)
        total_edits += levenshtein_distance(list(r_n), list(h_n))
        total_chars += max(1, len(r_n))
    return float(total_edits) / float(max(1, total_chars))


def wer(refs: Sequence[str], hyps: Sequence[str]) -> float:
    """Corpus Word Error Rate (0.0 = exact match)."""
    total_edits = 0
    total_words = 0
    for r, h in zip(refs, hyps):
        r_w = normalize_text(r).split()
        h_w = normalize_text(h).split()
        total_edits += levenshtein_distance(r_w, h_w)
        total_words += max(1, len(r_w))
    return float(total_edits) / float(max(1, total_words))


_ENTITY_RE = re.compile(r"\d+(?:[.,:]\d+)?|am|pm|rs|rupees|baje|kal|aaj|tomorrow|today|lakh|crore")


def entity_accuracy(refs: Sequence[str], hyps: Sequence[str]) -> float:
    """Fraction of key numeric/time entities in reference transcripts recovered in hypothesis."""
    total = 0
    matched = 0
    for r, h in zip(refs, hyps):
        ref_ents = _ENTITY_RE.findall(normalize_text(r))
        hyp_norm = normalize_text(h)
        for ent in ref_ents:
            total += 1
            if ent in hyp_norm:
                matched += 1
    return 1.0 if total == 0 else float(matched) / float(total)


# ---------------------------------------------------------------------------
# Synthetic Hinglish/English Smoke Data Generator (Formant-like Character Wavelets)
# ---------------------------------------------------------------------------

_SYNTH_TEMPLATES = [
    "kal {time} baje {item} bill pay karna hai",
    "remind me to pay {amt} rupees tomorrow at {time}",
    "call {name} at {time} about {item}",
    "{name} ka {item} bill {amt} rupees due hai",
    "meeting with {name} today at {time}",
    "aaj sham {time} baje {item} order check karna",
    "pay {amt} rs for {item} before {day}",
    "send {amt} rupees to {name} on {day}",
]
_SYNTH_NAMES = ["ramesh", "priya", "amit", "neha", "vikram", "anita", "rohan", "kavita"]
_SYNTH_ITEMS = ["electricity", "bijli", "water", "broadband", "gas", "mobile", "rent"]
_SYNTH_TIMES = ["5 pm", "6 pm", "10 am", "11 am", "4 pm", "7 pm", "8 am", "9 pm"]
_SYNTH_AMTS = ["450", "850", "1240", "1500", "2400", "320", "999", "5000"]
_SYNTH_DAYS = ["monday", "tuesday", "friday", "5 dec", "10 jan", "kal", "today"]


def _char_freqs(ch: str) -> tuple[float, float]:
    """Map each character to a distinct dual-formant (f1, f2) pair in [250..1800, 2100..5600] Hz."""
    if ch == " ":
        return (0.0, 0.0)
    digest = hashlib.sha256(ch.encode("utf-8")).digest()
    u1 = int.from_bytes(digest[:2], "little") / 65535.0
    u2 = int.from_bytes(digest[2:4], "little") / 65535.0
    f1 = 260.0 + u1 * 1500.0
    f2 = 2100.0 + u2 * 3400.0
    return (f1, f2)


def synthesize_phrase_waveform(
    text: str,
    rng: random.Random,
    char_dur_s: float = 0.085,
    noise_std: float = 0.012,
) -> np.ndarray:
    """Synthesize a clean, learnable acoustic waveform for ``text`` at 16 kHz."""
    norm = normalize_text(text)
    lead_sil = np.zeros(int(0.12 * SAMPLE_RATE), dtype=np.float32)
    trail_sil = np.zeros(int(0.12 * SAMPLE_RATE), dtype=np.float32)
    chunks: list[np.ndarray] = [lead_sil]
    n_char = max(160, int(char_dur_s * SAMPLE_RATE))
    t = np.arange(n_char, dtype=np.float32) / float(SAMPLE_RATE)
    # Smooth Hann-edged envelope per character frame
    edge = max(16, n_char // 8)
    env = np.ones(n_char, dtype=np.float32)
    env[:edge] = np.linspace(0.0, 1.0, edge, dtype=np.float32)
    env[-edge:] = np.linspace(1.0, 0.0, edge, dtype=np.float32)

    for ch in norm:
        f1, f2 = _char_freqs(ch)
        if f1 == 0.0:
            chunks.append(np.zeros(int(0.065 * SAMPLE_RATE), dtype=np.float32))
            continue
        p1 = rng.uniform(0.0, 2.0 * math.pi)
        p2 = rng.uniform(0.0, 2.0 * math.pi)
        jitter = rng.uniform(0.985, 1.015)
        sig = 0.45 * np.sin(2.0 * math.pi * (f1 * jitter) * t + p1) + 0.35 * np.sin(
            2.0 * math.pi * (f2 * jitter) * t + p2
        )
        chunks.append((sig * env).astype(np.float32))

    chunks.append(trail_sil)
    wav = np.concatenate(chunks, axis=0)
    if noise_std > 0.0:
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        wav = wav + np_rng.normal(0.0, noise_std, size=wav.shape).astype(np.float32)
    return np.clip(wav, -1.0, 1.0)


def generate_synthetic_dataset(out_dir: str | Path, n_train: int = 120, n_val: int = 30, seed: int = 42) -> Path:
    """Create a synthetic Hinglish/English reminder & bill dataset for smoke testing."""
    root = Path(out_dir)
    wav_dir = root / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    def _sample_phrase() -> str:
        tmpl = rng.choice(_SYNTH_TEMPLATES)
        return tmpl.format(
            name=rng.choice(_SYNTH_NAMES),
            item=rng.choice(_SYNTH_ITEMS),
            time=rng.choice(_SYNTH_TIMES),
            amt=rng.choice(_SYNTH_AMTS),
            day=rng.choice(_SYNTH_DAYS),
        )

    for split_name, count in (("train", n_train), ("val", n_val)):
        rows: list[str] = []
        for idx in range(count):
            text = _sample_phrase()
            wav = synthesize_phrase_waveform(text, rng)
            rel_wav = Path("wavs") / f"{split_name}_{idx:04d}.wav"
            save_wav_16k(root / rel_wav, wav)
            rows.append(
                json.dumps(
                    {
                        "audio": str(rel_wav),
                        "text": text,
                        "duration": round(len(wav) / float(SAMPLE_RATE), 3),
                    },
                    ensure_ascii=False,
                )
            )
        (root / f"{split_name}.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")

    return root


# ---------------------------------------------------------------------------
# Teacher Pseudo-Labeling (Whisper -> Filtered Student Corpus)
# ---------------------------------------------------------------------------


def _is_hallucinated_transcript(text: str) -> bool:
    """Detect Whisper silence hallucinations (high compression ratio or repeated n-grams)."""
    norm = normalize_text(text)
    if len(norm) < 2:
        return True
    raw = norm.encode("utf-8")
    if len(raw) >= 24:
        comp_ratio = len(raw) / float(max(1, len(zlib.compress(raw))))
        if comp_ratio > 2.4:
            return True
    words = norm.split()
    if len(words) >= 9:
        counts: dict[tuple[str, ...], int] = {}
        for i in range(len(words) - 2):
            tri = tuple(words[i : i + 3])
            counts[tri] = counts.get(tri, 0) + 1
            if counts[tri] >= 3:
                return True
    return False


def run_pseudo_label(
    source: str,
    teacher: str,
    out_dir: str | Path,
    lang: str | None = "hi",
    config_name: str | None = None,
    split: str = "train",
    max_samples: int = 1000,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Path:
    """Pseudo-label local audio files or a HuggingFace speech dataset using a teacher ASR model."""
    from transformers import pipeline  # lazy import so lightweight smoke tests stay fast

    root = Path(out_dir)
    wav_dir = root / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    device = 0 if torch.cuda.is_available() else -1
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    asr = pipeline(
        "automatic-speech-recognition",
        model=teacher,
        device=device,
        torch_dtype=dtype,
    )

    items: list[tuple[torch.Tensor, str]] = []
    source_path = Path(source)
    if source_path.exists():
        audio_files = sorted(
            p for p in source_path.rglob("*") if p.suffix.lower() in {".wav", ".flac", ".mp3", ".ogg"}
        )[:max_samples]
        for idx, af in enumerate(audio_files):
            wav = load_audio_16k(af)
            dur = wav.numel() / float(SAMPLE_RATE)
            if dur < 0.5 or dur > 28.0:
                continue
            gen_kw = {"language": lang} if lang else {}
            res = asr({"raw": wav.numpy(), "sampling_rate": SAMPLE_RATE}, generate_kwargs=gen_kw)
            txt = res.get("text", "") if isinstance(res, dict) else str(res)
            if not _is_hallucinated_transcript(txt):
                items.append((wav, normalize_text(txt)))
            if (idx + 1) % 50 == 0:
                print(f"[pseudo-label] processed {idx + 1}/{len(audio_files)} files, kept {len(items)}")
    else:
        from datasets import Audio, load_dataset

        ds_kwargs: dict[str, Any] = {"split": split, "streaming": True}
        if config_name:
            ds_kwargs["name"] = config_name
        ds = load_dataset(source, **ds_kwargs)
        ds = ds.cast_column("audio", Audio(sampling_rate=SAMPLE_RATE))
        for idx, row in enumerate(ds):
            if idx >= max_samples:
                break
            audio_obj = row["audio"]
            arr = np.asarray(audio_obj["array"], dtype=np.float32)
            if arr.ndim > 1:
                arr = arr.mean(axis=-1)
            dur = len(arr) / float(SAMPLE_RATE)
            if dur < 0.5 or dur > 28.0:
                continue
            gen_kw = {"language": lang} if lang else {}
            res = asr({"raw": arr, "sampling_rate": SAMPLE_RATE}, generate_kwargs=gen_kw)
            txt = res.get("text", "") if isinstance(res, dict) else str(res)
            if not _is_hallucinated_transcript(txt):
                items.append((torch.from_numpy(arr), normalize_text(txt)))
            if (idx + 1) % 50 == 0:
                print(f"[pseudo-label] streamed {idx + 1}/{max_samples}, kept {len(items)}")

    if not items:
        raise RuntimeError("No valid pseudo-labeled utterances survived filtering.")

    rng = random.Random(seed)
    rng.shuffle(items)
    n_val = max(1, int(round(len(items) * val_ratio))) if len(items) > 1 else 0
    val_items = items[:n_val]
    train_items = items[n_val:] if n_val < len(items) else items

    for split_name, split_items in (("train", train_items), ("val", val_items)):
        rows: list[str] = []
        for idx, (wav, txt) in enumerate(split_items):
            rel = Path("wavs") / f"{split_name}_{idx:05d}.wav"
            save_wav_16k(root / rel, wav)
            rows.append(
                json.dumps(
                    {
                        "audio": str(rel),
                        "text": txt,
                        "duration": round(wav.numel() / float(SAMPLE_RATE), 3),
                    },
                    ensure_ascii=False,
                )
            )
        (root / f"{split_name}.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")

    print(f"[pseudo-label] wrote {len(train_items)} train and {len(val_items)} val rows to {root}")
    return root


# ---------------------------------------------------------------------------
# Dataset, Loss, Training, and Evaluation
# ---------------------------------------------------------------------------


class SpeechManifestDataset(Dataset):
    """Loads ``{audio, text}`` JSONL rows and encodes CTC target token IDs."""

    def __init__(self, manifest_path: Path, data_root: Path, tokenizer: Any) -> None:
        self.data_root = data_root
        self.tokenizer = tokenizer
        self.rows: list[dict[str, Any]] = []
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            ids = tokenizer.encode(row["text"])
            if not ids:
                continue
            row["target_ids"] = ids
            self.rows.append(row)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        audio_path = Path(row["audio"])
        if not audio_path.is_absolute():
            audio_path = self.data_root / audio_path
        wav = load_audio_16k(audio_path)
        return {
            "waveform": wav,
            "target_ids": torch.tensor(row["target_ids"], dtype=torch.long),
            "text": normalize_text(row["text"]),
        }


def collate_speech_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    max_samples = max(item["waveform"].numel() for item in batch)
    bsz = len(batch)
    waveforms = torch.zeros(bsz, max_samples, dtype=torch.float32)
    wav_lengths = torch.zeros(bsz, dtype=torch.long)
    targets_list: list[torch.Tensor] = []
    target_lengths = torch.zeros(bsz, dtype=torch.long)
    texts: list[str] = []

    for i, item in enumerate(batch):
        n = item["waveform"].numel()
        waveforms[i, :n] = item["waveform"]
        wav_lengths[i] = n
        t_ids = item["target_ids"]
        targets_list.append(t_ids)
        target_lengths[i] = t_ids.numel()
        texts.append(item["text"])

    return {
        "waveforms": waveforms,
        "wav_lengths": wav_lengths,
        "targets": torch.cat(targets_list, dim=0),
        "target_lengths": target_lengths,
        "texts": texts,
    }


def compute_distillation_loss(
    out: dict[str, Any],
    targets: torch.Tensor,
    target_lengths: torch.Tensor,
    ctc_fn: nn.CTCLoss,
    self_distill_weight: float = 0.2,
    temperature: float = 2.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute deep-supervised multi-pass CTC loss + cross-pass self-distillation KL."""
    out_lengths = out["out_lengths"]
    final_logits = out["final_logits"]  # [B, T', V]
    pass_logits: list[torch.Tensor] = out["pass_logits"]

    final_log_probs = F.log_softmax(final_logits.float(), dim=-1).transpose(0, 1)  # [T', B, V]
    loss_final = ctc_fn(final_log_probs, targets, out_lengths, target_lengths)

    num_passes = len(pass_logits)
    loss_passes = torch.zeros((), device=final_logits.device, dtype=torch.float32)
    if num_passes > 0:
        for k, z_k in enumerate(pass_logits):
            lam = 0.2 + 0.2 * (k / float(max(1, num_passes - 1))) if num_passes > 1 else 0.3
            lp_k = F.log_softmax(z_k.float(), dim=-1).transpose(0, 1)
            loss_passes = loss_passes + lam * ctc_fn(lp_k, targets, out_lengths, target_lengths)

    # Cross-pass self-distillation: detached Coda output teaches intermediate loop passes
    loss_kl = torch.zeros((), device=final_logits.device, dtype=torch.float32)
    if self_distill_weight > 0.0 and num_passes > 0:
        max_t = final_logits.size(1)
        mask = (torch.arange(max_t, device=final_logits.device).unsqueeze(0) < out_lengths.unsqueeze(1)).float()
        denom = mask.sum().clamp(min=1.0)
        teacher_probs = F.softmax(final_logits.detach().float() / temperature, dim=-1)
        for z_k in pass_logits:
            student_log_p = F.log_softmax(z_k.float() / temperature, dim=-1)
            kl_tok = F.kl_div(student_log_p, teacher_probs, reduction="none").sum(dim=-1)
            loss_kl = loss_kl + ((kl_tok * mask).sum() / denom) * (temperature ** 2)
        loss_kl = loss_kl / float(num_passes)

    total = loss_final + loss_passes + self_distill_weight * loss_kl
    return total, {
        "loss_final": float(loss_final.item()),
        "loss_passes": float(loss_passes.item()),
        "loss_kl": float(loss_kl.item()),
    }


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device_arg)


@torch.no_grad()
def evaluate_pytorch(
    model: SCLoopConformerCTC,
    mel_extractor: LogMelExtractor,
    loader: DataLoader,
    tokenizer: Any,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate per-pass CER/WER, entity accuracy, and damp gate means."""
    model.eval()
    refs: list[str] = []
    pass_hyps: dict[int, list[str]] = {}
    final_hyps: list[str] = []
    gate_accum: list[float] = []
    gate_batches = 0

    for batch in loader:
        wav = batch["waveforms"].to(device)
        wav_len = batch["wav_lengths"].to(device)
        mel, mel_len = mel_extractor(wav, wav_len)
        out = model(mel, mel_len, return_all_passes=True)
        out_len = out["out_lengths"]

        refs.extend(batch["texts"])
        for k_idx, z_k in enumerate(out["pass_logits"], start=1):
            pass_hyps.setdefault(k_idx, []).extend(tokenizer.ctc_greedy_decode(z_k, out_len))
        final_hyps.extend(tokenizer.ctc_greedy_decode(out["final_logits"], out_len))

        if not gate_accum:
            gate_accum = [0.0 for _ in out["gate_means"]]
        for i, gm in enumerate(out["gate_means"]):
            gate_accum[i] += float(gm.item())
        gate_batches += 1

    metrics: dict[str, Any] = {
        "final_cer": round(cer(refs, final_hyps), 4),
        "final_wer": round(wer(refs, final_hyps), 4),
        "entity_acc": round(entity_accuracy(refs, final_hyps), 4),
        "gate_means": [round(g / max(1, gate_batches), 4) for g in gate_accum],
        "pass_cer": {
            f"pass_{k}": round(cer(refs, hyps), 4) for k, hyps in sorted(pass_hyps.items())
        },
        "pass_wer": {
            f"pass_{k}": round(wer(refs, hyps), 4) for k, hyps in sorted(pass_hyps.items())
        },
        "samples": [
            {"ref": r, "pass_1": pass_hyps.get(1, [""] * len(refs))[i], "final": final_hyps[i]}
            for i, r in enumerate(refs[:3])
        ],
    }
    return metrics


def train_model(
    data_dir: str | Path,
    out_dir: str | Path,
    preset: str = "edge",
    epochs: int = 20,
    batch_size: int = 16,
    lr: float = 1e-3,
    num_loops: int | None = None,
    device_str: str = "auto",
    use_amp: bool = False,
    spm_vocab: int = 0,
    augment: bool = True,
    self_distill_weight: float = 0.2,
    seed: int = 42,
) -> Path:
    """Train ``SCLoopConformerCTC`` via Noisy-Student + Deep-Supervised Self-Distillation."""
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    data_root = Path(data_dir)
    ckpt_dir = Path(out_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(device_str)

    train_manifest = data_root / "train.jsonl"
    val_manifest = data_root / "val.jsonl"
    if not train_manifest.exists():
        raise FileNotFoundError(f"Missing {train_manifest}")
    if not val_manifest.exists():
        val_manifest = train_manifest

    if spm_vocab > 0:
        train_texts = [
            json.loads(line)["text"]
            for line in train_manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        tokenizer: CharCTCTokenizer | SentencePieceCTCTokenizer = SentencePieceCTCTokenizer.train_spm(
            train_texts, ckpt_dir / "spm", vocab_size=spm_vocab
        )
    else:
        tokenizer = CharCTCTokenizer()
    tokenizer.save(ckpt_dir / "tokenizer.json")

    train_ds = SpeechManifestDataset(train_manifest, data_root, tokenizer)
    val_ds = SpeechManifestDataset(val_manifest, data_root, tokenizer)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_speech_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_speech_batch,
    )

    config = make_config(preset, vocab_size=tokenizer.vocab_size, num_loops=num_loops)
    config.save(ckpt_dir / "config.json")

    model = SCLoopConformerCTC(config).to(device)
    mel_extractor = LogMelExtractor().to(device)
    augmentor = IndianAudioAugmentor().to(device) if augment else None
    spec_aug = SpecAugment().to(device) if augment else None

    summary = model.summary()
    print(f"[model] preset={preset} device={device} summary={summary}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = max(1, int(0.08 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    ctc_fn = nn.CTCLoss(blank=tokenizer.blank_id, zero_infinity=True)
    amp_enabled = use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_cer = float("inf")
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        if spec_aug is not None:
            spec_aug.train()
        effective_sd_w = 0.0 if epoch <= int(0.4 * epochs) else self_distill_weight
        epoch_loss = 0.0
        n_batches = 0
        t0 = time.perf_counter()

        for batch in train_loader:
            wav = batch["waveforms"].to(device)
            wav_len = batch["wav_lengths"].to(device)
            targets = batch["targets"].to(device)
            target_lengths = batch["target_lengths"].to(device)

            if augmentor is not None:
                wav = augmentor(wav)
            mel, mel_len = mel_extractor(wav, wav_len)
            if spec_aug is not None:
                mel = spec_aug(mel, mel_len)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                out = model(mel, mel_len, return_all_passes=True)
                loss, loss_parts = compute_distillation_loss(
                    out,
                    targets,
                    target_lengths,
                    ctc_fn,
                    self_distill_weight=effective_sd_w,
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            epoch_loss += float(loss.item())
            n_batches += 1

        avg_loss = epoch_loss / float(max(1, n_batches))
        val_metrics = evaluate_pytorch(model, mel_extractor, val_loader, tokenizer, device)
        dt = time.perf_counter() - t0

        row = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 4),
            "elapsed_s": round(dt, 2),
            **val_metrics,
        }
        history.append(row)

        pass_str = " ".join(f"{k}={v:.3f}" for k, v in val_metrics["pass_cer"].items())
        print(
            f"[epoch {epoch:02d}/{epochs:02d}] loss={avg_loss:.4f} "
            f"val_cer={val_metrics['final_cer']:.3f} ({pass_str}) "
            f"val_wer={val_metrics['final_wer']:.3f} ent={val_metrics['entity_acc']:.3f} "
            f"gates={val_metrics['gate_means']} ({dt:.1f}s)"
        )

        if val_metrics["final_cer"] <= best_cer:
            best_cer = val_metrics["final_cer"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config.to_dict(),
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                },
                ckpt_dir / "best.pt",
            )

    (ckpt_dir / "metrics.json").write_text(
        json.dumps({"summary": summary, "history": history}, indent=2),
        encoding="utf-8",
    )
    return ckpt_dir


def eval_checkpoint(
    ckpt_dir: str | Path,
    data_dir: str | Path,
    onnx_path: str | Path | None = None,
    split: str = "val",
    batch_size: int = 16,
    device_str: str = "auto",
) -> dict[str, Any]:
    """Evaluate a trained PyTorch checkpoint (and optionally an exported ONNX model)."""
    ckpt_root = Path(ckpt_dir)
    data_root = Path(data_dir)
    tokenizer = load_tokenizer(ckpt_root / "tokenizer.json")
    manifest = data_root / f"{split}.jsonl"
    ds = SpeechManifestDataset(manifest, data_root, tokenizer)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_speech_batch)
    mel_extractor = LogMelExtractor()

    if onnx_path is None:
        device = _resolve_device(device_str)
        config = SCLoopConformerConfig.load(ckpt_root / "config.json")
        model = SCLoopConformerCTC(config).to(device)
        ckpt = torch.load(ckpt_root / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        t0 = time.perf_counter()
        metrics = evaluate_pytorch(model, mel_extractor.to(device), loader, tokenizer, device)
        elapsed = time.perf_counter() - t0
    else:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        refs: list[str] = []
        pass_hyps: dict[int, list[str]] = {}
        final_hyps: list[str] = []
        t0 = time.perf_counter()
        for batch in loader:
            mel, mel_len = mel_extractor(batch["waveforms"], batch["wav_lengths"])
            final_logits, stacked_passes, out_len = sess.run(
                None,
                {
                    "mel": mel.numpy().astype(np.float32),
                    "mel_lengths": mel_len.numpy().astype(np.int64),
                },
            )
            refs.extend(batch["texts"])
            for k_idx in range(stacked_passes.shape[0]):
                pass_hyps.setdefault(k_idx + 1, []).extend(
                    tokenizer.ctc_greedy_decode(stacked_passes[k_idx], out_len)
                )
            final_hyps.extend(tokenizer.ctc_greedy_decode(final_logits, out_len))
        elapsed = time.perf_counter() - t0
        metrics = {
            "final_cer": round(cer(refs, final_hyps), 4),
            "final_wer": round(wer(refs, final_hyps), 4),
            "entity_acc": round(entity_accuracy(refs, final_hyps), 4),
            "pass_cer": {f"pass_{k}": round(cer(refs, h), 4) for k, h in sorted(pass_hyps.items())},
            "pass_wer": {f"pass_{k}": round(wer(refs, h), 4) for k, h in sorted(pass_hyps.items())},
        }

    total_audio_s = sum(r.get("duration", 0.0) for r in ds.rows)
    if total_audio_s > 0:
        metrics["rtf"] = round(elapsed / total_audio_s, 4)
    print(json.dumps(metrics, indent=2))
    return metrics


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="SC-Loop-ASR distillation & training CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_synth = sub.add_parser("synth-smoke", help="Generate synthetic Hinglish/English smoke dataset")
    p_synth.add_argument("--out", required=True)
    p_synth.add_argument("--n-train", type=int, default=120)
    p_synth.add_argument("--n-val", type=int, default=30)
    p_synth.add_argument("--seed", type=int, default=42)

    p_pl = sub.add_parser("pseudo-label", help="Pseudo-label audio with a Whisper teacher model")
    p_pl.add_argument("--source", required=True, help="HF dataset ID or local audio directory")
    p_pl.add_argument("--teacher", default="openai/whisper-large-v3-turbo")
    p_pl.add_argument("--out", required=True)
    p_pl.add_argument("--lang", default="hi")
    p_pl.add_argument("--config", default=None)
    p_pl.add_argument("--split", default="train")
    p_pl.add_argument("--max-samples", type=int, default=1000)

    p_tr = sub.add_parser("train", help="Train SCLoopConformerCTC via noisy-student distillation")
    p_tr.add_argument("--data", required=True)
    p_tr.add_argument("--out", required=True)
    p_tr.add_argument("--preset", default="edge", choices=["tiny", "edge", "base"])
    p_tr.add_argument("--epochs", type=int, default=20)
    p_tr.add_argument("--batch-size", type=int, default=16)
    p_tr.add_argument("--lr", type=float, default=1e-3)
    p_tr.add_argument("--num-loops", type=int, default=None)
    p_tr.add_argument("--device", default="auto")
    p_tr.add_argument("--amp", action="store_true")
    p_tr.add_argument("--spm-vocab", type=int, default=0)
    p_tr.add_argument("--no-augment", action="store_true")
    p_tr.add_argument("--self-distill-weight", type=float, default=0.2)

    p_ev = sub.add_parser("eval", help="Evaluate PyTorch or ONNX checkpoint")
    p_ev.add_argument("--ckpt", required=True)
    p_ev.add_argument("--data", required=True)
    p_ev.add_argument("--onnx", default=None)
    p_ev.add_argument("--split", default="val")
    p_ev.add_argument("--batch-size", type=int, default=16)
    p_ev.add_argument("--device", default="auto")

    args = parser.parse_args(argv)
    if args.cmd == "synth-smoke":
        generate_synthetic_dataset(args.out, n_train=args.n_train, n_val=args.n_val, seed=args.seed)
    elif args.cmd == "pseudo-label":
        run_pseudo_label(
            source=args.source,
            teacher=args.teacher,
            out_dir=args.out,
            lang=args.lang,
            config_name=args.config,
            split=args.split,
            max_samples=args.max_samples,
        )
    elif args.cmd == "train":
        train_model(
            data_dir=args.data,
            out_dir=args.out,
            preset=args.preset,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            num_loops=args.num_loops,
            device_str=args.device,
            use_amp=args.amp,
            spm_vocab=args.spm_vocab,
            augment=not args.no_augment,
            self_distill_weight=args.self_distill_weight,
        )
    elif args.cmd == "eval":
        eval_checkpoint(
            ckpt_dir=args.ckpt,
            data_dir=args.data,
            onnx_path=args.onnx,
            split=args.split,
            batch_size=args.batch_size,
            device_str=args.device,
        )


if __name__ == "__main__":
    main()
