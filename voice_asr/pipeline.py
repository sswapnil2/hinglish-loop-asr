"""Offline E2E Voice Pipeline: Audio -> VAD -> SC-Loop-ASR (INT8 ONNX/PyTorch) -> Summary/Reminders/Entities."""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from voice_asr.features import SAMPLE_RATE, LogMelExtractor, load_audio_16k
from voice_asr.model import SCLoopConformerCTC, SCLoopConformerConfig
from voice_asr.tokenizer import load_tokenizer


@dataclass
class SpeechSegment:
    """Detected speech segment in seconds alongside its 16 kHz waveform slice."""

    start_s: float
    end_s: float
    waveform: torch.Tensor


class EnergyVAD:
    """Lightweight adaptive-threshold energy VAD (zero external weights required)."""

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        frame_ms: int = 20,
        min_rms: float = 0.015,
        snr_factor: float = 2.5,
        min_speech_ms: int = 200,
        min_silence_ms: int = 350,
        pad_ms: int = 120,
        max_segment_s: float = 20.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_samples = max(1, int(sample_rate * frame_ms / 1000))
        self.min_rms = min_rms
        self.snr_factor = snr_factor
        self.min_speech_frames = max(1, min_speech_ms // frame_ms)
        self.min_silence_frames = max(1, min_silence_ms // frame_ms)
        self.pad_frames = max(0, pad_ms // frame_ms)
        self.max_segment_frames = max(1, int(max_segment_s * 1000 // frame_ms))

    def split(self, waveform: torch.Tensor) -> list[SpeechSegment]:
        wav = waveform.detach().cpu().float().reshape(-1)
        n_samples = wav.numel()
        if n_samples == 0:
            return []

        n_frames = max(1, n_samples // self.frame_samples)
        trimmed = wav[: n_frames * self.frame_samples].view(n_frames, self.frame_samples)
        rms = torch.sqrt(trimmed.pow(2).mean(dim=1).clamp(min=1e-10)).numpy()

        noise_floor = float(np.percentile(rms, 20))
        peak_rms = float(rms.max())
        if peak_rms < 1e-4:
            return []
        thresh = max(self.min_rms, min(peak_rms * 0.4, max(noise_floor, 1e-4) * self.snr_factor))
        active = rms >= thresh

        # Hangover bridging across short intra-utterance pauses
        segments_idx: list[tuple[int, int]] = []
        in_speech = False
        start_f = 0
        silence_run = 0

        for f_idx, is_sp in enumerate(active):
            if is_sp:
                if not in_speech:
                    in_speech = True
                    start_f = f_idx
                silence_run = 0
                if (f_idx - start_f + 1) >= self.max_segment_frames:
                    segments_idx.append((start_f, f_idx + 1))
                    in_speech = False
                    silence_run = 0
            else:
                if in_speech:
                    silence_run += 1
                    if silence_run >= self.min_silence_frames:
                        end_f = f_idx - silence_run + 1
                        if (end_f - start_f) >= self.min_speech_frames:
                            segments_idx.append((start_f, end_f))
                        in_speech = False
                        silence_run = 0

        if in_speech:
            end_f = n_frames - silence_run
            if (end_f - start_f) >= self.min_speech_frames:
                segments_idx.append((start_f, end_f))

        # Fallback: if audio has audible energy but didn't cross duration filter, treat whole clip as 1 segment
        if not segments_idx and peak_rms >= self.min_rms:
            segments_idx.append((0, n_frames))

        out: list[SpeechSegment] = []
        for s_f, e_f in segments_idx:
            ps = max(0, s_f - self.pad_frames) * self.frame_samples
            pe = min(n_samples, (e_f + self.pad_frames) * self.frame_samples)
            if pe > ps:
                out.append(
                    SpeechSegment(
                        start_s=round(ps / float(self.sample_rate), 3),
                        end_s=round(pe / float(self.sample_rate), 3),
                        waveform=wav[ps:pe],
                    )
                )
        return out


class OnDeviceTranscriber:
    """Runs SC-Loop-ASR via INT8/FP32 ONNXRuntime or PyTorch checkpoint."""

    def __init__(
        self,
        ckpt_dir: str | Path,
        onnx_path: str | Path | None = None,
        early_exit_threshold: float | None = None,
    ) -> None:
        self.ckpt_root = Path(ckpt_dir)
        self.config = SCLoopConformerConfig.load(self.ckpt_root / "config.json")
        self.tokenizer = load_tokenizer(self.ckpt_root / "tokenizer.json")
        self.mel_extractor = LogMelExtractor(n_mels=self.config.n_mels)
        self.early_exit_threshold = early_exit_threshold

        self.ort_session = None
        self.pt_model: SCLoopConformerCTC | None = None
        if onnx_path is not None:
            import onnxruntime as ort

            self.ort_session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        else:
            model = SCLoopConformerCTC(self.config)
            ckpt = torch.load(self.ckpt_root / "best.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            self.pt_model = model

    def transcribe_segment(self, waveform: torch.Tensor) -> dict[str, Any]:
        wav = waveform.reshape(1, -1).float()
        wav_len = torch.tensor([wav.size(1)], dtype=torch.long)
        mel, mel_len = self.mel_extractor(wav, wav_len)

        t0 = time.perf_counter()
        if self.ort_session is not None:
            final_logits, stacked_passes, out_len = self.ort_session.run(
                None,
                {
                    "mel": mel.numpy().astype(np.float32),
                    "mel_lengths": mel_len.numpy().astype(np.int64),
                },
            )
            text = self.tokenizer.ctc_greedy_decode(final_logits, out_len)[0]
            pass_texts = {
                f"pass_{i + 1}": self.tokenizer.ctc_greedy_decode(stacked_passes[i], out_len)[0]
                for i in range(stacked_passes.shape[0])
            }
        else:
            assert self.pt_model is not None
            with torch.no_grad():
                out = self.pt_model(
                    mel,
                    mel_len,
                    return_all_passes=True,
                    early_exit_threshold=self.early_exit_threshold,
                )
            out_len = out["out_lengths"]
            text = self.tokenizer.ctc_greedy_decode(out["final_logits"], out_len)[0]
            pass_texts = {
                f"pass_{i + 1}": self.tokenizer.ctc_greedy_decode(z_k, out_len)[0]
                for i, z_k in enumerate(out["pass_logits"])
            }
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {"text": text, "pass_texts": pass_texts, "latency_ms": round(latency_ms, 2)}

    def transcribe_recording(
        self,
        audio: str | Path | torch.Tensor,
        vad: EnergyVAD | None = None,
    ) -> dict[str, Any]:
        wav = load_audio_16k(audio) if isinstance(audio, (str, Path)) else audio.detach().cpu().float()
        vad = vad or EnergyVAD()
        segments = vad.split(wav)

        out_segments: list[dict[str, Any]] = []
        total_compute_ms = 0.0
        for seg in segments:
            res = self.transcribe_segment(seg.waveform)
            total_compute_ms += res["latency_ms"]
            if res["text"]:
                out_segments.append(
                    {
                        "start_s": seg.start_s,
                        "end_s": seg.end_s,
                        "text": res["text"],
                        "pass_texts": res["pass_texts"],
                    }
                )

        transcript = " ".join(s["text"] for s in out_segments).strip()
        audio_duration_s = wav.numel() / float(SAMPLE_RATE)
        return {
            "transcript": transcript,
            "segments": out_segments,
            "audio_duration_s": round(audio_duration_s, 3),
            "asr_compute_ms": round(total_compute_ms, 2),
            "rtf": round((total_compute_ms / 1000.0) / max(1e-6, audio_duration_s), 4),
        }


class StructuredPostProcessor:
    """Extracts summary, reminders, and Indian entities (amounts/dates/times) offline."""

    _AMOUNT_RE = re.compile(
        r"(?:₹|rs\.?|rupees?|inr)\s*\d+(?:[.,]\d+)?|\d+(?:[.,]\d+)?\s*(?:rs\.?|rupees?|inr|lakh|lakhs|crore|crores)\b",
        re.IGNORECASE,
    )
    _TIME_DATE_RE = re.compile(
        r"\b(?:\d{1,2}(?::\d{2})?\s*(?:am|pm|baje)|"
        r"\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*|"
        r"kal|aaj|parso|sham|subah|tomorrow|today|tonight|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
        re.IGNORECASE,
    )
    _NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
    _REMINDER_TRIGGER_RE = re.compile(
        r"\b(remind|reminder|pay|bill|call|meeting|send|due|yaad|karna|baje|kal|aaj|tomorrow|today|before)\b",
        re.IGNORECASE,
    )

    def __init__(self, llm_model: str | None = None) -> None:
        self.llm_model = llm_model

    def extract(self, transcript: str, segments: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        clauses = [s["text"].strip() for s in (segments or []) if s.get("text", "").strip()]
        if not clauses and transcript.strip():
            clauses = [c.strip() for c in re.split(r"[.?!]+", transcript) if c.strip()]

        amounts = sorted({m.group(0).strip() for m in self._AMOUNT_RE.finditer(transcript)})
        dates_times = sorted({m.group(0).strip() for m in self._TIME_DATE_RE.finditer(transcript)})
        numbers = sorted({m.group(0).strip() for m in self._NUMBER_RE.finditer(transcript)})

        reminders: list[dict[str, Any]] = []
        for clause in clauses:
            if self._REMINDER_TRIGGER_RE.search(clause):
                t_hits = [m.group(0).strip() for m in self._TIME_DATE_RE.finditer(clause)]
                reminders.append(
                    {
                        "task": clause,
                        "time_text": ", ".join(dict.fromkeys(t_hits)) if t_hits else "unspecified",
                    }
                )

        summary = list(dict.fromkeys(clauses))[:5]
        result = {
            "summary": summary,
            "reminders": reminders,
            "entities": {
                "amounts": amounts,
                "dates_times": dates_times,
                "numbers": numbers,
            },
        }

        if self.llm_model and transcript.strip():
            neural = self._try_local_llm(transcript)
            if neural is not None:
                result["llm_extraction"] = neural
        return result

    def _try_local_llm(self, transcript: str) -> dict[str, Any] | None:
        try:
            from transformers import pipeline

            gen = pipeline("text-generation", model=self.llm_model, device_map="auto")
            prompt = (
                "Extract JSON with keys summary, reminders, amounts, dates_times from this transcript:\n"
                f"{transcript}\nJSON:"
            )
            out = gen(prompt, max_new_tokens=160, do_sample=False)[0]["generated_text"]
            raw_json = out.split("JSON:", 1)[-1].strip()
            start = raw_json.find("{")
            end = raw_json.rfind("}")
            if start != -1 and end > start:
                return json.loads(raw_json[start : end + 1])
        except Exception:
            return None
        return None


def run_pipeline(
    audio_path: str | Path,
    ckpt_dir: str | Path,
    onnx_path: str | Path | None = None,
    llm_model: str | None = None,
    early_exit_threshold: float | None = None,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run full offline pipeline: Audio -> VAD -> SC-Loop-ASR -> Structured JSON."""
    transcriber = OnDeviceTranscriber(
        ckpt_dir=ckpt_dir,
        onnx_path=onnx_path,
        early_exit_threshold=early_exit_threshold,
    )
    asr_out = transcriber.transcribe_recording(audio_path)
    post = StructuredPostProcessor(llm_model=llm_model).extract(
        asr_out["transcript"],
        asr_out["segments"],
    )
    payload = {
        "audio": str(audio_path),
        "backend": "onnx" if onnx_path else "pytorch",
        **asr_out,
        **post,
    }
    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Offline E2E Voice Pipeline")
    parser.add_argument("--audio", required=True, help="Path to input audio file (WAV/FLAC/etc.)")
    parser.add_argument("--ckpt", required=True, help="Trained checkpoint directory")
    parser.add_argument("--onnx", default=None, help="Optional INT8/FP32 ONNX model path")
    parser.add_argument("--llm", default=None, help="Optional local HF LLM for neural JSON extraction")
    parser.add_argument("--early-exit", type=float, default=None, help="Early-exit confidence (PyTorch mode)")
    parser.add_argument("--out", default=None, help="Optional output JSON path")
    args = parser.parse_args(argv)

    payload = run_pipeline(
        audio_path=args.audio,
        ckpt_dir=args.ckpt,
        onnx_path=args.onnx,
        llm_model=args.llm,
        early_exit_threshold=args.early_exit,
        out_path=args.out,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
