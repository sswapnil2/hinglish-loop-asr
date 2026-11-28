"""Pure-PyTorch audio I/O, 80-bin Log-Mel extraction, and Indian acoustic augmentation."""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SAMPLE_RATE = 16000


def _resample_1d(waveform: torch.Tensor, orig_sr: int, target_sr: int = SAMPLE_RATE) -> torch.Tensor:
    """Resample 1D float tensor from orig_sr to target_sr using PyTorch linear interpolation."""
    if orig_sr == target_sr or waveform.numel() == 0:
        return waveform
    new_len = max(1, int(round(waveform.numel() * (target_sr / float(orig_sr)))))
    resized = F.interpolate(
        waveform.view(1, 1, -1),
        size=new_len,
        mode="linear",
        align_corners=False,
    )
    return resized.view(-1)


def load_audio_16k(path: str | Path) -> torch.Tensor:
    """Load an audio file as mono float32 16 kHz tensor in [-1, 1].

    Uses stdlib ``wave`` for PCM WAVs and falls back to ``soundfile`` when available.
    """
    p = Path(path)
    if p.suffix.lower() == ".wav":
        try:
            with wave.open(str(p), "rb") as wf:
                n_channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                sr = wf.getframerate()
                n_frames = wf.getnframes()
                raw = wf.readframes(n_frames)
            if sampwidth == 2:
                arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            elif sampwidth == 4:
                arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
            elif sampwidth == 1:
                arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            else:
                raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")
            if n_channels > 1:
                arr = arr.reshape(-1, n_channels).mean(axis=1)
            tensor = torch.from_numpy(np.ascontiguousarray(arr))
            return _resample_1d(tensor, sr, SAMPLE_RATE)
        except wave.Error:
            pass

    try:
        import soundfile as sf  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            f"Cannot read {p}: non-PCM WAV or non-WAV format requires 'soundfile'."
        ) from exc

    data, sr = sf.read(str(p), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    tensor = torch.from_numpy(np.ascontiguousarray(mono))
    return _resample_1d(tensor, int(sr), SAMPLE_RATE)


def save_wav_16k(path: str | Path, waveform: torch.Tensor | np.ndarray, sample_rate: int = SAMPLE_RATE) -> Path:
    """Write a mono float waveform in [-1, 1] to a 16-bit PCM WAV file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(waveform, torch.Tensor):
        arr = waveform.detach().cpu().float().numpy()
    else:
        arr = np.asarray(waveform, dtype=np.float32)
    arr = np.clip(arr.reshape(-1), -1.0, 1.0)
    pcm = (arr * 32767.0).round().astype(np.int16)
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return p


def _hz_to_mel_htk(hz: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + hz / 700.0)


def _mel_to_hz_htk(mel: torch.Tensor) -> torch.Tensor:
    return 700.0 * (torch.pow(10.0, mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = 400,
    n_mels: int = 80,
    f_min: float = 20.0,
    f_max: float | None = None,
) -> torch.Tensor:
    """Build an HTK triangular Mel filterbank matrix of shape [n_fft // 2 + 1, n_mels]."""
    if f_max is None:
        f_max = sample_rate / 2.0
    n_freqs = n_fft // 2 + 1
    fft_freqs = torch.linspace(0.0, sample_rate / 2.0, n_freqs)

    mel_min = _hz_to_mel_htk(torch.tensor(f_min, dtype=torch.float32))
    mel_max = _hz_to_mel_htk(torch.tensor(f_max, dtype=torch.float32))
    mel_points = torch.linspace(mel_min.item(), mel_max.item(), n_mels + 2)
    hz_points = _mel_to_hz_htk(mel_points)

    f_diff = hz_points[1:] - hz_points[:-1]
    slopes = hz_points.unsqueeze(0) - fft_freqs.unsqueeze(1)  # [n_freqs, n_mels + 2]

    down_slopes = (-slopes[:, :-2]) / f_diff[:-1].clamp(min=1e-12)
    up_slopes = slopes[:, 2:] / f_diff[1:].clamp(min=1e-12)
    fb = torch.maximum(torch.zeros(1), torch.minimum(down_slopes, up_slopes))

    # Slaney-style area normalization so filter responses stay comparable across bands
    enorm = 2.0 / (hz_points[2 : n_mels + 2] - hz_points[:n_mels]).clamp(min=1e-12)
    fb = fb * enorm.unsqueeze(0)
    return fb


class LogMelExtractor(nn.Module):
    """Extract normalized 80-bin Log-Mel spectrograms from 16 kHz waveforms.

    Input: ``waveform`` of shape ``[B, N]`` (or ``[N]``) and optional ``wav_lengths`` ``[B]``.
    Output: ``(mel, mel_lengths)`` where ``mel`` has shape ``[B, T, n_mels]`` at 100 Hz.
    """

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        n_fft: int = 400,
        hop_length: int = 160,
        win_length: int = 400,
        n_mels: int = 80,
        f_min: float = 20.0,
        f_max: float = 7600.0,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.n_mels = n_mels
        self.normalize = normalize

        self.register_buffer("window", torch.hann_window(win_length), persistent=False)
        self.register_buffer(
            "mel_fb",
            build_mel_filterbank(sample_rate=sample_rate, n_fft=n_fft, n_mels=n_mels, f_min=f_min, f_max=f_max),
            persistent=False,
        )

    def output_length(self, wav_lengths: torch.Tensor) -> torch.Tensor:
        """Compute valid STFT frame count matching ``center=True`` padding."""
        return torch.div(wav_lengths, self.hop_length, rounding_mode="floor") + 1

    @torch.no_grad()
    def forward(
        self,
        waveform: torch.Tensor,
        wav_lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        batch_size, n_samples = waveform.shape
        if wav_lengths is None:
            wav_lengths = torch.full((batch_size,), n_samples, dtype=torch.long, device=waveform.device)

        # Pad short waveforms so STFT center=True reflection/zero padding never fails
        min_samples = max(self.n_fft, 1)
        if n_samples < min_samples:
            waveform = F.pad(waveform, (0, min_samples - n_samples))

        spec = torch.stft(
            waveform.float(),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window.to(device=waveform.device, dtype=torch.float32),
            center=True,
            pad_mode="constant",
            return_complex=True,
        )
        power = spec.real.pow(2) + spec.imag.pow(2)  # [B, F, T]
        mel = torch.matmul(power.transpose(1, 2), self.mel_fb.to(device=waveform.device, dtype=torch.float32))
        log_mel = torch.log(mel.clamp(min=1e-5))  # [B, T, n_mels]

        max_t = log_mel.size(1)
        mel_lengths = self.output_length(wav_lengths).clamp(min=1, max=max_t)

        if self.normalize:
            t_idx = torch.arange(max_t, device=waveform.device).unsqueeze(0)
            mask = (t_idx < mel_lengths.unsqueeze(1)).unsqueeze(-1).float()  # [B, T, 1]
            denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            mean = (log_mel * mask).sum(dim=1, keepdim=True) / denom
            var = ((log_mel - mean).pow(2) * mask).sum(dim=1, keepdim=True) / denom
            std = torch.sqrt(var.clamp(min=1e-5))
            log_mel = ((log_mel - mean) / std) * mask

        return log_mel, mel_lengths


class IndianAudioAugmentor(nn.Module):
    """Simulates low-end Indian acoustic environments during noisy-student distillation.

    Applies random combinations of:
      1. 50 Hz mains / ceiling-fan hum + harmonics (100, 150, 200 Hz)
      2. Additive background noise (8-25 dB SNR)
      3. Cheap phone-mic 1st-order low-pass roll-off
      4. Random gain scaling
    """

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        p_hum: float = 0.6,
        p_noise: float = 0.8,
        p_lowpass: float = 0.4,
        snr_range: tuple[float, float] = (8.0, 25.0),
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.p_hum = p_hum
        self.p_noise = p_noise
        self.p_lowpass = p_lowpass
        self.snr_range = snr_range

    @torch.no_grad()
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Augment a 1D or 2D ``[B, N]`` waveform in-place-safe fashion."""
        squeeze = waveform.dim() == 1
        x = waveform.unsqueeze(0).clone() if squeeze else waveform.clone()
        bsz, n_samples = x.shape
        device = x.device
        t = torch.arange(n_samples, device=device, dtype=torch.float32) / float(self.sample_rate)

        for i in range(bsz):
            sig = x[i]
            sig_rms = torch.sqrt(sig.pow(2).mean().clamp(min=1e-8))

            # 1. Ceiling fan / 50 Hz mains hum
            if torch.rand(1, device=device).item() < self.p_hum:
                base_freq = 50.0 + (torch.rand(1, device=device).item() - 0.5) * 4.0
                hum = torch.zeros_like(sig)
                for h_idx, amp in enumerate((1.0, 0.5, 0.3, 0.15), start=1):
                    phase = torch.rand(1, device=device).item() * 2.0 * math.pi
                    hum = hum + amp * torch.sin(2.0 * math.pi * (base_freq * h_idx) * t + phase)
                hum_scale = (0.04 + torch.rand(1, device=device).item() * 0.12) * sig_rms
                sig = sig + hum * (hum_scale / hum.std().clamp(min=1e-6))

            # 2. Phone-mic low-pass approximation (IIR-like 3-tap weighted average)
            if torch.rand(1, device=device).item() < self.p_lowpass and n_samples >= 3:
                alpha = 0.25 + torch.rand(1, device=device).item() * 0.35
                padded = F.pad(sig.view(1, 1, -1), (1, 1), mode="replicate")
                kernel = torch.tensor(
                    [[[alpha * 0.5, 1.0 - alpha, alpha * 0.5]]],
                    device=device,
                    dtype=torch.float32,
                )
                sig = F.conv1d(padded, kernel).view(-1)

            # 3. Additive Gaussian / pink-like noise at random SNR
            if torch.rand(1, device=device).item() < self.p_noise:
                snr_db = self.snr_range[0] + torch.rand(1, device=device).item() * (
                    self.snr_range[1] - self.snr_range[0]
                )
                noise = torch.randn_like(sig)
                if n_samples >= 5 and torch.rand(1, device=device).item() < 0.5:
                    # Slight temporal smoothing creates pink/brown room-ambience texture
                    noise = F.avg_pool1d(noise.view(1, 1, -1), kernel_size=3, stride=1, padding=1).view(-1)
                noise_rms = torch.sqrt(noise.pow(2).mean().clamp(min=1e-8))
                target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
                sig = sig + noise * (target_noise_rms / noise_rms)

            # 4. Random mic gain jitter
            gain = 0.65 + torch.rand(1, device=device).item() * 0.65
            x[i] = torch.clamp(sig * gain, -1.0, 1.0)

        return x.squeeze(0) if squeeze else x


class SpecAugment(nn.Module):
    """Frequency and time masking on ``[B, T, F]`` Log-Mel tensors during training."""

    def __init__(
        self,
        freq_mask_param: int = 12,
        time_mask_param: int = 20,
        num_freq_masks: int = 2,
        num_time_masks: int = 2,
    ) -> None:
        super().__init__()
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.num_freq_masks = num_freq_masks
        self.num_time_masks = num_time_masks

    def forward(self, mel: torch.Tensor, mel_lengths: torch.Tensor | None = None) -> torch.Tensor:
        if not self.training:
            return mel
        out = mel.clone()
        bsz, max_t, n_mels = out.shape
        device = out.device

        for i in range(bsz):
            t_len = int(mel_lengths[i].item()) if mel_lengths is not None else max_t
            for _ in range(self.num_freq_masks):
                f = int(torch.randint(0, min(self.freq_mask_param, n_mels) + 1, (1,), device=device).item())
                if f > 0:
                    f0 = int(torch.randint(0, max(1, n_mels - f + 1), (1,), device=device).item())
                    out[i, :, f0 : f0 + f] = 0.0

            max_mask_t = min(self.time_mask_param, max(1, t_len // 5))
            for _ in range(self.num_time_masks):
                t_w = int(torch.randint(0, max_mask_t + 1, (1,), device=device).item())
                if t_w > 0 and t_len > t_w:
                    t0 = int(torch.randint(0, t_len - t_w + 1, (1,), device=device).item())
                    out[i, t0 : t0 + t_w, :] = 0.0
        return out
