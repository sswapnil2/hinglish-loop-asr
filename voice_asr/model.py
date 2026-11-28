"""Self-Conditioned Looped Conformer-CTC (SC-Loop-ASR) architecture."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SCLoopConformerConfig:
    """Configuration for ``SCLoopConformerCTC``."""

    n_mels: int = 80
    vocab_size: int = 180
    d_model: int = 256
    n_heads: int = 4
    ffn_mult: int = 4
    conv_kernel_size: int = 15
    n_prelude: int = 2
    n_loop_layers: int = 4
    n_coda: int = 2
    num_loops: int = 3
    dropout: float = 0.1
    max_seq_len: int = 8192
    rope_theta: float = 10000.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SCLoopConformerConfig":
        return cls(**data)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "SCLoopConformerConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


PRESETS: dict[str, dict[str, int | float]] = {
    "tiny": {
        "d_model": 160,
        "n_heads": 4,
        "ffn_mult": 4,
        "conv_kernel_size": 15,
        "n_prelude": 1,
        "n_loop_layers": 3,
        "n_coda": 1,
        "num_loops": 3,
        "dropout": 0.05,
    },
    "edge": {
        "d_model": 256,
        "n_heads": 4,
        "ffn_mult": 4,
        "conv_kernel_size": 15,
        "n_prelude": 2,
        "n_loop_layers": 4,
        "n_coda": 2,
        "num_loops": 3,
        "dropout": 0.1,
    },
    "base": {
        "d_model": 384,
        "n_heads": 6,
        "ffn_mult": 4,
        "conv_kernel_size": 15,
        "n_prelude": 2,
        "n_loop_layers": 4,
        "n_coda": 2,
        "num_loops": 3,
        "dropout": 0.1,
    },
}


def make_config(preset: str, vocab_size: int, num_loops: int | None = None, **overrides: Any) -> SCLoopConformerConfig:
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}. Expected one of {sorted(PRESETS)}")
    kw: dict[str, Any] = dict(PRESETS[preset])
    kw["vocab_size"] = vocab_size
    if num_loops is not None:
        kw["num_loops"] = num_loops
    kw.update(overrides)
    return SCLoopConformerConfig(**kw)


class RMSNorm(nn.Module):
    """ONNX-friendly Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rms).to(x.dtype) * self.weight


class RotaryEmbedding1D(nn.Module):
    """Real-valued 1D RoPE (no complex ops for clean ONNX opset-17 export)."""

    def __init__(self, head_dim: int, max_seq_len: int = 8192, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta

        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def get_cos_sin(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos = self.cos_cached[:seq_len].to(device=device, dtype=dtype)
        sin = self.sin_cached[:seq_len].to(device=device, dtype=dtype)
        return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply 1D RoPE to ``q`` and ``k`` of shape ``[B, H, T, D]``."""
    cos_b = cos.unsqueeze(0).unsqueeze(0)
    sin_b = sin.unsqueeze(0).unsqueeze(0)
    q_rot = (q * cos_b) + (_rotate_half(q) * sin_b)
    k_rot = (k * cos_b) + (_rotate_half(k) * sin_b)
    return q_rot, k_rot


class Conv2dSubsampling4x(nn.Module):
    """4x time & frequency downsampling stem (100 Hz Log-Mel -> 25 Hz hidden frames)."""

    def __init__(self, n_mels: int, d_model: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, d_model, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(d_model, d_model, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
        )
        f_out = ((n_mels + 1) // 2 + 1) // 2
        self.out_proj = nn.Linear(d_model * f_out, d_model)
        self.norm = RMSNorm(d_model)

    @staticmethod
    def output_length(mel_lengths: torch.Tensor) -> torch.Tensor:
        l1 = torch.div(mel_lengths + 1, 2, rounding_mode="floor")
        l2 = torch.div(l1 + 1, 2, rounding_mode="floor")
        return l2.clamp(min=1)

    def forward(self, mel: torch.Tensor, mel_lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # mel: [B, T, n_mels]
        x = self.conv(mel.unsqueeze(1))  # [B, C, T', F']
        bsz, ch, t_out, f_out = x.shape
        x = x.permute(0, 2, 1, 3).reshape(bsz, t_out, ch * f_out)
        x = self.norm(self.out_proj(x))
        return x, self.output_length(mel_lengths)


class ConformerFFN(nn.Module):
    """Macaron-style Conformer Feed-Forward Network."""

    def __init__(self, d_model: int, ffn_mult: int, dropout: float) -> None:
        super().__init__()
        hidden = d_model * ffn_mult
        self.norm = RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, hidden)
        self.act = nn.SiLU()
        self.drop1 = nn.Dropout(dropout)
        self.w2 = nn.Linear(hidden, d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.drop1(self.act(self.w1(h)))
        return self.drop2(self.w2(h))


class ConformerSelfAttention(nn.Module):
    """Multi-head self-attention with real-valued 1D RoPE."""

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5

        self.norm = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).reshape(bsz, seq_len, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, H, T, D]
        q, k, v = qkv[0], qkv[1], qkv[2]

        q, k = apply_rope(q, k, cos, sin)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        # Mask padded key positions with -1e4 (safe in fp16 AMP and avoids NaN)
        scores = scores.masked_fill(~mask.unsqueeze(1).unsqueeze(2), -1e4)
        attn = self.attn_drop(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, seq_len, self.d_model)
        return self.resid_drop(self.out_proj(out))


class ConformerConvModule(nn.Module):
    """Conformer depthwise-separable convolution using LayerNorm (ONNX & pad safe)."""

    def __init__(self, d_model: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.pw1 = nn.Linear(d_model, 2 * d_model)
        self.dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
        )
        self.post_dw_norm = nn.LayerNorm(d_model)
        self.act = nn.SiLU()
        self.pw2 = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask_f: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        a, b = self.pw1(h).chunk(2, dim=-1)
        h = (a * torch.sigmoid(b)) * mask_f
        h = self.dw(h.transpose(1, 2)).transpose(1, 2)
        h = self.act(self.post_dw_norm(h))
        return self.drop(self.pw2(h)) * mask_f


class ConformerBlock(nn.Module):
    """Standard Macaron Conformer block: FFN/2 -> RoPE-MHSA -> DepthwiseConv -> FFN/2 -> Norm."""

    def __init__(self, d_model: int, n_heads: int, ffn_mult: int, conv_kernel_size: int, dropout: float) -> None:
        super().__init__()
        self.ffn1 = ConformerFFN(d_model, ffn_mult, dropout)
        self.attn = ConformerSelfAttention(d_model, n_heads, dropout)
        self.conv = ConformerConvModule(d_model, conv_kernel_size, dropout)
        self.ffn2 = ConformerFFN(d_model, ffn_mult, dropout)
        self.final_norm = RMSNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor,
        mask_f: torch.Tensor,
    ) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(x)
        x = x + self.attn(x, cos, sin, mask)
        x = x + self.conv(x, mask_f)
        x = x + 0.5 * self.ffn2(x)
        return self.final_norm(x) * mask_f


class DampGate(nn.Module):
    """GLM-5.4-style per-token progressive residual damp gate."""

    def __init__(self, d_model: int, init_bias: float = 0.0) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.proj = nn.Linear(d_model, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, init_bias)

    def forward(self, x_prev: torch.Tensor, h_curr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        beta = torch.sigmoid(self.proj(self.norm(x_prev)))  # [B, T', 1]
        x_next = x_prev + beta * (h_curr - x_prev)
        return x_next, beta


class SCLoopConformerCTC(nn.Module):
    """Self-Conditioned Looped Conformer-CTC.

    Topology:
      Stem (4x subsampling) -> Prelude (unshared) -> LoopCore (shared K times) -> Coda (unshared) -> CTC Head

    Each loop pass k applies:
      1. Step embedding u = x_{k-1} + step_embed[k-1]
      2. Shared Conformer stack h_k = LoopCore(u)
      3. GLM-5.4 DampGate x_tilde_k = x_{k-1} + beta_k * (h_k - x_{k-1})
      4. Intermediate CTC logits z_k = ctc_head(ctc_norm(x_tilde_k))
      5. Self-Conditioning feedback (if k < K): x_k = x_tilde_k + alpha_k * feedback_proj(softmax(z_k))
    """

    def __init__(self, config: SCLoopConformerConfig) -> None:
        super().__init__()
        self.config = config
        head_dim = config.d_model // config.n_heads
        self.rope = RotaryEmbedding1D(head_dim, max_seq_len=config.max_seq_len, theta=config.rope_theta)
        self.stem = Conv2dSubsampling4x(config.n_mels, config.d_model)

        self.prelude = nn.ModuleList(
            [
                ConformerBlock(
                    config.d_model, config.n_heads, config.ffn_mult, config.conv_kernel_size, config.dropout
                )
                for _ in range(config.n_prelude)
            ]
        )
        self.loop_core = nn.ModuleList(
            [
                ConformerBlock(
                    config.d_model, config.n_heads, config.ffn_mult, config.conv_kernel_size, config.dropout
                )
                for _ in range(config.n_loop_layers)
            ]
        )
        self.coda = nn.ModuleList(
            [
                ConformerBlock(
                    config.d_model, config.n_heads, config.ffn_mult, config.conv_kernel_size, config.dropout
                )
                for _ in range(config.n_coda)
            ]
        )

        # Per-pass step embeddings and GLM-5.4 Damp Gates (conservative -> progressive)
        self.step_embed = nn.Parameter(torch.zeros(config.num_loops, 1, 1, config.d_model))
        nn.init.normal_(self.step_embed, std=0.02)

        if config.num_loops == 1:
            gate_biases = [0.0]
        else:
            gate_biases = [
                -1.5 + 3.0 * (i / float(config.num_loops - 1)) for i in range(config.num_loops)
            ]
        self.damp_gates = nn.ModuleList(
            [DampGate(config.d_model, init_bias=b) for b in gate_biases]
        )

        # Shared CTC head and Self-Conditioning probability feedback
        self.ctc_norm = RMSNorm(config.d_model)
        self.ctc_head = nn.Linear(config.d_model, config.vocab_size)

        self.feedback_proj = nn.Linear(config.vocab_size, config.d_model, bias=False)
        nn.init.zeros_(self.feedback_proj.weight)
        if config.num_loops > 1:
            self.feedback_alphas = nn.Parameter(torch.full((config.num_loops - 1,), 0.5))
        else:
            self.register_parameter("feedback_alphas", None)

    def _run_stack(
        self,
        blocks: nn.ModuleList,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor,
        mask_f: torch.Tensor,
    ) -> torch.Tensor:
        for block in blocks:
            x = block(x, cos, sin, mask, mask_f)
        return x

    def forward(
        self,
        mel: torch.Tensor,
        mel_lengths: torch.Tensor | None = None,
        return_all_passes: bool = True,
        early_exit_threshold: float | None = None,
    ) -> dict[str, Any]:
        if mel_lengths is None:
            mel_lengths = torch.full((mel.size(0),), mel.size(1), dtype=torch.long, device=mel.device)

        x, out_lengths = self.stem(mel, mel_lengths)  # [B, T', d_model]
        t_out = x.size(1)
        out_lengths = out_lengths.clamp(min=1, max=t_out)

        t_idx = torch.arange(t_out, device=x.device).unsqueeze(0)
        mask = t_idx < out_lengths.unsqueeze(1)  # [B, T'] bool
        mask_f = mask.unsqueeze(-1).to(dtype=x.dtype)  # [B, T', 1]
        x = x * mask_f

        cos, sin = self.rope.get_cos_sin(t_out, device=x.device, dtype=x.dtype)

        # 1. Prelude
        x = self._run_stack(self.prelude, x, cos, sin, mask, mask_f)

        # 2. Weight-shared Loop Core with Damp Gates + Self-Conditioning
        pass_logits: list[torch.Tensor] = []
        gate_means: list[torch.Tensor] = []
        x_curr = x
        x_tilde = x
        passes_executed = 0

        for k in range(self.config.num_loops):
            passes_executed += 1
            u = (x_curr + self.step_embed[k]) * mask_f
            h_k = self._run_stack(self.loop_core, u, cos, sin, mask, mask_f)
            x_tilde, beta_k = self.damp_gates[k](x_curr, h_k)
            x_tilde = x_tilde * mask_f

            z_k = self.ctc_head(self.ctc_norm(x_tilde))
            if return_all_passes or k == self.config.num_loops - 1:
                pass_logits.append(z_k)

            # Masked mean damp gate value
            denom = mask_f.sum().clamp(min=1.0)
            gate_means.append((beta_k * mask_f).sum() / denom)

            # Optional inference-time early exit (PyTorch path)
            if early_exit_threshold is not None and k < self.config.num_loops - 1:
                with torch.no_grad():
                    probs = torch.softmax(z_k, dim=-1)
                    max_p, argmax_id = probs.max(dim=-1)
                    non_blank = (argmax_id != 0) & mask
                    if non_blank.any():
                        mean_conf = max_p[non_blank].mean().item()
                    else:
                        mean_conf = max_p[mask].mean().item()
                    if mean_conf >= early_exit_threshold:
                        break

            if k < self.config.num_loops - 1:
                p_k = torch.softmax(z_k, dim=-1)
                fb = self.feedback_proj(p_k) * mask_f
                x_curr = x_tilde + self.feedback_alphas[k] * fb

        # 3. Coda
        h_final = self._run_stack(self.coda, x_tilde, cos, sin, mask, mask_f)
        final_logits = self.ctc_head(self.ctc_norm(h_final))

        return {
            "final_logits": final_logits,
            "pass_logits": pass_logits,
            "out_lengths": out_lengths,
            "gate_means": gate_means,
            "passes_executed": passes_executed,
        }

    @torch.no_grad()
    def decode_per_pass(
        self,
        mel: torch.Tensor,
        mel_lengths: torch.Tensor | None,
        tokenizer: Any,
    ) -> dict[str, list[str]]:
        """Decode every intermediate loop pass and the final Coda output."""
        was_training = self.training
        self.eval()
        out = self.forward(mel, mel_lengths, return_all_passes=True)
        out_lens = out["out_lengths"]
        decoded: dict[str, list[str]] = {}
        for idx, z_k in enumerate(out["pass_logits"], start=1):
            decoded[f"pass_{idx}"] = tokenizer.ctc_greedy_decode(z_k, out_lens)
        decoded["final"] = tokenizer.ctc_greedy_decode(out["final_logits"], out_lens)
        if was_training:
            self.train()
        return decoded

    def summary(self) -> dict[str, Any]:
        """Return parameter count, weight-sharing savings, effective depth, and size estimates."""
        physical_params = sum(p.numel() for p in self.parameters())
        loop_core_params = sum(p.numel() for p in self.loop_core.parameters())
        saved_params = loop_core_params * max(0, self.config.num_loops - 1)
        equivalent_unshared = physical_params + saved_params
        physical_layers = self.config.n_prelude + self.config.n_loop_layers + self.config.n_coda
        effective_layers = (
            self.config.n_prelude
            + self.config.num_loops * self.config.n_loop_layers
            + self.config.n_coda
        )
        return {
            "physical_params": physical_params,
            "equivalent_unshared_params": equivalent_unshared,
            "param_savings_pct": round(100.0 * saved_params / max(1, equivalent_unshared), 2),
            "physical_layers": physical_layers,
            "effective_layers": effective_layers,
            "num_loops": self.config.num_loops,
            "est_fp32_mb": round(physical_params * 4 / (1024 * 1024), 2),
            "est_int8_mb": round(physical_params * 1 / (1024 * 1024), 2),
        }


class ONNXLoopASRWrapper(nn.Module):
    """Pure-tensor wrapper for clean ONNX export (returns tuple instead of dict)."""

    def __init__(self, model: SCLoopConformerCTC) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, mel: torch.Tensor, mel_lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.model(mel, mel_lengths, return_all_passes=True, early_exit_threshold=None)
        stacked_passes = torch.stack(out["pass_logits"], dim=0)  # [K, B, T', V]
        return out["final_logits"], stacked_passes, out["out_lengths"]
