"""Pruned & Damp-Gated Looped Whisper (< 100 MB) for Hinglish distillation and edge deployment."""

from __future__ import annotations

import copy
import inspect
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors
from transformers import WhisperConfig, WhisperForConditionalGeneration
from transformers.cache_utils import Cache, DynamicCache, DynamicLayer, EncoderDecoderCache
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import (
    BaseModelOutput,
    BaseModelOutputWithPastAndCrossAttentions,
    Seq2SeqLMOutput,
)
from transformers.models.whisper.modeling_whisper import (
    WhisperDecoder,
    WhisperDecoderLayer,
    WhisperEncoder,
    WhisperEncoderLayer,
    WhisperModel,
)

# transformers >= 5.3x migrated `past_key_values=` -> `cache=` across mask & layer APIs
_CACHE_KWARG = (
    "cache"
    if (
        "cache" in inspect.signature(create_causal_mask).parameters
        or "cache" in inspect.signature(WhisperDecoderLayer.forward).parameters
    )
    else "past_key_values"
)


@dataclass
class LoopedWhisperTopology:
    """Layer pruning & looping topology on top of a WhisperConfig."""

    enc_prelude: int = 1
    enc_loop_layers: int = 3
    enc_coda: int = 1
    enc_num_loops: int = 3
    dec_prelude: int = 1
    dec_loop_layers: int = 1
    dec_coda: int = 1
    dec_num_loops: int = 3
    adapter_rank: int = 16

    @property
    def physical_encoder_layers(self) -> int:
        return self.enc_prelude + self.enc_loop_layers + self.enc_coda

    @property
    def effective_encoder_layers(self) -> int:
        return self.enc_prelude + self.enc_num_loops * self.enc_loop_layers + self.enc_coda

    @property
    def physical_decoder_layers(self) -> int:
        return self.dec_prelude + self.dec_loop_layers + self.dec_coda

    @property
    def effective_decoder_layers(self) -> int:
        return self.dec_prelude + self.dec_num_loops * self.dec_loop_layers + self.dec_coda

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LoopedWhisperTopology":
        return cls(**data)


LOOP_WHISPER_PRESETS: dict[str, LoopedWhisperTopology] = {
    # Intact 12-layer encoder + 3->5 Damp-Gated Looped Decoder (~82 MB packed Q4 with embed_bits=4)
    "distil-loop-small": LoopedWhisperTopology(
        enc_prelude=12,
        enc_loop_layers=0,
        enc_coda=0,
        enc_num_loops=0,
        dec_prelude=1,
        dec_loop_layers=1,
        dec_coda=1,
        dec_num_loops=3,
        adapter_rank=16,
    ),
    # Intact 12-layer encoder + 4->6 Damp-Gated Looped Decoder (~96.5 MB in group-64/32 asym INT4)
    "distil-loop-small-4dec": LoopedWhisperTopology(
        enc_prelude=12,
        enc_loop_layers=0,
        enc_coda=0,
        enc_num_loops=0,
        dec_prelude=1,
        dec_loop_layers=2,
        dec_coda=1,
        dec_num_loops=2,
        adapter_rank=16,
    ),
    # Intact 12-layer encoder + 2->4 Damp-Gated Looped Decoder (<100 MB even with INT8 embeddings)
    "distil-loop-small-2dec": LoopedWhisperTopology(
        enc_prelude=12,
        enc_loop_layers=0,
        enc_coda=0,
        enc_num_loops=0,
        dec_prelude=1,
        dec_loop_layers=1,
        dec_coda=0,
        dec_num_loops=3,
        adapter_rank=16,
    ),
    # From whisper-small (12/12 -> 5/3 physical, 11/5 effective): ~75 MB packed Q4 (INT4 linear + INT8 tied embed)
    "small-under100mb": LoopedWhisperTopology(
        enc_prelude=1,
        enc_loop_layers=3,
        enc_coda=1,
        enc_num_loops=3,
        dec_prelude=1,
        dec_loop_layers=1,
        dec_coda=1,
        dec_num_loops=3,
        adapter_rank=16,
    ),
    # From whisper-base (6/6 -> 4/3 physical, 8/5 effective): ~48 MB INT8 / ~32 MB Q4
    "base-under50mb": LoopedWhisperTopology(
        enc_prelude=1,
        enc_loop_layers=2,
        enc_coda=1,
        enc_num_loops=3,
        dec_prelude=1,
        dec_loop_layers=1,
        dec_coda=1,
        dec_num_loops=3,
        adapter_rank=16,
    ),
    # Tiny preset for offline unit & smoke tests
    "tiny-smoke": LoopedWhisperTopology(
        enc_prelude=1,
        enc_loop_layers=2,
        enc_coda=1,
        enc_num_loops=2,
        dec_prelude=1,
        dec_loop_layers=1,
        dec_coda=1,
        dec_num_loops=2,
        adapter_rank=8,
    ),
}


def get_topology(preset_or_topology: str | LoopedWhisperTopology) -> LoopedWhisperTopology:
    if isinstance(preset_or_topology, LoopedWhisperTopology):
        return preset_or_topology
    if preset_or_topology not in LOOP_WHISPER_PRESETS:
        raise ValueError(
            f"Unknown LoopedWhisper preset {preset_or_topology!r}. "
            f"Available: {sorted(LOOP_WHISPER_PRESETS)}"
        )
    return copy.deepcopy(LOOP_WHISPER_PRESETS[preset_or_topology])


class WhisperDampGate(nn.Module):
    """GLM-5.4-style per-token progressive damp gate: x_next = x_prev + beta * (h_curr - x_prev)."""

    def __init__(self, d_model: int, init_bias: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, init_bias)

    def forward(self, x_prev: torch.Tensor, h_curr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        beta = torch.sigmoid(self.proj(self.norm(x_prev)))
        return x_prev + beta * (h_curr - x_prev), beta


class PassLoRAAdapter(nn.Module):
    """Tiny per-pass residual bottleneck adapter so shared loop layers specialize per iteration."""

    def __init__(self, d_model: int, rank: int = 16) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.down = nn.Linear(d_model, rank, bias=False)
        self.up = nn.Linear(rank, d_model, bias=False)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.up(F.silu(self.down(self.norm(x))))


def _gate_init_biases(num_loops: int) -> list[float]:
    if num_loops <= 1:
        return [0.0]
    return [-1.5 + 3.0 * (i / float(num_loops - 1)) for i in range(num_loops)]


def _select_source_indices(n_src: int, n_prelude: int, n_loop: int, n_coda: int) -> tuple[list[int], list[int], list[int]]:
    """Select evenly-spaced layer indices from a deeper pretrained Whisper stack."""
    total_needed = n_prelude + n_loop + n_coda
    if n_src < total_needed:
        raise ValueError(f"Source model has {n_src} layers, fewer than required {total_needed}.")
    prelude_idx = list(range(n_prelude))
    coda_idx = list(range(n_src - n_coda, n_src)) if n_coda > 0 else []
    mid_start = n_prelude
    mid_end = n_src - n_coda  # exclusive
    mid_len = mid_end - mid_start
    if n_loop <= 0:
        loop_idx = []
    elif n_loop == 1:
        loop_idx = [mid_start + mid_len // 2]
    else:
        loop_idx = [
            mid_start + int(round(i * (mid_len - 1) / float(n_loop - 1)))
            for i in range(n_loop)
        ]
    return prelude_idx, loop_idx, coda_idx


class LoopedWhisperEncoder(WhisperEncoder):
    """WhisperEncoder with optional weight-shared middle LoopCore, DampGates, and per-pass adapters."""

    def __init__(self, config: WhisperConfig, topology: LoopedWhisperTopology) -> None:
        enc_cfg = copy.deepcopy(config)
        enc_cfg.encoder_layers = topology.physical_encoder_layers
        super().__init__(enc_cfg)
        self.topology = topology

        if topology.enc_num_loops > 0 and topology.enc_loop_layers > 0:
            self.step_embed: nn.Parameter | None = nn.Parameter(
                torch.zeros(topology.enc_num_loops, 1, 1, config.d_model)
            )
            nn.init.normal_(self.step_embed, std=0.02)
            self.damp_gates = nn.ModuleList(
                [WhisperDampGate(config.d_model, init_bias=b) for b in _gate_init_biases(topology.enc_num_loops)]
            )
            self.pass_adapters = nn.ModuleList(
                [PassLoRAAdapter(config.d_model, rank=topology.adapter_rank) for _ in range(topology.enc_num_loops)]
            )
        else:
            self.register_parameter("step_embed", None)
            self.damp_gates = nn.ModuleList()
            self.pass_adapters = nn.ModuleList()
        self.last_gate_means: list[float] = []

    @property
    def prelude_layers(self) -> nn.ModuleList:
        return self.layers[: self.topology.enc_prelude]

    @property
    def loop_layers(self) -> nn.ModuleList:
        p = self.topology.enc_prelude
        return self.layers[p : p + self.topology.enc_loop_layers]

    @property
    def coda_layers(self) -> nn.ModuleList:
        p = self.topology.enc_prelude + self.topology.enc_loop_layers
        return self.layers[p:]

    def forward(
        self,
        input_features: torch.Tensor,
        attention_mask=None,
        **kwargs,
    ) -> BaseModelOutput:
        expected_seq_length = self.config.max_source_positions * self.conv1.stride[0] * self.conv2.stride[0]
        if input_features.shape[-1] != expected_seq_length:
            raise ValueError(
                f"Whisper expects mel input length {expected_seq_length}, got {input_features.shape[-1]}."
            )

        inputs_embeds = F.gelu(self.conv1(input_features))
        inputs_embeds = F.gelu(self.conv2(inputs_embeds))
        inputs_embeds = inputs_embeds.permute(0, 2, 1)

        all_positions = torch.arange(self.embed_positions.num_embeddings, device=inputs_embeds.device)
        hidden_states = inputs_embeds + self.embed_positions(all_positions)
        hidden_states = F.dropout(hidden_states, p=self.dropout, training=self.training)

        for layer in self.prelude_layers:
            hidden_states = layer(hidden_states, None, **kwargs)

        gate_means: list[float] = []
        if self.topology.enc_num_loops > 0 and self.topology.enc_loop_layers > 0 and self.step_embed is not None:
            for k in range(self.topology.enc_num_loops):
                x_prev = hidden_states
                h = x_prev + self.step_embed[k].to(dtype=x_prev.dtype)
                for layer in self.loop_layers:
                    h = layer(h, None, **kwargs)
                x_next, beta = self.damp_gates[k](x_prev, h)
                hidden_states = self.pass_adapters[k](x_next)
                gate_means.append(float(beta.detach().mean().item()))

        self.last_gate_means = gate_means

        for layer in self.coda_layers:
            hidden_states = layer(hidden_states, None, **kwargs)

        hidden_states = self.layer_norm(hidden_states)
        return BaseModelOutput(last_hidden_state=hidden_states)


class LoopedWhisperDecoder(WhisperDecoder):
    """WhisperDecoder with weight-shared middle LoopCore and KV-cache virtualization."""

    def __init__(self, config: WhisperConfig, topology: LoopedWhisperTopology) -> None:
        dec_cfg = copy.deepcopy(config)
        dec_cfg.decoder_layers = topology.physical_decoder_layers
        super().__init__(dec_cfg)
        self.topology = topology

        self.step_embed = nn.Parameter(torch.zeros(topology.dec_num_loops, 1, 1, config.d_model))
        nn.init.normal_(self.step_embed, std=0.02)

        self.damp_gates = nn.ModuleList(
            [WhisperDampGate(config.d_model, init_bias=b) for b in _gate_init_biases(topology.dec_num_loops)]
        )
        self.pass_adapters = nn.ModuleList(
            [PassLoRAAdapter(config.d_model, rank=topology.adapter_rank) for _ in range(topology.dec_num_loops)]
        )
        self.last_gate_means: list[float] = []

    @property
    def prelude_layers(self) -> nn.ModuleList:
        return self.layers[: self.topology.dec_prelude]

    @property
    def loop_layers(self) -> nn.ModuleList:
        p = self.topology.dec_prelude
        return self.layers[p : p + self.topology.dec_loop_layers]

    @property
    def coda_layers(self) -> nn.ModuleList:
        p = self.topology.dec_prelude + self.topology.dec_loop_layers
        return self.layers[p:]

    def _run_layer_at_virtual_idx(
        self,
        layer: WhisperDecoderLayer,
        eff_idx: int,
        hidden_states: torch.Tensor,
        causal_mask: torch.Tensor | None,
        encoder_hidden_states: torch.Tensor | None,
        past_key_values: Cache | None,
        use_cache: bool | None,
        **kwargs,
    ) -> torch.Tensor:
        orig_self_idx = layer.self_attn.layer_idx
        orig_cross_idx = layer.encoder_attn.layer_idx
        layer.self_attn.layer_idx = eff_idx
        layer.encoder_attn.layer_idx = eff_idx
        call_kw = dict(kwargs)
        call_kw.pop("cache", None)
        call_kw.pop("past_key_values", None)
        call_kw[_CACHE_KWARG] = past_key_values if use_cache else None
        try:
            return layer(
                hidden_states,
                causal_mask,
                encoder_hidden_states,
                encoder_attention_mask=None,
                use_cache=use_cache,
                **call_kw,
            )
        finally:
            layer.self_attn.layer_idx = orig_self_idx
            layer.encoder_attn.layer_idx = orig_cross_idx

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        encoder_hidden_states=None,
        past_key_values=None,
        inputs_embeds=None,
        position_ids=None,
        use_cache=None,
        **kwargs,
    ) -> BaseModelOutputWithPastAndCrossAttentions:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("Cannot specify both input_ids and inputs_embeds.")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache is None:
            use_cache = self.config.use_cache

        cache_arg = kwargs.pop("cache", None)
        if cache_arg is not None:
            past_key_values = cache_arg

        eff_layers = self.topology.effective_decoder_layers
        if use_cache and past_key_values is None:
            cache_cfg = copy.deepcopy(self.config)
            cache_cfg.num_hidden_layers = eff_layers
            cache_cfg.decoder_layers = eff_layers
            past_key_values = (
                EncoderDecoderCache(DynamicCache(config=cache_cfg), DynamicCache(config=cache_cfg))
                if encoder_hidden_states is not None or self.config.is_encoder_decoder
                else DynamicCache(config=cache_cfg)
            )
        elif (
            use_cache
            and encoder_hidden_states is not None
            and isinstance(past_key_values, DynamicCache)
            and not isinstance(past_key_values, EncoderDecoderCache)
            and past_key_values.get_seq_length() == 0
        ):
            cache_cfg = copy.deepcopy(self.config)
            cache_cfg.num_hidden_layers = eff_layers
            cache_cfg.decoder_layers = eff_layers
            past_key_values = EncoderDecoderCache(
                DynamicCache(config=cache_cfg), DynamicCache(config=cache_cfg)
            )

        if use_cache and past_key_values is not None:
            if isinstance(past_key_values, EncoderDecoderCache):
                for sub_cache in (past_key_values.self_attention_cache, past_key_values.cross_attention_cache):
                    while len(sub_cache.layers) < eff_layers:
                        sub_cache.layers.append(DynamicLayer())
            elif hasattr(past_key_values, "layers"):
                while len(past_key_values.layers) < eff_layers:
                    past_key_values.layers.append(DynamicLayer())

        past_len = past_key_values.get_seq_length() if past_key_values is not None else 0
        if position_ids is None:
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_len
            position_ids = position_ids.unsqueeze(0).repeat(inputs_embeds.shape[0], 1)

        positions = F.embedding(position_ids, self.embed_positions.weight)

        hidden_states = inputs_embeds + positions.to(inputs_embeds.device)
        hidden_states = F.dropout(hidden_states, p=self.dropout, training=self.training)

        mask_kw: dict[str, Any] = {
            "config": self.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            _CACHE_KWARG: past_key_values,
        }
        causal_mask = create_causal_mask(**mask_kw)

        eff_idx = 0
        for layer in self.prelude_layers:
            hidden_states = self._run_layer_at_virtual_idx(
                layer, eff_idx, hidden_states, causal_mask, encoder_hidden_states, past_key_values, use_cache, **kwargs
            )
            eff_idx += 1

        gate_means: list[float] = []
        for k in range(self.topology.dec_num_loops):
            x_prev = hidden_states
            h = x_prev + self.step_embed[k].to(dtype=x_prev.dtype)
            for layer in self.loop_layers:
                h = self._run_layer_at_virtual_idx(
                    layer, eff_idx, h, causal_mask, encoder_hidden_states, past_key_values, use_cache, **kwargs
                )
                eff_idx += 1
            x_next, beta = self.damp_gates[k](x_prev, h)
            hidden_states = self.pass_adapters[k](x_next)
            gate_means.append(float(beta.detach().mean().item()))

        self.last_gate_means = gate_means

        for layer in self.coda_layers:
            hidden_states = self._run_layer_at_virtual_idx(
                layer, eff_idx, hidden_states, causal_mask, encoder_hidden_states, past_key_values, use_cache, **kwargs
            )
            eff_idx += 1

        hidden_states = self.layer_norm(hidden_states)
        return BaseModelOutputWithPastAndCrossAttentions(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )


class LoopedWhisperModel(WhisperModel):
    """WhisperModel wired with LoopedWhisperEncoder and LoopedWhisperDecoder."""

    def __init__(self, config: WhisperConfig, topology: LoopedWhisperTopology) -> None:
        super().__init__(config)
        self.topology = topology
        self.encoder = LoopedWhisperEncoder(config, topology)
        self.decoder = LoopedWhisperDecoder(config, topology)
        self.post_init()


class LoopedWhisperForConditionalGeneration(WhisperForConditionalGeneration):
    """Pruned & Damp-Gated Looped Whisper with native ``generate()`` and <100 MB quantization."""

    def __init__(self, config: WhisperConfig, topology: str | LoopedWhisperTopology | None = None) -> None:
        if topology is None and getattr(config, "loop_topology", None) is not None:
            self.topology = LoopedWhisperTopology.from_dict(config.loop_topology)
        else:
            self.topology = get_topology(topology or "small-under100mb")
        cfg = copy.deepcopy(config)
        cfg.encoder_layers = self.topology.physical_encoder_layers
        cfg.decoder_layers = self.topology.physical_decoder_layers
        cfg.loop_topology = self.topology.to_dict()
        super().__init__(cfg)
        self.model = LoopedWhisperModel(cfg, self.topology)
        self.proj_out = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.post_init()
        self.tie_weights()

    @classmethod
    def from_pretrained_whisper(
        cls,
        pretrained_or_id: str | Path | WhisperForConditionalGeneration,
        topology: str | LoopedWhisperTopology = "small-under100mb",
    ) -> "LoopedWhisperForConditionalGeneration":
        """Prune middle layers of a pretrained Whisper model and initialize a LoopedWhisper student."""
        topo = get_topology(topology)
        if isinstance(pretrained_or_id, WhisperForConditionalGeneration):
            src = pretrained_or_id
        else:
            src = WhisperForConditionalGeneration.from_pretrained(str(pretrained_or_id))

        src_cfg = copy.deepcopy(src.config)
        student = cls(src_cfg, topo)
        student._source_parent_params = sum(p.numel() for p in src.parameters())

        with torch.no_grad():
            # Copy encoder stem & final norm
            student.model.encoder.conv1.load_state_dict(src.model.encoder.conv1.state_dict())
            student.model.encoder.conv2.load_state_dict(src.model.encoder.conv2.state_dict())
            student.model.encoder.embed_positions.load_state_dict(src.model.encoder.embed_positions.state_dict())
            student.model.encoder.layer_norm.load_state_dict(src.model.encoder.layer_norm.state_dict())

            # Copy evenly-spaced encoder layers
            ep, el, ec = _select_source_indices(
                len(src.model.encoder.layers), topo.enc_prelude, topo.enc_loop_layers, topo.enc_coda
            )
            for dst_l, s_idx in zip(student.model.encoder.prelude_layers, ep):
                dst_l.load_state_dict(src.model.encoder.layers[s_idx].state_dict())
            for dst_l, s_idx in zip(student.model.encoder.loop_layers, el):
                dst_l.load_state_dict(src.model.encoder.layers[s_idx].state_dict())
            for dst_l, s_idx in zip(student.model.encoder.coda_layers, ec):
                dst_l.load_state_dict(src.model.encoder.layers[s_idx].state_dict())

            # Copy decoder embeddings, positions, final norm, and tied LM head
            student.model.decoder.embed_tokens.load_state_dict(src.model.decoder.embed_tokens.state_dict())
            student.model.decoder.embed_positions.load_state_dict(src.model.decoder.embed_positions.state_dict())
            student.model.decoder.layer_norm.load_state_dict(src.model.decoder.layer_norm.state_dict())
            student.proj_out.load_state_dict(src.proj_out.state_dict())

            # Copy evenly-spaced decoder layers
            dp, dl, dc = _select_source_indices(
                len(src.model.decoder.layers), topo.dec_prelude, topo.dec_loop_layers, topo.dec_coda
            )
            for dst_l, s_idx in zip(student.model.decoder.prelude_layers, dp):
                dst_l.load_state_dict(src.model.decoder.layers[s_idx].state_dict())
            for dst_l, s_idx in zip(student.model.decoder.loop_layers, dl):
                dst_l.load_state_dict(src.model.decoder.layers[s_idx].state_dict())
            for dst_l, s_idx in zip(student.model.decoder.coda_layers, dc):
                dst_l.load_state_dict(src.model.decoder.layers[s_idx].state_dict())

        student.tie_weights()
        return student

    def summary(self) -> dict[str, Any]:
        """Compute unique parameter count, effective depth, and quantized disk footprints."""
        seen: set[int] = set()
        physical_params = 0
        linear_params = 0
        embed_params = 0

        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear):
                w = mod.weight
                if w.data_ptr() not in seen:
                    seen.add(w.data_ptr())
                    n = w.numel()
                    physical_params += n
                    linear_params += n
                if mod.bias is not None and mod.bias.data_ptr() not in seen:
                    seen.add(mod.bias.data_ptr())
                    physical_params += mod.bias.numel()
            elif isinstance(mod, nn.Embedding):
                w = mod.weight
                if w.data_ptr() not in seen:
                    seen.add(w.data_ptr())
                    n = w.numel()
                    physical_params += n
                    if "embed_tokens" in name:
                        embed_params += n

        for p in self.parameters():
            if p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                physical_params += p.numel()

        other_params = physical_params - linear_params - embed_params
        enc_loop_p = sum(p.numel() for p in self.model.encoder.loop_layers.parameters())
        dec_loop_p = sum(p.numel() for p in self.model.decoder.loop_layers.parameters())
        saved_by_loop = enc_loop_p * max(0, self.topology.enc_num_loops - 1) + dec_loop_p * max(
            0, self.topology.dec_num_loops - 1
        )
        equivalent_unshared = physical_params + saved_by_loop

        est_fp16_mb = physical_params * 2 / (1024 * 1024)
        # Q8: linear + embed in 1 byte, rest fp16
        est_int8_mb = ((linear_params + embed_params) * 1 + other_params * 2) / (1024 * 1024)
        # Q4 (embed_bits=8): linear in 0.5 byte, tied embed in 1 byte, rest fp16
        est_int4_mb = (linear_params * 0.5 + embed_params * 1 + other_params * 2) / (1024 * 1024)
        # Q4 (embed_bits=4): linear + tied embed in 0.5 byte, rest fp16
        est_q4_all_mb = ((linear_params + embed_params) * 0.5 + other_params * 2) / (1024 * 1024)

        parent_params = getattr(self, "_source_parent_params", None)
        out: dict[str, Any] = {
            "physical_params": physical_params,
            "equivalent_unshared_params": equivalent_unshared,
            "enc_layers": f"{self.topology.physical_encoder_layers} -> {self.topology.effective_encoder_layers}",
            "dec_layers": f"{self.topology.physical_decoder_layers} -> {self.topology.effective_decoder_layers}",
            "est_fp16_mb": round(est_fp16_mb, 2),
            "est_int8_mb": round(est_int8_mb, 2),
            "est_int4_mb": round(est_int4_mb, 2),
            "est_q4_all_mb": round(est_q4_all_mb, 2),
            "under_100mb_int8": est_int8_mb < 100.0,
            "under_100mb_int4": est_int4_mb < 100.0,
            "under_100mb_q4_all": est_q4_all_mb < 100.0,
        }
        if parent_params is not None:
            out["source_parent_params"] = parent_params
            out["param_reduction_vs_parent_pct"] = round(
                100.0 * (1.0 - physical_params / float(max(1, parent_params))), 2
            )
        return out


# ---------------------------------------------------------------------------
# Built-in < 100 MB INT8 / Packed-INT4 Serialization via Safetensors
# ---------------------------------------------------------------------------


def _quantize_rowwise_int8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w = weight.detach().cpu().float()
    max_abs = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = max_abs / 127.0
    q = torch.clamp(torch.round(w / scale), -127, 127).to(torch.int8)
    return q, scale.squeeze(-1).to(torch.float16)


def _dequantize_rowwise_int8(q: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return (q.float() * scale.float().unsqueeze(-1)).to(dtype=dtype)


def _pack_rowwise_int4(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Symmetric [-7, 7] per-row INT4 packed 2 weights per uint8 byte."""
    w = weight.detach().cpu().float()
    rows, cols = w.shape
    max_abs = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = max_abs / 7.0
    q = torch.clamp(torch.round(w / scale), -7, 7).to(torch.int32) + 8  # [1..15] fits in 4 bits
    if cols % 2 != 0:
        q = F.pad(q, (0, 1), value=8)
    hi = q[:, 0::2]
    lo = q[:, 1::2]
    packed = ((hi << 4) | lo).to(torch.uint8)
    return packed, scale.squeeze(-1).to(torch.float16), cols


def _unpack_rowwise_int4(
    packed: torch.Tensor, scale: torch.Tensor, orig_cols: int, dtype: torch.dtype
) -> torch.Tensor:
    hi = ((packed >> 4) & 0x0F).to(torch.int32) - 8
    lo = (packed & 0x0F).to(torch.int32) - 8
    q = torch.stack([hi, lo], dim=-1).reshape(packed.shape[0], -1)[:, :orig_cols]
    return (q.float() * scale.float().unsqueeze(-1)).to(dtype=dtype)


def _pack_groupwise_int4(
    weight: torch.Tensor, group_size: int = 64, asymmetric: bool = True
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int]:
    """Per-group INT4 packed 2 weights per uint8 byte (asymmetric [0, 15] or symmetric [-7, 7])."""
    if group_size <= 0 or group_size % 2 != 0:
        raise ValueError(f"group_size must be a positive even integer, got {group_size}")
    w = weight.detach().cpu().float()
    rows, cols = w.shape
    pad_cols = (group_size - (cols % group_size)) % group_size
    if pad_cols:
        w = F.pad(w, (0, pad_cols), value=0.0)
    n_groups = w.shape[1] // group_size
    g = w.view(rows, n_groups, group_size)

    if asymmetric:
        w_min = g.amin(dim=-1, keepdim=True)
        w_max = g.amax(dim=-1, keepdim=True)
        scale = (w_max - w_min).clamp(min=1e-8) / 15.0
        q = torch.clamp(torch.round((g - w_min) / scale), 0, 15).to(torch.int32)
        zero: torch.Tensor | None = w_min.squeeze(-1).to(torch.float16)
    else:
        max_abs = g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = max_abs / 7.0
        q = torch.clamp(torch.round(g / scale), -7, 7).to(torch.int32) + 8
        zero = None

    hi = q[:, :, 0::2]
    lo = q[:, :, 1::2]
    packed = ((hi << 4) | lo).to(torch.uint8).reshape(rows, -1)
    return packed, scale.squeeze(-1).to(torch.float16), zero, cols


def _unpack_groupwise_int4(
    packed: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor | None,
    orig_cols: int,
    group_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    rows = packed.shape[0]
    n_groups = scale.shape[1]
    hi = ((packed >> 4) & 0x0F).to(torch.float32)
    lo = (packed & 0x0F).to(torch.float32)
    q = torch.stack([hi, lo], dim=-1).reshape(rows, n_groups, group_size)
    if zero is not None:
        w = q * scale.float().unsqueeze(-1) + zero.float().unsqueeze(-1)
    else:
        w = (q - 8.0) * scale.float().unsqueeze(-1)
    return w.reshape(rows, -1)[:, :orig_cols].to(dtype=dtype)


def fake_quantize_rowwise_int8(weight: torch.Tensor) -> torch.Tensor:
    """Straight-through estimator (STE) row-wise INT8 fake-quantization for QAT."""
    w_f = weight.float()
    max_abs = w_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = max_abs / 127.0
    w_q = torch.clamp(torch.round(w_f / scale), -127.0, 127.0) * scale
    w_q = w_q.to(dtype=weight.dtype)
    return weight + (w_q - weight).detach()


def fake_quantize_groupwise_int4(
    weight: torch.Tensor, group_size: int = 64, asymmetric: bool = True
) -> torch.Tensor:
    """Straight-through estimator (STE) group-wise INT4 fake-quantization for QAT."""
    w_f = weight.float()
    rows, cols = w_f.shape
    if group_size <= 0:
        max_abs = w_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = max_abs / 7.0
        w_q = torch.clamp(torch.round(w_f / scale), -7.0, 7.0) * scale
    else:
        pad_cols = (group_size - (cols % group_size)) % group_size
        w_pad = F.pad(w_f, (0, pad_cols), value=0.0) if pad_cols else w_f
        n_groups = w_pad.shape[1] // group_size
        g = w_pad.view(rows, n_groups, group_size)
        if asymmetric:
            w_min = g.amin(dim=-1, keepdim=True)
            w_max = g.amax(dim=-1, keepdim=True)
            scale = (w_max - w_min).clamp(min=1e-8) / 15.0
            q = torch.clamp(torch.round((g - w_min) / scale), 0.0, 15.0)
            g_q = q * scale + w_min
        else:
            max_abs = g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            scale = max_abs / 7.0
            g_q = torch.clamp(torch.round(g / scale), -7.0, 7.0) * scale
        w_q = g_q.reshape(rows, -1)[:, :cols]

    w_q = w_q.to(dtype=weight.dtype)
    return weight + (w_q - weight).detach()


def qat_functional_forward(
    model: LoopedWhisperForConditionalGeneration,
    *,
    input_features: torch.Tensor,
    decoder_input_ids: torch.Tensor,
    use_cache: bool = False,
    linear_group_size: int = 64,
    embed_group_size: int = 32,
    embed_bits: int = 4,
    asymmetric: bool = True,
) -> Any:
    """Run QAT forward pass using STE fake-quantized weights without mutating state_dict."""
    ptr_to_fq: dict[int, torch.Tensor] = {}

    emb_w = model.model.decoder.embed_tokens.weight
    if embed_bits == 4:
        ptr_to_fq[emb_w.data_ptr()] = fake_quantize_groupwise_int4(
            emb_w, group_size=embed_group_size, asymmetric=asymmetric
        )
    else:
        ptr_to_fq[emb_w.data_ptr()] = fake_quantize_rowwise_int8(emb_w)

    for _, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            w = mod.weight
            ptr = w.data_ptr()
            if ptr not in ptr_to_fq:
                ptr_to_fq[ptr] = fake_quantize_groupwise_int4(
                    w, group_size=linear_group_size, asymmetric=asymmetric
                )

    params = {
        name: ptr_to_fq.get(p.data_ptr(), p)
        for name, p in model.named_parameters(remove_duplicate=False)
    }
    buffers = dict(model.named_buffers())
    return torch.func.functional_call(
        model,
        (params, buffers),
        kwargs={
            "input_features": input_features,
            "decoder_input_ids": decoder_input_ids,
            "use_cache": use_cache,
        },
    )


def save_quantized_checkpoint(
    model: LoopedWhisperForConditionalGeneration,
    out_dir: str | Path,
    bits: int = 4,
    embed_bits: int = 8,
    group_size: int = 0,
    embed_group_size: int = 0,
    asymmetric: bool = True,
) -> Path:
    """Save LoopedWhisper with INT8 or packed-INT4 (rowwise or groupwise) weights."""
    if bits not in (4, 8):
        raise ValueError(f"bits must be 4 or 8, got {bits}")
    if embed_bits not in (4, 8):
        raise ValueError(f"embed_bits must be 4 or 8, got {embed_bits}")

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    model.config.save_pretrained(out_root)

    tensors: dict[str, torch.Tensor] = {}
    quant_meta: dict[str, Any] = {}
    tied_ptr = model.model.decoder.embed_tokens.weight.data_ptr()

    # Track quantized linear layers & tied embed_tokens
    handled_param_names: set[str] = set()
    for mod_name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            w_name = f"{mod_name}.weight"
            handled_param_names.add(w_name)
            # Skip duplicate storage if proj_out shares storage with embed_tokens
            if mod_name == "proj_out" and mod.weight.data_ptr() == tied_ptr:
                quant_meta["proj_out_tied"] = True
                continue
            if bits == 8:
                q, s = _quantize_rowwise_int8(mod.weight)
                tensors[f"{w_name}__q8"] = q
                tensors[f"{w_name}__s"] = s
                quant_meta[w_name] = {"mode": "q8"}
            elif group_size > 0:
                packed, s, z, cols = _pack_groupwise_int4(
                    mod.weight, group_size=group_size, asymmetric=asymmetric
                )
                tensors[f"{w_name}__q4"] = packed
                tensors[f"{w_name}__s"] = s
                if z is not None:
                    tensors[f"{w_name}__z"] = z
                    quant_meta[w_name] = {"mode": "q4_ga", "cols": cols, "group_size": group_size}
                else:
                    quant_meta[w_name] = {"mode": "q4_gs", "cols": cols, "group_size": group_size}
            else:
                packed, s, cols = _pack_rowwise_int4(mod.weight)
                tensors[f"{w_name}__q4"] = packed
                tensors[f"{w_name}__s"] = s
                quant_meta[w_name] = {"mode": "q4", "cols": cols}

    # Quantize tied embed_tokens in INT8, group-wise INT4, or row-wise INT4
    emb_name = "model.decoder.embed_tokens.weight"
    handled_param_names.add(emb_name)
    if embed_bits == 4 and embed_group_size > 0:
        emb_p, emb_s, emb_z, emb_cols = _pack_groupwise_int4(
            model.model.decoder.embed_tokens.weight, group_size=embed_group_size, asymmetric=asymmetric
        )
        tensors[f"{emb_name}__q4"] = emb_p
        tensors[f"{emb_name}__s"] = emb_s
        if emb_z is not None:
            tensors[f"{emb_name}__z"] = emb_z
            quant_meta[emb_name] = {"mode": "q4_ga", "cols": emb_cols, "group_size": embed_group_size}
        else:
            quant_meta[emb_name] = {"mode": "q4_gs", "cols": emb_cols, "group_size": embed_group_size}
    elif embed_bits == 4:
        emb_p, emb_s, emb_cols = _pack_rowwise_int4(model.model.decoder.embed_tokens.weight)
        tensors[f"{emb_name}__q4"] = emb_p
        tensors[f"{emb_name}__s"] = emb_s
        quant_meta[emb_name] = {"mode": "q4", "cols": emb_cols}
    else:
        emb_q, emb_s = _quantize_rowwise_int8(model.model.decoder.embed_tokens.weight)
        tensors[f"{emb_name}__q8"] = emb_q
        tensors[f"{emb_name}__s"] = emb_s
        quant_meta[emb_name] = {"mode": "q8"}

    for p_name, p in model.state_dict().items():
        if p_name in handled_param_names:
            continue
        tensors[p_name] = p.detach().cpu().to(torch.float16) if p.is_floating_point() else p.detach().cpu()

    weights_filename = f"model_q{bits}.safetensors"
    weights_path = out_root / weights_filename
    save_safetensors(tensors, str(weights_path))

    meta_payload = {
        "bits": bits,
        "weights_file": weights_filename,
        "topology": model.topology.to_dict(),
        "quant_meta": quant_meta,
    }
    (out_root / f"quant_q{bits}.json").write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    return weights_path


def load_quantized_checkpoint(
    ckpt_dir: str | Path,
    bits: int = 4,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
) -> LoopedWhisperForConditionalGeneration:
    """Load an INT8 or packed-INT4 LoopedWhisper checkpoint back into a runnable model."""
    root = Path(ckpt_dir)
    meta = json.loads((root / f"quant_q{bits}.json").read_text(encoding="utf-8"))
    cfg = WhisperConfig.from_pretrained(root)
    topo = LoopedWhisperTopology.from_dict(meta["topology"])
    model = LoopedWhisperForConditionalGeneration(cfg, topo)

    raw = load_safetensors(str(root / meta["weights_file"]))
    qmeta: dict[str, Any] = meta["quant_meta"]
    state: dict[str, torch.Tensor] = {}

    for key, info in qmeta.items():
        if key == "proj_out_tied":
            continue
        mode = info["mode"]
        if mode == "q8":
            state[key] = _dequantize_rowwise_int8(raw[f"{key}__q8"], raw[f"{key}__s"], dtype=dtype)
        elif mode == "q4":
            state[key] = _unpack_rowwise_int4(
                raw[f"{key}__q4"], raw[f"{key}__s"], orig_cols=info["cols"], dtype=dtype
            )
        elif mode in ("q4_ga", "q4_gs"):
            state[key] = _unpack_groupwise_int4(
                raw[f"{key}__q4"],
                raw[f"{key}__s"],
                raw.get(f"{key}__z") if mode == "q4_ga" else None,
                orig_cols=info["cols"],
                group_size=int(info["group_size"]),
                dtype=dtype,
            )

    if qmeta.get("proj_out_tied"):
        state["proj_out.weight"] = state["model.decoder.embed_tokens.weight"]

    for p_name in model.state_dict().keys():
        if p_name not in state and p_name in raw:
            t = raw[p_name]
            state[p_name] = t.to(dtype=dtype) if t.is_floating_point() else t

    model.load_state_dict(state, strict=True)
    model.tie_weights()
    return model.to(device=device, dtype=dtype)
