"""Qwen2 implementation of the MHA2MLA conversion described by Ji et al.

The released MHA2MLA code rewrites a Qwen attention block in place.  This module
keeps the same construction, but packages it as an explicit module so converted
checkpoints can be saved and reloaded without monkey-patching ``transformers``.

The reference inference path materializes reconstructed keys and values before
using regular attention.  It is therefore intentionally a Hugging Face/PyTorch
implementation, rather than an adapter for vLLM's DeepSeek MLA backend.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2Attention,
    Qwen2ForCausalLM,
    eager_attention_forward,
    rotate_half,
)


MHA2MLA_FORMAT = "qwen2-mha2mla-v1"


@dataclass(frozen=True)
class MHA2MLAConfig:
    """Configuration for the released MHA2MLA Qwen construction."""

    rope_dim: int = 8
    low_rank_per_kv_head: int = 16
    partial_rope_strategy: str = "2-norm"
    svd_init_method: str = "joint"

    def to_dict(self) -> dict:
        return {"format": MHA2MLA_FORMAT, **asdict(self)}

    @classmethod
    def from_dict(cls, value: dict) -> "MHA2MLAConfig":
        return cls(
            rope_dim=int(value["rope_dim"]),
            low_rank_per_kv_head=int(value["low_rank_per_kv_head"]),
            partial_rope_strategy=str(value["partial_rope_strategy"]),
            svd_init_method=str(value.get("svd_init_method", "joint")),
        )


class JointLowRankKVProjection(nn.Module):
    """Joint SVD factorization of MHA2MLA's content-key and value projections."""

    def __init__(
        self,
        hidden_size: int,
        key_content_size: int,
        value_size: int,
        rank: int,
        has_bias: bool,
    ) -> None:
        super().__init__()
        self.down_kv = nn.Linear(hidden_size, rank, bias=False)
        self.up_k = nn.Linear(rank, key_content_size, bias=has_bias)
        self.up_v = nn.Linear(rank, value_size, bias=has_bias)

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latent = self.down_kv(hidden_states)
        return self.up_k(latent), self.up_v(latent)


def _head_dim(config) -> int:
    return int(getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads)


def _validate_conversion_config(config, conversion: MHA2MLAConfig) -> None:
    head_dim = _head_dim(config)
    if conversion.rope_dim <= 0 or conversion.rope_dim > head_dim:
        raise ValueError(f"rope_dim must be in [1, {head_dim}], got {conversion.rope_dim}")
    if conversion.rope_dim % 2:
        raise ValueError("MHA2MLA partial RoPE dimension must be even")
    if conversion.low_rank_per_kv_head <= 0:
        raise ValueError("low_rank_per_kv_head must be positive")
    if conversion.svd_init_method != "joint":
        raise ValueError("This reproducible MHA2MLA port supports the paper's joint SVD initialization only")


def _fixed_masks(config, conversion: MHA2MLAConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Build per-layer Q/K RoPE masks for high, low, or uniform selection."""

    head_dim = _head_dim(config)
    half = head_dim // 2
    selected = conversion.rope_dim // 2
    num_layers = config.num_hidden_layers
    q_heads = config.num_attention_heads
    kv_heads = config.num_key_value_heads

    base = torch.zeros(head_dim, dtype=torch.bool)
    if conversion.partial_rope_strategy == "high":
        indices = torch.arange(selected)
    elif conversion.partial_rope_strategy == "low":
        indices = torch.arange(half - selected, half)
    elif conversion.partial_rope_strategy == "uniform":
        indices = torch.linspace(0, half - 1, selected).round().long().unique()
        if len(indices) != selected:
            candidates = [i for i in range(half) if i not in set(indices.tolist())]
            indices = torch.cat([indices, torch.tensor(candidates[: selected - len(indices)])]).sort().values
    else:
        raise ValueError(f"No fixed mask for strategy={conversion.partial_rope_strategy!r}")
    base[indices] = True
    base[indices + half] = True
    q_mask = base.repeat(q_heads)
    k_mask = base.repeat(kv_heads)
    return q_mask.unsqueeze(0).repeat(num_layers, 1), k_mask.unsqueeze(0).repeat(num_layers, 1)


def masks_from_qk_ranks(config, conversion: MHA2MLAConfig, qk_ranks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert the 2-norm ranks used by MHA2MLA into flattened Q/K masks."""

    _validate_conversion_config(config, conversion)
    if conversion.partial_rope_strategy != "2-norm":
        return _fixed_masks(config, conversion)

    head_dim = _head_dim(config)
    expected = (config.num_hidden_layers, config.num_key_value_heads, head_dim // 2)
    if tuple(qk_ranks.shape) != expected:
        raise ValueError(f"Expected qk ranks with shape {expected}, got {tuple(qk_ranks.shape)}")
    selected = conversion.rope_dim // 2
    k_half = qk_ranks.to(torch.long) < selected
    k_head = torch.cat([k_half, k_half], dim=-1)
    group_size = config.num_attention_heads // config.num_key_value_heads
    q_head = k_head.repeat_interleave(group_size, dim=1)
    return q_head.reshape(config.num_hidden_layers, -1), k_head.reshape(config.num_hidden_layers, -1)


def default_masks(config, conversion: MHA2MLAConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Return shape-correct masks for checkpoint construction before buffer load."""

    if conversion.partial_rope_strategy == "2-norm":
        fallback = MHA2MLAConfig(
            rope_dim=conversion.rope_dim,
            low_rank_per_kv_head=conversion.low_rank_per_kv_head,
            partial_rope_strategy="high",
            svd_init_method=conversion.svd_init_method,
        )
        return _fixed_masks(config, fallback)
    return _fixed_masks(config, conversion)


class MHA2MLAQwen2Attention(Qwen2Attention):
    """Qwen2 attention with MHA2MLA's partial-RoPE and joint low-rank KV path."""

    def __init__(
        self,
        config,
        layer_idx: int,
        conversion: MHA2MLAConfig,
        q_rope_indices: torch.Tensor,
        k_rope_indices: torch.Tensor,
    ) -> None:
        super().__init__(config=config, layer_idx=layer_idx)
        _validate_conversion_config(config, conversion)
        self.mha2mla_rope_dim = int(conversion.rope_dim)
        self.mha2mla_low_rank_per_kv_head = int(conversion.low_rank_per_kv_head)
        key_content_dim = self.head_dim - self.mha2mla_rope_dim
        rank = self.mha2mla_low_rank_per_kv_head * config.num_key_value_heads
        has_bias = self.k_proj.bias is not None
        self.k_r_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.mha2mla_rope_dim,
            bias=has_bias,
        )
        self.kv_proj = JointLowRankKVProjection(
            config.hidden_size,
            config.num_key_value_heads * key_content_dim,
            config.num_key_value_heads * self.head_dim,
            rank=rank,
            has_bias=has_bias,
        )
        del self.k_proj
        del self.v_proj
        self.register_buffer("mha2mla_q_rope_indices", q_rope_indices.to(torch.long), persistent=True)
        self.register_buffer("mha2mla_k_rope_indices", k_rope_indices.to(torch.long), persistent=True)

    def _apply_partial_rope(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, _, seq_len, _ = query_states.shape
        q_heads = self.config.num_attention_heads
        kv_heads = self.config.num_key_value_heads
        rope_dim = self.mha2mla_rope_dim
        q_indices = self.mha2mla_q_rope_indices.to(device=cos.device)
        k_indices = self.mha2mla_k_rope_indices.to(device=cos.device)

        cos_q = cos.repeat(1, 1, q_heads).index_select(-1, q_indices)
        sin_q = sin.repeat(1, 1, q_heads).index_select(-1, q_indices)
        cos_q = cos_q.reshape(batch_size, seq_len, q_heads, rope_dim).transpose(1, 2)
        sin_q = sin_q.reshape(batch_size, seq_len, q_heads, rope_dim).transpose(1, 2)

        cos_k = cos.repeat(1, 1, kv_heads).index_select(-1, k_indices)
        sin_k = sin.repeat(1, 1, kv_heads).index_select(-1, k_indices)
        cos_k = cos_k.reshape(batch_size, seq_len, kv_heads, rope_dim).transpose(1, 2)
        sin_k = sin_k.reshape(batch_size, seq_len, kv_heads, rope_dim).transpose(1, 2)

        query_states = (query_states * cos_q) + (rotate_half(query_states) * sin_q)
        key_states = (key_states * cos_k) + (rotate_half(key_states) * sin_k)
        return query_states, key_states

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values=None,
        cache_position: torch.LongTensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        batch_size, seq_len = input_shape
        q_heads = self.config.num_attention_heads
        kv_heads = self.config.num_key_value_heads
        rope_dim = self.mha2mla_rope_dim
        key_content_dim = self.head_dim - rope_dim

        key_content_states, value_states = self.kv_proj(hidden_states)
        query_flat = self.q_proj(hidden_states)
        key_rope_states = self.k_r_proj(hidden_states)

        query_rope_states = query_flat[..., : q_heads * rope_dim]
        query_content_states = query_flat[..., q_heads * rope_dim :]
        query_rope_states = query_rope_states.view(batch_size, seq_len, q_heads, rope_dim).transpose(1, 2)
        query_content_states = query_content_states.view(
            batch_size, seq_len, q_heads, key_content_dim
        ).transpose(1, 2)
        key_rope_states = key_rope_states.view(batch_size, seq_len, kv_heads, rope_dim).transpose(1, 2)
        key_content_states = key_content_states.view(
            batch_size, seq_len, kv_heads, key_content_dim
        ).transpose(1, 2)
        value_states = value_states.view(batch_size, seq_len, kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = position_embeddings
        query_rope_states, key_rope_states = self._apply_partial_rope(
            query_rope_states, key_rope_states, cos, sin
        )
        query_states = torch.cat([query_rope_states, query_content_states], dim=-1)
        key_states = torch.cat([key_rope_states, key_content_states], dim=-1)

        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(
                key_states, value_states, self.layer_idx, cache_kwargs
            )

        sliding_window = None
        if (
            getattr(self.config, "use_sliding_window", False)
            and getattr(self.config, "sliding_window", None) is not None
            and self.layer_idx >= getattr(self.config, "max_window_layers", 0)
        ):
            sliding_window = self.config.sliding_window

        # This is the released PyTorch MHA2MLA inference path: reconstructed KV
        # tensors are passed through regular eager attention rather than a latent-cache kernel.
        attn_output, attn_weights = eager_attention_forward(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=sliding_window,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        return self.o_proj(attn_output), attn_weights


def _joint_svd(matrix: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    u, singular_values, vh = torch.linalg.svd(matrix.to(torch.float32), full_matrices=False)
    rank = min(int(rank), int(singular_values.numel()))
    down = vh[:rank]
    up = u[:, :rank] * singular_values[:rank].unsqueeze(0)
    return down, up


def _copy_linear(target: nn.Linear, source_weight: torch.Tensor, source_bias: torch.Tensor | None) -> None:
    target.weight.data.copy_(source_weight.to(dtype=target.weight.dtype, device=target.weight.device))
    if target.bias is not None and source_bias is not None:
        target.bias.data.copy_(source_bias.to(dtype=target.bias.dtype, device=target.bias.device))


def _replace_attention(
    attention: Qwen2Attention,
    config,
    layer_idx: int,
    conversion: MHA2MLAConfig,
    q_mask: torch.Tensor,
    k_mask: torch.Tensor,
    initialize_from_source: bool,
) -> MHA2MLAQwen2Attention:
    q_indices = torch.where(q_mask)[0]
    k_indices = torch.where(k_mask)[0]
    replacement = MHA2MLAQwen2Attention(config, layer_idx, conversion, q_indices, k_indices)
    if not initialize_from_source:
        return replacement

    device = attention.q_proj.weight.device
    dtype = attention.q_proj.weight.dtype
    replacement.to(device=device, dtype=dtype)
    q_weight = attention.q_proj.weight.detach()
    q_bias = attention.q_proj.bias.detach() if attention.q_proj.bias is not None else None
    k_weight = attention.k_proj.weight.detach()
    k_bias = attention.k_proj.bias.detach() if attention.k_proj.bias is not None else None
    v_weight = attention.v_proj.weight.detach()
    v_bias = attention.v_proj.bias.detach() if attention.v_proj.bias is not None else None

    # MHA2MLA keeps the Q projection width unchanged.  The selected RoPE
    # coordinates must be placed before all remaining content coordinates so
    # the attention forward can split the projected tensor contiguously.
    q_content_indices = torch.where(~q_mask)[0]
    q_reordered_indices = torch.cat([q_indices, q_content_indices])
    _copy_linear(
        replacement.q_proj,
        q_weight[q_reordered_indices],
        q_bias[q_reordered_indices] if q_bias is not None else None,
    )
    _copy_linear(replacement.o_proj, attention.o_proj.weight.detach(), None)
    _copy_linear(replacement.k_r_proj, k_weight[k_indices], k_bias[k_indices] if k_bias is not None else None)

    k_content_indices = torch.where(~k_mask)[0]
    joint = torch.cat([k_weight[k_content_indices], v_weight], dim=0)
    rank = conversion.low_rank_per_kv_head * config.num_key_value_heads
    down, up = _joint_svd(joint, rank)
    key_content_size = k_content_indices.numel()
    _copy_linear(replacement.kv_proj.down_kv, down, None)
    _copy_linear(
        replacement.kv_proj.up_k,
        up[:key_content_size],
        k_bias[k_content_indices] if k_bias is not None else None,
    )
    _copy_linear(replacement.kv_proj.up_v, up[key_content_size:], v_bias)
    return replacement


def convert_qwen2_to_mha2mla(
    model: Qwen2ForCausalLM,
    conversion: MHA2MLAConfig,
    q_masks: torch.Tensor,
    k_masks: torch.Tensor,
    initialize_from_source: bool = True,
) -> Qwen2ForCausalLM:
    """Replace Qwen2 attention blocks with the original MHA2MLA construction."""

    if not isinstance(model, Qwen2ForCausalLM):
        raise TypeError(f"MHA2MLA Qwen port expects Qwen2ForCausalLM, got {type(model).__name__}")
    _validate_conversion_config(model.config, conversion)
    expected_q = (model.config.num_hidden_layers, model.config.num_attention_heads * _head_dim(model.config))
    expected_k = (model.config.num_hidden_layers, model.config.num_key_value_heads * _head_dim(model.config))
    if tuple(q_masks.shape) != expected_q or tuple(k_masks.shape) != expected_k:
        raise ValueError(f"Unexpected mask shapes: q={tuple(q_masks.shape)} k={tuple(k_masks.shape)}")

    for layer_idx, layer in enumerate(model.model.layers):
        layer.self_attn = _replace_attention(
            layer.self_attn,
            model.config,
            layer_idx,
            conversion,
            q_masks[layer_idx],
            k_masks[layer_idx],
            initialize_from_source=initialize_from_source,
        )
    model.config.mha2mla = conversion.to_dict()
    model.config._attn_implementation = "eager"
    return model


@torch.no_grad()
def estimate_qk_2norm_ranks(
    model: Qwen2ForCausalLM,
    calibration_batches: Iterable[torch.Tensor],
    max_batches: int | None = None,
) -> torch.Tensor:
    """Estimate the paper's per-layer 2-norm RoPE importance ranking."""

    if not isinstance(model, Qwen2ForCausalLM):
        raise TypeError("2-norm estimation currently supports Qwen2ForCausalLM only")
    config = model.config
    head_dim = _head_dim(config)
    layer_inputs: dict[int, torch.Tensor] = {}
    hooks = []

    def _capture(layer_idx: int):
        def _hook(_module, _args, kwargs):
            hidden = kwargs.get("hidden_states")
            if hidden is None and _args:
                hidden = _args[0]
            layer_inputs[layer_idx] = hidden.detach()

        return _hook

    for layer_idx, layer in enumerate(model.model.layers):
        hooks.append(layer.self_attn.register_forward_pre_hook(_capture(layer_idx), with_kwargs=True))

    q_total = torch.zeros(config.num_hidden_layers, config.num_attention_heads, head_dim // 2, dtype=torch.float64)
    k_total = torch.zeros(config.num_hidden_layers, config.num_key_value_heads, head_dim // 2, dtype=torch.float64)
    seen = 0
    was_training = model.training
    model.eval()
    try:
        for batch_idx, input_ids in enumerate(calibration_batches):
            if max_batches is not None and batch_idx >= max_batches:
                break
            layer_inputs.clear()
            model(input_ids=input_ids, use_cache=False)
            for layer_idx, layer in enumerate(model.model.layers):
                hidden = layer_inputs[layer_idx]
                q = layer.self_attn.q_proj(hidden).view(
                    hidden.shape[0], hidden.shape[1], config.num_attention_heads, head_dim
                )
                k = layer.self_attn.k_proj(hidden).view(
                    hidden.shape[0], hidden.shape[1], config.num_key_value_heads, head_dim
                )
                q_norm = torch.linalg.vector_norm(q.view(*q.shape[:-1], 2, head_dim // 2).transpose(-1, -2), dim=-1)
                k_norm = torch.linalg.vector_norm(k.view(*k.shape[:-1], 2, head_dim // 2).transpose(-1, -2), dim=-1)
                q_total[layer_idx] += q_norm.mean(dim=(0, 1)).double().cpu()
                k_total[layer_idx] += k_norm.mean(dim=(0, 1)).double().cpu()
            seen += 1
    finally:
        for hook in hooks:
            hook.remove()
        model.train(was_training)
    if seen == 0:
        raise ValueError("No calibration batches were provided")

    q_mean = q_total / seen
    k_mean = k_total / seen
    group_size = config.num_attention_heads // config.num_key_value_heads
    q_grouped = q_mean.view(config.num_hidden_layers, config.num_key_value_heads, group_size, head_dim // 2).sum(dim=2)
    importance = q_grouped * k_mean
    sorted_indices = torch.argsort(importance, dim=-1, descending=True)
    ranks = torch.empty_like(sorted_indices, dtype=torch.long)
    rank_values = torch.arange(head_dim // 2, dtype=torch.long).expand_as(sorted_indices)
    ranks.scatter_(-1, sorted_indices, rank_values)
    return ranks


def is_mha2mla_checkpoint(model_path: str | os.PathLike[str]) -> bool:
    try:
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    except Exception:
        return False
    value = getattr(config, "mha2mla", None)
    return isinstance(value, dict) and value.get("format") == MHA2MLA_FORMAT


def _checkpoint_files(model_path: Path) -> list[Path]:
    index_path = model_path / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        return [model_path / name for name in sorted(set(weight_map.values()))]
    single = model_path / "model.safetensors"
    if single.is_file():
        return [single]
    raise FileNotFoundError(f"No safetensors checkpoint found in {model_path}")


def load_mha2mla_qwen2(
    model_path: str | os.PathLike[str],
    torch_dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str | None = None,
) -> Qwen2ForCausalLM:
    """Load a saved MHA2MLA Qwen checkpoint into its explicit custom modules."""

    model_path = Path(model_path)
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    spec = getattr(config, "mha2mla", None)
    if not isinstance(spec, dict) or spec.get("format") != MHA2MLA_FORMAT:
        raise ValueError(f"{model_path} is not an {MHA2MLA_FORMAT} checkpoint")
    conversion = MHA2MLAConfig.from_dict(spec)
    config._attn_implementation = "eager"
    model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
    if not isinstance(model, Qwen2ForCausalLM):
        raise TypeError(f"Expected Qwen2 checkpoint, got {type(model).__name__}")
    q_masks, k_masks = default_masks(config, conversion)
    convert_qwen2_to_mha2mla(model, conversion, q_masks, k_masks, initialize_from_source=False)
    model.to(dtype=torch_dtype)

    from safetensors.torch import load_file

    for checkpoint_file in _checkpoint_files(model_path):
        state = load_file(str(checkpoint_file), device="cpu")
        model.load_state_dict(state, strict=False)
        del state
    model.tie_weights()
    if device is not None:
        model.to(device)
    return model
