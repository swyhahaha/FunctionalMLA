"""Explicit MHA2MLA conversion and eager inference modules for Llama."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.models.llama.modeling_llama import (
    LlamaAttention,
    LlamaForCausalLM,
    eager_attention_forward,
    rotate_half,
)

from transmla.mha2mla_qwen import (
    MHA2MLAConfig,
    JointLowRankKVProjection,
    _checkpoint_files,
    _copy_linear,
    _head_dim,
    _joint_svd,
    _validate_conversion_config,
    default_masks,
    masks_from_qk_ranks,
)


MHA2MLA_LLAMA_FORMAT = "llama-mha2mla-v1"


class MHA2MLALlamaAttention(LlamaAttention):
    """Llama attention with partial RoPE and joint low-rank reconstructed KV."""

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
        self.register_buffer(
            "mha2mla_q_rope_indices", q_rope_indices.to(torch.long), persistent=True
        )
        self.register_buffer(
            "mha2mla_k_rope_indices", k_rope_indices.to(torch.long), persistent=True
        )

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
        attn_output, attn_weights = eager_attention_forward(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        return self.o_proj(attn_output), attn_weights


def _replace_llama_attention(
    attention: LlamaAttention,
    config,
    layer_idx: int,
    conversion: MHA2MLAConfig,
    q_mask: torch.Tensor,
    k_mask: torch.Tensor,
    initialize_from_source: bool,
) -> MHA2MLALlamaAttention:
    q_indices = torch.where(q_mask)[0]
    k_indices = torch.where(k_mask)[0]
    replacement = MHA2MLALlamaAttention(
        config, layer_idx, conversion, q_indices, k_indices
    )
    if not initialize_from_source:
        return replacement
    device = attention.q_proj.weight.device
    dtype = attention.q_proj.weight.dtype
    replacement.to(device=device, dtype=dtype)
    q_weight = attention.q_proj.weight.detach()
    k_weight = attention.k_proj.weight.detach()
    v_weight = attention.v_proj.weight.detach()
    q_bias = attention.q_proj.bias.detach() if attention.q_proj.bias is not None else None
    k_bias = attention.k_proj.bias.detach() if attention.k_proj.bias is not None else None
    v_bias = attention.v_proj.bias.detach() if attention.v_proj.bias is not None else None
    q_content_indices = torch.where(~q_mask)[0]
    q_reordered_indices = torch.cat([q_indices, q_content_indices])
    _copy_linear(
        replacement.q_proj,
        q_weight[q_reordered_indices],
        q_bias[q_reordered_indices] if q_bias is not None else None,
    )
    _copy_linear(replacement.o_proj, attention.o_proj.weight.detach(), None)
    _copy_linear(
        replacement.k_r_proj,
        k_weight[k_indices],
        k_bias[k_indices] if k_bias is not None else None,
    )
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


def convert_llama_to_mha2mla(
    model: LlamaForCausalLM,
    conversion: MHA2MLAConfig,
    q_masks: torch.Tensor,
    k_masks: torch.Tensor,
    initialize_from_source: bool = True,
) -> LlamaForCausalLM:
    """Replace Llama attention blocks with MHA2MLA's explicit eager modules."""
    if not isinstance(model, LlamaForCausalLM):
        raise TypeError(f"Expected LlamaForCausalLM, got {type(model).__name__}")
    _validate_conversion_config(model.config, conversion)
    expected_q = (
        model.config.num_hidden_layers,
        model.config.num_attention_heads * _head_dim(model.config),
    )
    expected_k = (
        model.config.num_hidden_layers,
        model.config.num_key_value_heads * _head_dim(model.config),
    )
    if tuple(q_masks.shape) != expected_q or tuple(k_masks.shape) != expected_k:
        raise ValueError(f"Unexpected mask shapes: q={tuple(q_masks.shape)} k={tuple(k_masks.shape)}")
    for layer_idx, layer in enumerate(model.model.layers):
        layer.self_attn = _replace_llama_attention(
            layer.self_attn,
            model.config,
            layer_idx,
            conversion,
            q_masks[layer_idx],
            k_masks[layer_idx],
            initialize_from_source,
        )
    model.config.mha2mla = {**conversion.to_dict(), "format": MHA2MLA_LLAMA_FORMAT}
    model.config._attn_implementation = "eager"
    return model


@torch.no_grad()
def estimate_llama_qk_2norm_ranks(
    model: LlamaForCausalLM,
    calibration_batches: Iterable[torch.Tensor],
    max_batches: int | None = None,
) -> torch.Tensor:
    """Estimate MHA2MLA 2-norm RoPE coordinate ranks for each Llama layer."""
    if not isinstance(model, LlamaForCausalLM):
        raise TypeError(f"Expected LlamaForCausalLM, got {type(model).__name__}")
    config = model.config
    head_dim = _head_dim(config)
    layer_inputs: dict[int, torch.Tensor] = {}
    hooks = []

    def capture(layer_idx: int):
        def hook(_module, args, kwargs):
            hidden = kwargs.get("hidden_states")
            if hidden is None and args:
                hidden = args[0]
            layer_inputs[layer_idx] = hidden.detach()

        return hook

    for layer_idx, layer in enumerate(model.model.layers):
        hooks.append(layer.self_attn.register_forward_pre_hook(capture(layer_idx), with_kwargs=True))
    q_total = torch.zeros(
        config.num_hidden_layers, config.num_attention_heads, head_dim // 2, dtype=torch.float64
    )
    k_total = torch.zeros(
        config.num_hidden_layers, config.num_key_value_heads, head_dim // 2, dtype=torch.float64
    )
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
                q_norm = torch.linalg.vector_norm(
                    q.view(*q.shape[:-1], 2, head_dim // 2).transpose(-1, -2), dim=-1
                )
                k_norm = torch.linalg.vector_norm(
                    k.view(*k.shape[:-1], 2, head_dim // 2).transpose(-1, -2), dim=-1
                )
                q_total[layer_idx] += q_norm.mean(dim=(0, 1)).double().cpu()
                k_total[layer_idx] += k_norm.mean(dim=(0, 1)).double().cpu()
            seen += 1
    finally:
        for hook in hooks:
            hook.remove()
        model.train(was_training)
    if seen == 0:
        raise ValueError("No calibration batches were provided")
    group_size = config.num_attention_heads // config.num_key_value_heads
    q_grouped = (q_total / seen).view(
        config.num_hidden_layers, config.num_key_value_heads, group_size, head_dim // 2
    ).sum(dim=2)
    importance = q_grouped * (k_total / seen)
    sorted_indices = torch.argsort(importance, dim=-1, descending=True)
    ranks = torch.empty_like(sorted_indices, dtype=torch.long)
    rank_values = torch.arange(head_dim // 2, dtype=torch.long).expand_as(sorted_indices)
    ranks.scatter_(-1, sorted_indices, rank_values)
    return ranks


def llama_masks_from_2norm(
    model: LlamaForCausalLM, conversion: MHA2MLAConfig, calibration_batches: Iterable[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ranks = estimate_llama_qk_2norm_ranks(model, calibration_batches)
    q_masks, k_masks = masks_from_qk_ranks(model.config, conversion, ranks)
    return ranks, q_masks, k_masks


def is_mha2mla_llama_checkpoint(model_path: str | os.PathLike[str]) -> bool:
    try:
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    except Exception:
        return False
    spec = getattr(config, "mha2mla", None)
    return isinstance(spec, dict) and spec.get("format") == MHA2MLA_LLAMA_FORMAT


def load_mha2mla_llama(
    model_path: str | os.PathLike[str],
    torch_dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str | None = None,
) -> LlamaForCausalLM:
    """Load a serialized Llama MHA2MLA eager checkpoint."""
    model_path = Path(model_path)
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    spec = getattr(config, "mha2mla", None)
    if not isinstance(spec, dict) or spec.get("format") != MHA2MLA_LLAMA_FORMAT:
        raise ValueError(f"{model_path} is not a {MHA2MLA_LLAMA_FORMAT} checkpoint")
    conversion = MHA2MLAConfig.from_dict(spec)
    config._attn_implementation = "eager"
    model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
    if not isinstance(model, LlamaForCausalLM):
        raise TypeError(f"Expected LlamaForCausalLM, got {type(model).__name__}")
    q_masks, k_masks = default_masks(config, conversion)
    convert_llama_to_mha2mla(
        model, conversion, q_masks, k_masks, initialize_from_source=False
    )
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
