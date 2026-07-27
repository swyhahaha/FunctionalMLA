"""Indexed partial-RoPE used by the TP=1 MHA2MLA vLLM adapters."""

from __future__ import annotations

import torch
from torch import nn
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS


class IndexedPartialRoPE(nn.Module):
    """Apply the exact per-head RoPE coordinates serialized in MHA2MLA.

    MHA2MLA reorders selected rotary coordinates before the remaining content
    dimensions.  A standard contiguous rotary kernel would therefore rotate the
    wrong frequencies for 2-norm masks.  This small TP=1 path reconstructs the
    selected phase table directly from the Hugging Face RoPE definition.
    """

    def __init__(
        self,
        config,
        *,
        num_query_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rope_dim: int,
    ) -> None:
        super().__init__()
        if rope_dim <= 0 or rope_dim > head_dim or rope_dim % 2:
            raise ValueError(f"Invalid partial RoPE dimensions: {rope_dim}/{head_dim}")
        rope_scaling = getattr(config, "rope_scaling", None) or {}
        rope_type = rope_scaling.get("rope_type", rope_scaling.get("type", "default"))
        if rope_type not in ROPE_INIT_FUNCTIONS:
            raise ValueError(f"Unsupported RoPE type for MHA2MLA vLLM: {rope_type}")
        inv_freq, attention_scaling = ROPE_INIT_FUNCTIONS[
            rope_type
        ](config, device=torch.device("cpu"))
        if inv_freq.numel() != head_dim // 2:
            raise ValueError(
                f"RoPE frequency length {inv_freq.numel()} does not match head_dim={head_dim}"
            )
        self.num_query_heads = int(num_query_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.rope_dim = int(rope_dim)
        self.attention_scaling = float(attention_scaling)
        self.register_buffer("inv_freq", inv_freq.float(), persistent=False)

    def _apply(
        self,
        positions: torch.Tensor,
        states: torch.Tensor,
        indices: torch.Tensor,
        heads: int,
    ) -> torch.Tensor:
        token_count = states.shape[0]
        half_rope = self.rope_dim // 2
        if states.shape[-1] != heads * self.head_dim:
            raise ValueError(f"Unexpected attention width: {states.shape[-1]}")
        if indices.numel() != heads * self.rope_dim:
            raise ValueError(
                f"Unexpected MHA2MLA mask width: {indices.numel()} for {heads} heads"
            )
        selected = indices.to(device=states.device, dtype=torch.long).view(
            heads, self.rope_dim
        )[:, :half_rope]
        selected = torch.remainder(selected, self.head_dim)
        frequencies = self.inv_freq.to(device=states.device).index_select(
            0, selected.reshape(-1)
        ).view(heads, half_rope)
        positions = positions.reshape(-1).to(device=states.device, dtype=torch.float32)
        if positions.numel() != token_count:
            raise ValueError(
                f"Unexpected position count {positions.numel()} for {token_count} tokens"
            )
        phase = positions[:, None, None] * frequencies[None, :, :]
        cos = (phase.cos() * self.attention_scaling).to(dtype=states.dtype)
        sin = (phase.sin() * self.attention_scaling).to(dtype=states.dtype)

        states = states.view(token_count, heads, self.head_dim)
        rope, content = states[..., : self.rope_dim], states[..., self.rope_dim :]
        first, second = rope[..., :half_rope], rope[..., half_rope:]
        rotated = torch.cat(
            (first * cos - second * sin, second * cos + first * sin), dim=-1
        )
        return torch.cat((rotated, content), dim=-1).reshape(token_count, -1)

    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        query_indices: torch.Tensor,
        key_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self._apply(positions, query, query_indices, self.num_query_heads),
            self._apply(positions, key, key_indices, self.num_kv_heads),
        )
