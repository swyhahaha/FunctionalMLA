"""Utility functions for speculative sampling.

References: https://arxiv.org/abs/2211.17192 and
https://arxiv.org/abs/2302.01318.
"""
from __future__ import annotations

import torch


def norm_logits(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.0,
) -> torch.Tensor:
    """Normalize logits with temperature, top-k, and top-p filtering."""
    if temperature > 0:
        # Avoid overflow when temperature is extremely small.
        if temperature < 1e-7:
            temperature = 1.0
        logits = logits / temperature
    if top_k > 0:
        indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits = logits.masked_fill(indices_to_remove, float("-inf"))
    if top_p > 0 and top_p < 1:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0
        indices_to_remove = sorted_indices_to_remove.scatter(
            -1, sorted_indices, sorted_indices_to_remove
        )
        logits = logits.masked_fill(indices_to_remove, float("-inf"))
    return torch.softmax(logits, dim=-1)


def sample(probs: torch.Tensor) -> torch.Tensor:
    """Sample token IDs, falling back to argmax for an invalid distribution."""
    probs = probs.float()
    sm = probs.sum(dim=-1, keepdim=True)
    if (sm <= 0).any() or torch.isnan(sm).any():
        return probs.argmax(dim=-1, keepdim=True)
    probs = probs / sm
    probs = probs.clamp(min=1e-10)
    probs = probs / probs.sum(dim=-1, keepdim=True)
    return torch.multinomial(probs, num_samples=1)


def max_fn(x: torch.Tensor) -> torch.Tensor:
    """
    Corrected rejection-sampling distribution ``max(0, p - q)``.
    """
    return torch.clamp(x, min=0.0)
