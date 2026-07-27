"""Speculative sampling with KV-cache reuse.

Reference: https://arxiv.org/abs/2211.17192
"""
from __future__ import annotations

import torch

from .kvcache_model import KVCacheModel
from .utils import max_fn, sample


@torch.no_grad()
def speculative_sampling(
    prefix: torch.Tensor,
    approx_model: torch.nn.Module,
    target_model: torch.nn.Module,
    max_len: int,
    gamma: int = 4,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.0,
    stop_token_ids: list[int] | None = None,
    random_seed: int | None = None,
    return_acceptance_stats: bool = False,
    return_acceptance_trace: bool = False,
    dynamic_gamma: bool = False,
    gamma_min: int = 1,
    gamma_max: int = 8,
    lenience: float = 1.0,
) -> torch.Tensor | tuple[torch.Tensor, int, int] | tuple[torch.Tensor, int, int, list[dict[str, int]]] | tuple[torch.Tensor, list[dict[str, int]]]:
    """
    Speculative sampling with KV-cache reuse. When temperature is zero and
    top-k/top-p are disabled, verification uses an argmax-only fast path.
    """
    seq_len = prefix.shape[1]
    T = seq_len + max_len
    assert prefix.shape[0] == 1, "batch size must be 1"
    draft_dev = next(approx_model.parameters()).device
    target_dev = next(target_model.parameters()).device
    prefix = prefix.to(draft_dev)

    approx_cache = KVCacheModel(approx_model, temperature, top_k, top_p)
    target_cache = KVCacheModel(target_model, temperature, top_k, top_p)
    greedy = approx_cache._greedy

    stop_token_ids = set(stop_token_ids or [])
    total_accepted = 0
    total_proposed = 0
    acceptance_trace: list[dict[str, int]] | None = [] if return_acceptance_trace else None
    split_gpu = draft_dev != target_dev

    while prefix.shape[1] < T:
        prefix_len = prefix.shape[1]
        round_gamma = gamma

        x = approx_cache.generate(prefix, round_gamma)
        x_for_target = x.to(target_dev, non_blocking=True) if split_gpu else x
        _ = target_cache.generate(
            x_for_target,
            1,
            draft_gamma=round_gamma,
            prefix_len_before_draft=prefix_len,
        )

        n = prefix_len + round_gamma - 1

        if greedy:
            for i in range(round_gamma):
                draft_tok = x[0, prefix_len + i].item()
                target_tok = target_cache.argmax_row(prefix_len + i - 1)[0, 0].item()
                if draft_tok != target_tok:
                    n = prefix_len + i - 1
                    break
                if draft_tok in stop_token_ids:
                    n = prefix_len + i - 1
                    break
        else:
            for i in range(round_gamma):
                if random_seed is not None:
                    torch.manual_seed(random_seed)
                r = torch.rand(1, device=target_dev)
                j = x[:, prefix_len + i].reshape(-1, 1).to(target_dev)

                row_q = approx_cache.prob_row(prefix_len + i - 1).to(target_dev)
                row_p = target_cache.prob_row(prefix_len + i - 1)
                q_prob = row_q.gather(1, j).squeeze(-1).clamp(min=1e-10)
                p_prob = row_p.gather(1, j).squeeze(-1).clamp(min=1e-10)

                ratio = (lenience * p_prob / q_prob).clamp(max=1.0).squeeze()
                if r > ratio:
                    n = prefix_len + i - 1
                    break

                if j.squeeze().item() in stop_token_ids:
                    n = prefix_len + i - 1
                    break

        assert n >= prefix_len - 1, f"n {n}, prefix_len {prefix_len}"
        accepted_this_round = n - prefix_len + 1
        if return_acceptance_stats or return_acceptance_trace:
            total_accepted += accepted_this_round
            total_proposed += round_gamma
        if acceptance_trace is not None:
            acceptance_trace.append(
                {
                    "generated_before": int(prefix_len - seq_len),
                    "proposed": int(round_gamma),
                    "accepted": int(accepted_this_round),
                }
            )
        prefix = x[:, : n + 1]

        if n < prefix_len + round_gamma - 1:
            approx_cache.rollback(n + 1)
            if greedy:
                t = target_cache.argmax_row(n)
            else:
                row_p_n = target_cache.prob_row(n)
                row_q_n = approx_cache.prob_row(n).to(target_dev)
                diff = row_p_n - row_q_n
                corrected = max_fn(diff)
                cs = corrected.sum(dim=-1, keepdim=True)
                if (cs <= 1e-10).any():
                    corrected = target_cache.prob_row(n)
                else:
                    corrected = corrected / cs
                t = sample(corrected)
            target_cache.rollback(n + 1)
        else:
            approx_cache.rollback(n + 1)
            if greedy:
                t = target_cache.argmax_row_last()
            else:
                p_last = target_cache.prob_row_last()
                if (p_last.sum(dim=-1) <= 1e-10).any():
                    t = p_last.argmax(dim=-1, keepdim=True)
                else:
                    t = sample(p_last)
            target_cache.rollback(n + 2)

        if dynamic_gamma:
            acc_ratio = accepted_this_round / max(round_gamma, 1)
            if acc_ratio >= 1.0:
                gamma = min(round_gamma + 1, gamma_max)
            elif acc_ratio <= 0.3:
                gamma = max(round_gamma - 1, gamma_min)

        t_draft = t.to(draft_dev, non_blocking=True) if split_gpu else t
        prefix = torch.cat((prefix, t_draft), dim=1)

        if t.item() in stop_token_ids:
            break

    if return_acceptance_trace:
        assert acceptance_trace is not None
        if return_acceptance_stats:
            return prefix, total_accepted, total_proposed, acceptance_trace
        return prefix, acceptance_trace
    if return_acceptance_stats:
        return prefix, total_accepted, total_proposed
    return prefix
