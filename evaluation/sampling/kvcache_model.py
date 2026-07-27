"""Causal-LM wrapper with reusable KV cache and proposal probability history.

The first call performs prefill, later calls consume only new tokens, and
``rollback`` truncates both token and cache state. Greedy decoding stores only
argmax token IDs to avoid a full-vocabulary softmax during verification.
"""
from __future__ import annotations

from typing import Optional

import torch
from transformers.cache_utils import DynamicCache

from .utils import norm_logits, sample


class KVCacheModel:
    """Record proposal history while reusing ``past_key_values``."""

    def __init__(
        self,
        model: torch.nn.Module,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 0.0,
    ):
        self.model = model
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.device = next(model.parameters()).device
        self._greedy = temperature <= 1e-6 and top_k <= 0 and (top_p <= 0 or top_p >= 1.0)
        # Shape: (batch, rows, vocab); row zero maps to _prob_row_offset.
        self._prob_history: torch.Tensor | None = None
        self._prob_row_offset: Optional[int] = None
        # Greedy fast path: one argmax token ID per row.
        self._argmax_history: torch.Tensor | None = None
        self._argmax_row_offset: Optional[int] = None
        self._past: Optional[DynamicCache] = None
        self._cache_len: int = 0

    def prob_row(self, abs_seq_idx: int) -> torch.Tensor:
        """Return the probability row at an absolute sequence position."""
        if self._prob_history is None:
            raise RuntimeError("KVCacheModel._prob_history is None")
        if self._prob_row_offset is None:
            return self._prob_history[:, abs_seq_idx, :]
        rel = abs_seq_idx - self._prob_row_offset
        if rel < 0 or rel >= self._prob_history.shape[1]:
            raise IndexError(
                f"prob_row abs={abs_seq_idx} rel={rel} offset={self._prob_row_offset} "
                f"shape={tuple(self._prob_history.shape)}"
            )
        return self._prob_history[:, rel, :]

    def argmax_row(self, abs_seq_idx: int) -> torch.Tensor:
        """Return the greedy argmax token at an absolute sequence position."""
        if self._argmax_history is None:
            raise RuntimeError("KVCacheModel._argmax_history is None")
        if self._argmax_row_offset is None:
            return self._argmax_history[:, abs_seq_idx : abs_seq_idx + 1]
        rel = abs_seq_idx - self._argmax_row_offset
        return self._argmax_history[:, rel : rel + 1]

    def prob_row_last(self) -> torch.Tensor:
        if self._prob_history is None:
            raise RuntimeError("KVCacheModel._prob_history is None")
        return self._prob_history[:, -1, :]

    def argmax_row_last(self) -> torch.Tensor:
        if self._argmax_history is None:
            raise RuntimeError("KVCacheModel._argmax_history is None")
        return self._argmax_history[:, -1:]

    def _forward(self, input_ids: torch.Tensor):
        if self._past is None:
            self._past = DynamicCache()
        out = self.model(
            input_ids=input_ids,
            past_key_values=self._past,
            use_cache=True,
        )
        if getattr(out, "past_key_values", None) is not None:
            self._past = out.past_key_values
        self._cache_len += input_ids.shape[1]
        return out

    def _crop_cache(self, k: int) -> None:
        if self._past is None:
            self._cache_len = 0
            return
        if k <= 0:
            self._past = None
            self._cache_len = 0
            return
        if k >= self._cache_len:
            return
        try:
            self._past.crop(k)
        except AttributeError:
            new_cache = DynamicCache()
            for layer_idx in range(len(self._past)):
                key, value = self._past[layer_idx]
                new_cache.update(key[..., :k, :], value[..., :k, :], layer_idx)
            self._past = new_cache
        self._cache_len = k

    def _store_target_logits(
        self,
        logits: torch.Tensor,
        *,
        draft_gamma: Optional[int],
        prefix_len_before_draft: Optional[int],
    ) -> None:
        if (
            draft_gamma is not None
            and prefix_len_before_draft is not None
            and draft_gamma > 0
        ):
            start_abs = self._cache_len - logits.shape[1]
            lo_abs = prefix_len_before_draft - 1
            hi_abs = prefix_len_before_draft + draft_gamma
            lo_rel = lo_abs - start_abs
            hi_rel = hi_abs - start_abs
            if lo_rel < 0 or hi_rel > logits.shape[1]:
                slim = logits
                offset = start_abs
            else:
                slim = logits[:, lo_rel:hi_rel, :].contiguous()
                offset = lo_abs
        else:
            slim = logits
            offset = self._cache_len - logits.shape[1]

        if self._greedy:
            self._argmax_history = slim.argmax(dim=-1)
            self._argmax_row_offset = offset
            self._prob_history = None
            self._prob_row_offset = None
        else:
            self._prob_history = norm_logits(
                slim, self.temperature, self.top_k, self.top_p
            )
            self._prob_row_offset = offset
            self._argmax_history = None
            self._argmax_row_offset = None

    def generate(
        self,
        prefix: torch.Tensor,
        n: int,
        *,
        draft_gamma: Optional[int] = None,
        prefix_len_before_draft: Optional[int] = None,
    ) -> torch.Tensor:
        L = prefix.shape[1]
        if self._cache_len > L:
            self._crop_cache(L)
        new_tokens = prefix[:, self._cache_len:]

        if n == 1:
            if new_tokens.shape[1] == 0:
                new_tokens = prefix[:, -1:]
                self._crop_cache(L - 1)
            with torch.no_grad():
                out = self._forward(new_tokens)
            logits = out.logits
            del out
            self._store_target_logits(
                logits,
                draft_gamma=draft_gamma,
                prefix_len_before_draft=prefix_len_before_draft,
            )
            del logits
            return prefix

        with torch.no_grad():
            out = self._forward(new_tokens) if new_tokens.shape[1] > 0 else None
        if out is None:
            self._crop_cache(L - 1)
            with torch.no_grad():
                out = self._forward(prefix[:, -1:])
        last_logits = out.logits[:, -1:, :]
        del out

        if self._greedy:
            tok_list = [last_logits.argmax(dim=-1)]
            x = torch.cat((prefix, tok_list[0]), dim=1)
            for _ in range(n - 1):
                with torch.no_grad():
                    out = self._forward(tok_list[-1])
                tok = out.logits[:, -1:, :].argmax(dim=-1)
                del out
                tok_list.append(tok)
                x = torch.cat((x, tok), dim=1)
            self._argmax_history = torch.cat(tok_list, dim=1)
            self._argmax_row_offset = prefix.shape[1] - 1
            self._prob_history = None
            self._prob_row_offset = None
            return x

        probs_list = []
        first_probs = norm_logits(last_logits, self.temperature, self.top_k, self.top_p)
        del last_logits
        probs_list.append(first_probs.squeeze(1))
        next_tok = sample(first_probs.squeeze(1))
        x = torch.cat((prefix, next_tok), dim=1)

        for _ in range(n - 1):
            with torch.no_grad():
                out = self._forward(next_tok)
            logits_step = out.logits[:, -1, :]
            del out
            probs = norm_logits(logits_step, self.temperature, self.top_k, self.top_p)
            del logits_step
            probs_list.append(probs)
            next_tok = sample(probs)
            x = torch.cat((x, next_tok), dim=1)

        prefix_len = prefix.shape[1]
        self._prob_history = torch.stack(probs_list, dim=1)
        self._prob_row_offset = prefix_len - 1
        self._argmax_history = None
        self._argmax_row_offset = None
        return x

    def rollback(self, k: int) -> None:
        self._crop_cache(k)

        if self._argmax_history is not None and self._argmax_row_offset is not None:
            lo = self._argmax_row_offset
            if k <= lo:
                self._argmax_history = None
                self._argmax_row_offset = None
            else:
                n_keep = k - lo
                if n_keep < self._argmax_history.shape[1]:
                    self._argmax_history = self._argmax_history[:, :n_keep].contiguous()
                if self._argmax_history.shape[1] == 0:
                    self._argmax_history = None
                    self._argmax_row_offset = None
            return

        if self._prob_history is None:
            return
        if self._prob_row_offset is not None:
            lo = self._prob_row_offset
            if k <= lo:
                self._prob_history = None
                self._prob_row_offset = None
                return
            n_keep = k - lo
            if n_keep < self._prob_history.shape[1]:
                self._prob_history = self._prob_history[:, :n_keep, :].contiguous()
            if self._prob_history.shape[1] == 0:
                self._prob_history = None
                self._prob_row_offset = None
        else:
            if self._prob_history.shape[1] > k:
                self._prob_history = self._prob_history[:, :k, :].contiguous()
