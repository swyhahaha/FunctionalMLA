"""Vocabulary alignment helpers for draft-model speculative decoding."""

from __future__ import annotations

import torch
from transformers import AutoConfig, AutoTokenizer


def align_vocab_for_speculative_decoding(
    model, draft_tokenizer: AutoTokenizer, target_model_path: str | None
) -> None:
    """Pad unused draft vocabulary rows when a target has a larger config vocab.

    vLLM requires equal model vocabulary sizes for draft-model speculative decoding.
    Some Qwen2.5 checkpoints use identical tokenizers but different padded
    ``config.vocab_size`` values. Padding only the unused suffix preserves all
    tokenizer-reachable rows while allowing the pair to share a vLLM engine.
    """
    if not target_model_path:
        return

    target_config = AutoConfig.from_pretrained(target_model_path, trust_remote_code=True)
    target_tokenizer = AutoTokenizer.from_pretrained(target_model_path, trust_remote_code=True)
    if draft_tokenizer.get_vocab() != target_tokenizer.get_vocab():
        raise ValueError(
            "Draft and target tokenizers differ; speculative decoding requires "
            "an identical token-to-id mapping."
        )

    input_embeddings = model.get_input_embeddings()
    if input_embeddings is None:
        raise ValueError("The draft model has no input embeddings to align.")
    old_vocab_size = input_embeddings.weight.shape[0]
    target_vocab_size = int(target_config.vocab_size)
    if target_vocab_size < old_vocab_size:
        raise ValueError(
            f"Target vocabulary ({target_vocab_size}) is smaller than the draft "
            f"vocabulary ({old_vocab_size})."
        )
    if target_vocab_size == old_vocab_size:
        print(f"Speculative vocab already aligned at {old_vocab_size} tokens.")
        return

    model.resize_token_embeddings(target_vocab_size, mean_resizing=False)
    with torch.no_grad():
        model.get_input_embeddings().weight[old_vocab_size:].zero_()
        output_embeddings = model.get_output_embeddings()
        if output_embeddings is not None:
            output_embeddings.weight[old_vocab_size:].zero_()
            if getattr(output_embeddings, "bias", None) is not None:
                output_embeddings.bias[old_vocab_size:].zero_()
    model.config.vocab_size = target_vocab_size
    print(
        "Aligned speculative vocabulary: "
        f"{old_vocab_size} -> {target_vocab_size} using {target_model_path}."
    )
