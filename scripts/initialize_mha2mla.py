#!/usr/bin/env python3
"""Initialize an MHA2MLA checkpoint with paper-style S2-norm and joint SVD."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transmla.mha2mla_llama import convert_llama_to_mha2mla, llama_masks_from_2norm
from transmla.mha2mla_qwen import (
    MHA2MLAConfig,
    convert_qwen2_to_mha2mla,
    estimate_qk_2norm_ranks,
    masks_from_qk_ranks,
)
from transmla.speculative_vocab import align_vocab_for_speculative_decoding
from transmla.utils import get_dataset, prepare_dataloader


def calibration_batches(
    tokenizer,
    dataset_name: str,
    samples: int,
    sequence_length: int,
    seed: int,
) -> list[torch.Tensor]:
    dataset = get_dataset(dataset_name)["train"]
    loader = prepare_dataloader(
        dataset=dataset,
        tokenizer=tokenizer,
        max_seqlen=sequence_length,
        batch_size=1,
        nsamples=samples,
        seed=seed,
    )
    batches = [batch["input_ids"].to("cuda", non_blocking=True) for batch in loader]
    if len(batches) != samples:
        raise RuntimeError(f"Expected {samples} Alpaca calibration batches, got {len(batches)}")
    return batches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("llama", "qwen"), required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--target-model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--calibration-dataset",
        choices=("alpaca", "wikitext2"),
        default="alpaca",
        help="Unlabeled corpus used only to estimate S2-norm RoPE coordinates.",
    )
    parser.add_argument("--calibration-samples", type=int, required=True)
    parser.add_argument("--sequence-length", type=int, required=True)
    parser.add_argument("--rope-dim", type=int, required=True)
    parser.add_argument("--low-rank-per-kv-head", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty checkpoint: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="eager",
    ).to("cuda")
    conversion = MHA2MLAConfig(
        rope_dim=args.rope_dim,
        low_rank_per_kv_head=args.low_rank_per_kv_head,
        partial_rope_strategy="2-norm",
        svd_init_method="joint",
    )
    batches = calibration_batches(
        tokenizer,
        args.calibration_dataset,
        args.calibration_samples,
        args.sequence_length,
        args.seed,
    )
    if args.kind == "llama":
        ranks, q_masks, k_masks = llama_masks_from_2norm(model, conversion, batches)
        model = convert_llama_to_mha2mla(model, conversion, q_masks, k_masks)
    else:
        ranks = estimate_qk_2norm_ranks(model, batches)
        q_masks, k_masks = masks_from_qk_ranks(model.config, conversion, ranks)
        model = convert_qwen2_to_mha2mla(model, conversion, q_masks, k_masks)
    torch.save(ranks, args.output / "qk_2norm_ranks.pt")
    align_vocab_for_speculative_decoding(model, tokenizer, args.target_model)
    model.eval()
    model.save_pretrained(args.output, safe_serialization=True)
    tokenizer.save_pretrained(args.output)
    (args.output / "mha2mla_run_metadata.json").write_text(
        json.dumps(
            {
                "initialization": "s2_norm_partial_rope_joint_svd",
                "base_model": args.base_model,
                "target_model": args.target_model,
                "calibration_dataset": args.calibration_dataset,
                "calibration_samples": args.calibration_samples,
                "sequence_length": args.sequence_length,
                "seed": args.seed,
                "conversion": model.config.mha2mla,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": "complete", "output": str(args.output)}))


if __name__ == "__main__":
    main()
