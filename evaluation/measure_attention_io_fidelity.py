#!/usr/bin/env python3
"""Measure attention-output error on original-GQA hidden-state inputs.

Teacher attention I/O is cached on held-out text, then the converted attention
module is evaluated directly on those same hidden states.  This isolates the
functional attention reconstruction from downstream hidden-state drift.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transmla.utils import get_attn_io_outputs, get_dataset, prepare_dataloader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-model", required=True)
    parser.add_argument("--student-model", required=True)
    parser.add_argument("--dataset", choices=("wikitext2", "ptb", "c4", "alpaca"), default="wikitext2")
    parser.add_argument("--nsamples", type=int, default=16)
    parser.add_argument("--max-seqlen", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-json", required=True)
    return parser.parse_args()


def load_model(path: str, device: torch.device):
    return AutoModelForCausalLM.from_pretrained(
        path,
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    ).to(device).eval()


def causal_mask(mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Build the 4D additive causal mask used for a direct attention call."""

    batch_size, sequence_length = mask.shape
    negative = torch.finfo(dtype).min
    base = torch.full((sequence_length, sequence_length), negative, device=mask.device, dtype=dtype)
    base = torch.triu(base, diagonal=1)
    base = base.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, -1, -1).clone()
    base.masked_fill_(mask[:, None, None, :] == 0, negative)
    return base


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dataset = get_dataset(args.dataset)
    loader = prepare_dataloader(
        dataset=dataset["test"],
        tokenizer=tokenizer,
        max_seqlen=args.max_seqlen,
        batch_size=args.batch_size,
        nsamples=args.nsamples,
        seed=args.seed,
    )

    teacher = load_model(args.teacher_model, device)
    references = get_attn_io_outputs(teacher, loader, message="Caching held-out GQA attention I/O")
    del teacher
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    inputs, targets, positions, masks = references
    student = load_model(args.student_model, device)
    if len(student.model.layers) != len(inputs):
        raise ValueError(f"Layer count mismatch: student={len(student.model.layers)} teacher={len(inputs)}")

    layers: list[dict] = []
    overall_diff = 0.0
    overall_ref = 0.0
    overall_elements = 0
    for layer_index, layer in enumerate(student.model.layers):
        diff_sum = 0.0
        ref_sum = 0.0
        valid_elements = 0
        attention = layer.self_attn
        dtype = next(attention.parameters()).dtype
        for batch_index, hidden_cpu in enumerate(inputs[layer_index]):
            hidden = hidden_cpu.to(device=device, dtype=dtype, non_blocking=True)
            target = targets[layer_index][batch_index].to(device=device, dtype=dtype, non_blocking=True)
            mask = masks[batch_index].to(device=device, non_blocking=True)
            cos, sin = positions[batch_index]
            output = attention(
                hidden,
                attention_mask=causal_mask(mask, dtype),
                position_embeddings=(
                    cos.to(device=device, dtype=dtype, non_blocking=True),
                    sin.to(device=device, dtype=dtype, non_blocking=True),
                ),
                use_cache=False,
            )
            prediction = output[0] if isinstance(output, (tuple, list)) else output
            valid = mask[:, :, None].to(dtype=torch.float32)
            diff_sum += float((((prediction.float() - target.float()) ** 2) * valid).sum())
            ref_sum += float(((target.float() ** 2) * valid).sum())
            valid_elements += int(valid.sum()) * int(target.shape[-1])
        relative_mse = diff_sum / max(ref_sum, 1.0e-12)
        layers.append(
            {
                "layer": layer_index,
                "squared_error_sum": diff_sum,
                "reference_squared_sum": ref_sum,
                "relative_mse": relative_mse,
                "relative_rmse": relative_mse**0.5,
                "valid_elements": valid_elements,
            }
        )
        overall_diff += diff_sum
        overall_ref += ref_sum
        overall_elements += valid_elements

    overall_relative_mse = overall_diff / max(overall_ref, 1.0e-12)
    result = {
        "teacher_model": args.teacher_model,
        "student_model": args.student_model,
        "dataset": args.dataset,
        "split": "test",
        "nsamples": args.nsamples,
        "max_seqlen": args.max_seqlen,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "aggregate_relative_mse": overall_relative_mse,
        "aggregate_relative_rmse": overall_relative_mse**0.5,
        "valid_elements": overall_elements,
        "layers": layers,
    }
    output = Path(args.output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "layers"}, indent=2))


if __name__ == "__main__":
    main()
