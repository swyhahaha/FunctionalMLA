#!/usr/bin/env python3
"""Benchmark greedy autoregressive throughput on a fixed prompt JSONL file."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROMPTS = ROOT / "data" / "benchmarks" / "alpaca.jsonl"


def load_prompts(
    num_prompts: int,
    prompt_data_path: str | os.PathLike[str] | None = None,
    root_dir: str | os.PathLike[str] | None = None,
) -> list[str]:
    """Load exactly ``num_prompts`` prompts from a JSONL artifact."""

    path = Path(prompt_data_path or DEFAULT_PROMPTS)
    if not path.is_file() and root_dir is not None:
        path = Path(root_dir) / path
    if not path.is_file():
        raise FileNotFoundError(f"Prompt JSONL not found: {path}")

    prompts: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            prompt = str(record.get("prompt", "")).strip()
            if not prompt:
                raise ValueError(f"Missing prompt at {path}:{line_number}")
            prompts.append(prompt)

    if len(prompts) < num_prompts:
        raise ValueError(
            f"Requested {num_prompts} prompts, but {path} contains only {len(prompts)}"
        )
    return prompts[:num_prompts]


def get_prompts(
    num_prompts: int,
    prompt_source: str | None = None,
    prompt_data_path: str | None = None,
    root_dir: str | None = None,
) -> list[str]:
    """Compatibility wrapper used by the speculative-decoding benchmarks."""

    source = (prompt_source or os.environ.get("BENCH_PROMPT_SOURCE", "jsonl")).lower()
    if source not in {"json", "jsonl"}:
        raise ValueError(f"Only frozen JSONL prompts are supported, got: {source}")
    data_path = prompt_data_path or os.environ.get("BENCH_PROMPT_DATA_PATH")
    return load_prompts(num_prompts, data_path, root_dir)


def encode_prompt(tokenizer, prompt: str, device: torch.device) -> torch.Tensor:
    try:
        token_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
        )
    except Exception:
        token_ids = tokenizer.encode(
            prompt,
            add_special_tokens=True,
            return_tensors="pt",
        )
    if token_ids.ndim == 1:
        token_ids = token_ids.unsqueeze(0)
    return token_ids.to(device)


@torch.inference_mode()
def run_benchmark(
    model_path: str,
    num_prompts: int = 200,
    max_tokens: int = 128,
    root_dir: str | None = None,
    device: str | None = None,
    prompt_source: str | None = None,
    prompt_data_path: str | None = None,
) -> dict:
    """Measure total-token and output-token throughput."""

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    prompts = get_prompts(
        num_prompts,
        prompt_source=prompt_source,
        prompt_data_path=prompt_data_path,
        root_dir=root_dir,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    model_device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    total_prompt_tokens = 0
    total_output_tokens = 0
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    started = time.perf_counter()
    for index, prompt in enumerate(prompts, start=1):
        input_ids = encode_prompt(tokenizer, prompt, model_device)
        total_prompt_tokens += input_ids.shape[1]
        output_ids = model.generate(
            input_ids,
            max_new_tokens=max_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            use_cache=True,
        )
        total_output_tokens += output_ids.shape[1] - input_ids.shape[1]
        print(f"[{index}/{len(prompts)}]", flush=True)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    return {
        "model": model_path,
        "num_prompts": len(prompts),
        "max_new_tokens": max_tokens,
        "total_prompt_tokens": total_prompt_tokens,
        "total_output_tokens": total_output_tokens,
        "elapsed_sec": round(elapsed, 2),
        "tokens_per_sec": round(
            (total_prompt_tokens + total_output_tokens) / elapsed,
            2,
        ),
        "output_tokens_per_sec": round(total_output_tokens / elapsed, 2),
        "prompt_data_path": str(prompt_data_path or DEFAULT_PROMPTS),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt-data-path", required=True)
    parser.add_argument("--num-prompts", type=int, default=200)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_benchmark(
        model_path=args.model,
        num_prompts=args.num_prompts,
        max_tokens=args.max_tokens,
        root_dir=str(ROOT),
        device=args.device,
        prompt_source="jsonl",
        prompt_data_path=args.prompt_data_path,
    )
    print(json.dumps(result, indent=2), flush=True)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(result, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
