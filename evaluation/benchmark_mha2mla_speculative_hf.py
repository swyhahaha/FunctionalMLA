#!/usr/bin/env python3
"""Benchmark MHA2MLA or native GQA drafts with Hugging Face sampling.

MHA2MLA's released Qwen path reconstructs full K/V tensors and uses standard
PyTorch attention.  It is intentionally evaluated here instead of being passed
to the DeepSeek-MLA vLLM backend, whose compressed-cache contract is different.
The same entry point can load a normal Hugging Face E2E draft for a matched
target, prompts, decoding schedule, and measurement protocol.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from benchmark_inference_speed import get_prompts  # noqa: E402
from sampling.speculative import speculative_sampling  # noqa: E402
from transmla.mha2mla_llama import (  # noqa: E402
    is_mha2mla_llama_checkpoint,
    load_mha2mla_llama,
)
from transmla.mha2mla_qwen import is_mha2mla_checkpoint, load_mha2mla_qwen2  # noqa: E402


def resolve_model_path(path: str, root: str | None) -> str:
    if os.path.isdir(path) or root is None:
        return path
    candidate = os.path.join(root, path)
    return candidate if os.path.isdir(candidate) else path


def encode_prompt(tokenizer, prompt: str, device: torch.device) -> torch.Tensor:
    try:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            return_tensors=None,
            tokenizer=tokenizer,
        )
    except Exception:
        ids = tokenizer.encode(prompt, add_special_tokens=True, return_tensors=None)
    if isinstance(ids, str):
        ids = tokenizer.encode(ids, add_special_tokens=False)
    if not isinstance(ids, (list, tuple)):
        raise TypeError(f"Unexpected tokenizer output type: {type(ids).__name__}")
    return torch.tensor([[int(token_id) for token_id in ids]], dtype=torch.long, device=device)


def load_standard_model(path: str, dtype: torch.dtype, device: str) -> torch.nn.Module:
    kwargs = {
        "torch_dtype": dtype,
        "trust_remote_code": True,
        # Stream checkpoint shards through the meta-model path so loading a
        # draft beside an 8B verifier does not retain an avoidable peak.
        "low_cpu_mem_usage": True,
    }
    if device.startswith("cuda"):
        return AutoModelForCausalLM.from_pretrained(path, device_map={"": 0}, **kwargs)
    return AutoModelForCausalLM.from_pretrained(path, **kwargs).to(device)


def summarize_position_bins(trace: list[dict[str, int]], max_tokens: int) -> dict[str, dict[str, int]]:
    """Summarize draft proposals by generated-token position without storing every round."""

    bins = {
        "1-16": {"accepted": 0, "proposed": 0},
        "17-64": {"accepted": 0, "proposed": 0},
        "65+": {"accepted": 0, "proposed": 0},
    }
    for round_stats in trace:
        generated_before = int(round_stats["generated_before"])
        proposed = int(round_stats["proposed"])
        accepted = int(round_stats["accepted"])
        for offset in range(proposed):
            position = generated_before + offset + 1
            if position > max_tokens:
                break
            label = "1-16" if position <= 16 else "17-64" if position <= 64 else "65+"
            bins[label]["proposed"] += 1
            bins[label]["accepted"] += int(offset < accepted)
    return bins


def run_benchmark(
    *,
    target_model: str,
    draft_model: str,
    draft_loader: str,
    root_dir: str | None,
    num_prompts: int,
    max_tokens: int,
    gamma: int,
    output_json: str | None,
    device: str | None,
    prompt_data_path: str | None,
    record_details: bool = False,
) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    target_model = resolve_model_path(target_model, root_dir)
    draft_model = resolve_model_path(draft_model, root_dir)
    is_qwen_mha = is_mha2mla_checkpoint(draft_model)
    is_llama_mha = is_mha2mla_llama_checkpoint(draft_model)
    if draft_loader == "auto":
        draft_loader = "mha2mla" if (is_qwen_mha or is_llama_mha) else "hf"
    if draft_loader == "mha2mla" and not (is_qwen_mha or is_llama_mha):
        raise ValueError(f"Draft is not a saved MHA2MLA checkpoint: {draft_model}")

    prompts = get_prompts(
        num_prompts,
        prompt_source="jsonl",
        prompt_data_path=prompt_data_path,
        root_dir=root_dir,
    )
    tokenizer = AutoTokenizer.from_pretrained(target_model, trust_remote_code=True)
    draft_tokenizer = AutoTokenizer.from_pretrained(draft_model, trust_remote_code=True)
    if tokenizer.get_vocab() != draft_tokenizer.get_vocab():
        raise ValueError("Target and draft tokenizers must have identical token-to-id mappings")

    print(f"Loading target={target_model}", flush=True)
    target = load_standard_model(target_model, dtype=dtype, device=device)
    print(f"Loading draft={draft_model} ({draft_loader})", flush=True)
    if device.startswith("cuda"):
        # Release transient allocations from verifier loading before the draft
        # is materialized on the same 24 GiB device.
        gc.collect()
        torch.cuda.empty_cache()
    if draft_loader == "mha2mla":
        draft = (
            load_mha2mla_llama(draft_model, torch_dtype=dtype, device=device)
            if is_llama_mha
            else load_mha2mla_qwen2(draft_model, torch_dtype=dtype, device=device)
        )
    else:
        draft = load_standard_model(draft_model, dtype=dtype, device=device)
    target.eval()
    draft.eval()

    draft_device = next(draft.parameters()).device
    target_device = next(target.parameters()).device
    if draft_device != target_device:
        raise RuntimeError(
            f"This single-stream benchmark requires co-located models, got draft={draft_device} target={target_device}"
        )
    stop_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
    total_output = total_prompt = total_accepted = total_proposed = total_verifier_calls = 0
    per_prompt: list[dict] = []

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    started = time.perf_counter()
    for index, prompt in enumerate(prompts, start=1):
        prefix = encode_prompt(tokenizer, prompt, draft_device)
        total_prompt += prefix.shape[1]
        sampling_result = speculative_sampling(
            prefix=prefix,
            approx_model=draft,
            target_model=target,
            max_len=max_tokens,
            gamma=gamma,
            temperature=0.0,
            stop_token_ids=stop_ids,
            return_acceptance_stats=True,
            return_acceptance_trace=record_details,
        )
        if record_details:
            output, accepted, proposed, trace = sampling_result
            total_verifier_calls += len(trace)
            per_prompt.append(
                {
                    "prompt_index": index - 1,
                    "prompt_tokens": int(prefix.shape[1]),
                    "output_tokens": int(output.shape[1] - prefix.shape[1]),
                    "accepted": int(accepted),
                    "proposed": int(proposed),
                    "verifier_calls": len(trace),
                    "position_bins": summarize_position_bins(trace, max_tokens),
                }
            )
        else:
            output, accepted, proposed = sampling_result
        total_output += output.shape[1] - prefix.shape[1]
        total_accepted += accepted
        total_proposed += proposed
        print(f"[{index}/{len(prompts)}] accepted={accepted}/{proposed}", flush=True)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    acceptance = total_accepted / total_proposed if total_proposed else None
    result = {
        "target_model": target_model,
        "draft_model": draft_model,
        "draft_loader": draft_loader,
        "backend": "hf",
        "draft_attention_path": "mha2mla_reconstructed_kv_eager" if draft_loader == "mha2mla" else "checkpoint_default",
        "num_prompts": len(prompts),
        "total_prompt_tokens": total_prompt,
        "total_output_tokens": total_output,
        "total_accepted": total_accepted,
        "total_proposed": total_proposed,
        "total_verifier_calls": total_verifier_calls if record_details else None,
        "elapsed_sec": round(elapsed, 2),
        "tokens_per_sec": round((total_prompt + total_output) / elapsed, 2),
        "output_tokens_per_sec": round(total_output / elapsed, 2),
        "acceptance_rate": round(acceptance, 4) if acceptance is not None else None,
        "prompt_source": "jsonl",
        "prompt_data_path": prompt_data_path,
    }
    if record_details:
        result["per_prompt"] = per_prompt
    print(json.dumps(result, indent=2), flush=True)
    if output_json:
        output_path = Path(output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Results saved to {output_path}", flush=True)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--draft-loader", choices=("auto", "hf", "mha2mla"), default="auto")
    parser.add_argument("--root", default=None)
    parser.add_argument("--prompt-data-path", required=True)
    parser.add_argument("--num-prompts", type=int, default=200)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--gamma", type=int, default=4)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--record-details", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--protocol-id", default=None)
    parser.add_argument("--protocol-manifest", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_benchmark(
        target_model=args.target,
        draft_model=args.draft,
        draft_loader=args.draft_loader,
        root_dir=args.root or str(ROOT),
        num_prompts=args.num_prompts,
        max_tokens=args.max_tokens,
        gamma=args.gamma,
        output_json=args.output_json,
        device=args.device,
        prompt_data_path=args.prompt_data_path,
        record_details=args.record_details,
    )
