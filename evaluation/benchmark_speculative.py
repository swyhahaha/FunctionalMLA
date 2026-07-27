#!/usr/bin/env python3
"""Benchmark speculative decoding throughput and acceptance with vLLM."""

from __future__ import annotations

import argparse
import os
import sys
import time
import sysconfig
from pathlib import Path

_script_dir = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_script_dir)
if _root not in sys.path:
    sys.path.insert(0, _root)
if _script_dir not in sys.path:
    sys.path.insert(0, _script_dir)

from benchmark_inference_speed import get_prompts


def _resolve_model_path(model_path: str, root_dir: str | None) -> str:
    if not root_dir:
        return model_path
    if os.path.isdir(model_path) or model_path.startswith("meta-llama/"):
        return model_path
    cand = os.path.join(root_dir, model_path)
    return cand if os.path.isdir(cand) else model_path


def _python_h_available() -> bool:
    inc = sysconfig.get_paths().get("include")
    if not inc:
        return False
    return os.path.exists(os.path.join(inc, "Python.h"))


def _vllm_use_v1_enabled() -> bool:
    v = str(os.environ.get("VLLM_USE_V1", "1")).strip().lower()
    return v in ("1", "true", "yes", "on")


def _enable_torchdynamo_fallback_if_needed(enforce_eager: bool) -> None:
    """Allow a TorchDynamo fallback when Python development headers are absent."""
    if enforce_eager or _python_h_available():
        return
    os.environ.setdefault("TORCHDYNAMO_SUPPRESS_ERRORS", "1")
    os.environ.setdefault("VLLM_USE_PRECOMPILED", "1")
    try:
        import torch._dynamo as _dynamo

        _dynamo.config.suppress_errors = True
    except Exception:
        pass
    print(
        "[vllm] Python.h missing: set TORCHDYNAMO_SUPPRESS_ERRORS=1 "
        "and VLLM_USE_PRECOMPILED=1 for fallback.",
        flush=True,
    )


def _patch_vllm_for_transmla():
    import transmla.vllm_registry.deepseek  # noqa: F401
    import transmla.vllm_registry.mha2mla_llama  # noqa: F401
    import transmla.vllm_registry.mha2mla_qwen  # noqa: F401
    from vllm.attention.backends.mla.common import MLACommonBackend, MLACommonImpl
    import vllm.config

    # Extend the vLLM MLA backend for converted model head dimensions.
    MLACommonBackend.get_supported_head_sizes = staticmethod(lambda: [576, 320, 288, 128, 136, 40])

    # FlashAttention needs a multiple-of-32 head dimension. Preserve MLA math by
    # zero-padding Q/K/V only inside its prefill kernel and trimming the output.
    if not getattr(MLACommonImpl, "_transmla_padded_flash_attn", False):
        _orig_mla_init = MLACommonImpl.__init__

        def _patched_mla_init(self, *args, **kwargs):
            _orig_mla_init(self, *args, **kwargs)
            _flash_attn = self.flash_attn_varlen_func

            def _padded_flash_attn(*fa_args, **fa_kwargs):
                q = fa_kwargs.get("q")
                k = fa_kwargs.get("k")
                v = fa_kwargs.get("v")
                if q is None or k is None or v is None:
                    return _flash_attn(*fa_args, **fa_kwargs)
                head_dim = q.shape[-1]
                padded_dim = ((head_dim + 31) // 32) * 32
                if padded_dim == head_dim:
                    return _flash_attn(*fa_args, **fa_kwargs)
                import torch.nn.functional as F
                padded = dict(fa_kwargs)
                padded["q"] = F.pad(q, (0, padded_dim - head_dim))
                padded["k"] = F.pad(k, (0, padded_dim - head_dim))
                padded["v"] = F.pad(v, (0, padded_dim - head_dim))
                result = _flash_attn(*fa_args, **padded)
                if isinstance(result, tuple):
                    return (result[0][..., :head_dim], *result[1:])
                return result[..., :head_dim]

            self.flash_attn_varlen_func = _padded_flash_attn

        MLACommonImpl.__init__ = _patched_mla_init
        MLACommonImpl._transmla_padded_flash_attn = True

    # Force Triton only for MLA draft attention. The target remains standard MHA.
    from vllm.platforms import current_platform
    from vllm.platforms.interface import _Backend
    if not getattr(current_platform, "_transmla_force_triton_mla", False):
        _orig_backend_selector = current_platform.get_attn_backend_cls

        def _transmla_backend_selector(
            selected_backend,
            head_size,
            dtype,
            kv_cache_dtype,
            block_size,
            use_v1,
            use_mla,
        ):
            if use_mla:
                selected_backend = _Backend.TRITON_MLA
            return _orig_backend_selector(
                selected_backend,
                head_size,
                dtype,
                kv_cache_dtype,
                block_size,
                use_v1,
                use_mla,
            )

        current_platform.get_attn_backend_cls = _transmla_backend_selector
        current_platform._transmla_force_triton_mla = True

    # Converted MLA drafts are regular draft models, not DeepSeek MTP modules.
    _orig_override = vllm.config.SpeculativeConfig.hf_config_override

    def _patched_hf_config_override(hf_config):
        archs = getattr(hf_config, "architectures", None) or []
        if set(archs) & {
            "LlamaMLAForCausalLM",
            "MHA2MLALlamaForCausalLM",
            "MHA2MLAQwen2ForCausalLM",
        }:
            return hf_config
        return _orig_override(hf_config)

    vllm.config.SpeculativeConfig.hf_config_override = staticmethod(_patched_hf_config_override)




def _collect_vllm_spec_decode_metrics(llm, gamma: int, *, allow_zero: bool = False):
    """Read cumulative speculative decoding counters from vLLM V0 workers.

    vLLM 0.8.x stores acceptance counters inside the worker-side
    SpecDecodeWorker sampler, not on the public RequestOutput objects. The
    LLM.collective_rpc API lets us query the driver worker without patching the
    installed vLLM package. Return None when the active backend/version does
    not expose these counters.
    """

    def _worker_collect(worker):
        import torch

        def _as_int(value):
            if value is None:
                return None
            if isinstance(value, torch.Tensor):
                return int(value.detach().cpu().item())
            try:
                return int(value)
            except Exception:
                return None

        seen = set()
        stack = [("worker", worker)]
        while stack:
            path, obj = stack.pop()
            if obj is None:
                continue
            oid = id(obj)
            if oid in seen:
                continue
            seen.add(oid)
            sampler = getattr(obj, "spec_decode_sampler", None)
            if sampler is not None:
                accepted = _as_int(getattr(sampler, "num_accepted_tokens", None))
                draft = _as_int(getattr(sampler, "num_draft_tokens", None))
                emitted = _as_int(getattr(sampler, "num_emitted_tokens", None))
                if draft is not None:
                    return {
                        "path": path,
                        "accepted_tokens": accepted,
                        "draft_tokens": draft,
                        "emitted_tokens": emitted,
                    }
            for name in (
                "worker", "model_runner", "model_executor", "spec_decode_worker",
                "scorer_worker", "proposer_worker", "draft_worker", "target_worker",
                "base_worker", "worker_base",
            ):
                if hasattr(obj, name):
                    try:
                        child = getattr(obj, name)
                    except Exception:
                        continue
                    stack.append((f"{path}.{name}", child))
        return None

    try:
        results = llm.collective_rpc(_worker_collect, timeout=30)
    except Exception as exc:
        print(f"[vllm] Could not collect speculative counters: {exc}", flush=True)
        return None

    for item in results or []:
        if not item:
            continue
        draft = item.get("draft_tokens")
        accepted = item.get("accepted_tokens")
        if draft is not None and accepted is not None and (allow_zero or draft > 0):
            emitted = item.get("emitted_tokens")
            max_emitted = (draft // int(gamma)) * (int(gamma) + 1) if gamma else None
            return {
                "total_accepted": int(accepted),
                "total_proposed": int(draft),
                "total_emitted_by_spec_decode": int(emitted) if emitted is not None else None,
                "acceptance_rate": float(accepted) / float(draft) if draft else None,
                "system_efficiency": (float(emitted) / float(max_emitted))
                if emitted is not None and max_emitted else None,
                "metrics_path": item.get("path"),
            }
    return None


def _extract_acceptance(outputs):
    """Extract accepted/proposed counters when the vLLM version exposes them."""
    accepted = 0
    proposed = 0
    found = False
    metric_keys_acc = {
        "spec_decode_num_accepted_tokens",
        "num_accepted_tokens",
        "accepted_tokens",
    }
    metric_keys_prop = {
        "spec_decode_num_draft_tokens",
        "num_draft_tokens",
        "draft_tokens",
        "proposed_tokens",
    }

    for out in outputs:
        for item in getattr(out, "outputs", []) or []:
            metrics = getattr(item, "metrics", None)
            if not metrics:
                continue
            acc_val = None
            prop_val = None
            for k in metric_keys_acc:
                if k in metrics:
                    acc_val = metrics[k]
                    break
            for k in metric_keys_prop:
                if k in metrics:
                    prop_val = metrics[k]
                    break
            if acc_val is not None and prop_val is not None:
                accepted += int(acc_val)
                proposed += int(prop_val)
                found = True

    if not found or proposed <= 0:
        return None, None, None
    return accepted, proposed, accepted / proposed


def run_benchmark(
    target_model: str,
    draft_model: str,
    root_dir: str | None = None,
    num_prompts: int = 200,
    max_tokens: int = 128,
    gamma: int = 4,
    output_json: str | None = None,
    tensor_parallel_size: int = 1,
    max_model_len: int = 1536,
    gpu_memory_utilization: float = 0.85,
    enforce_eager: bool = False,
    max_num_seqs: int | None = None,
    max_num_batched_tokens: int | None = None,
    prompt_data_path: str | None = None,
    record_details: bool = False,
):
    _patch_vllm_for_transmla()
    from vllm import LLM, SamplingParams

    target_model = _resolve_model_path(target_model, root_dir)
    if not _python_h_available() and not enforce_eager:
        if _vllm_use_v1_enabled():
            raise RuntimeError(
                "Python.h not found at sysconfig include path. "
                "With VLLM_USE_V1=1 you need python3.12-dev, or set --enforce-eager, "
                "or set VLLM_USE_V1=0."
            )
        print(
            "[vllm] Python.h not found, but VLLM_USE_V1=0. Continue without eager.",
            flush=True,
        )
    _enable_torchdynamo_fallback_if_needed(enforce_eager)
    draft_model = _resolve_model_path(draft_model, root_dir)
    prompts = get_prompts(
        num_prompts,
        prompt_source="jsonl",
        prompt_data_path=prompt_data_path,
        root_dir=root_dir,
    )

    print(
        f"Loading target={target_model}, draft={draft_model} "
        f"(tp={tensor_parallel_size}, gamma={gamma})..."
    )
    llm_kwargs = dict(
        model=target_model,
        speculative_config={
            "model": draft_model,
            "num_speculative_tokens": int(gamma),
            "method": "draft_model",
        },
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=int(tensor_parallel_size),
        max_model_len=int(max_model_len),
        gpu_memory_utilization=float(gpu_memory_utilization),
        enforce_eager=bool(enforce_eager),
    )
    if max_num_seqs is not None:
        llm_kwargs["max_num_seqs"] = int(max_num_seqs)
    if max_num_batched_tokens is not None:
        llm_kwargs["max_num_batched_tokens"] = int(max_num_batched_tokens)
    llm = LLM(**llm_kwargs)

    sampling_params = SamplingParams(temperature=0.0, max_tokens=int(max_tokens))
    print(f"Generating {len(prompts)} prompts (max_tokens={max_tokens}, gamma={gamma})...")
    start = time.perf_counter()
    per_prompt = []
    if record_details:
        outputs = []
        for prompt_index, prompt in enumerate(prompts):
            before = _collect_vllm_spec_decode_metrics(llm, gamma, allow_zero=True)
            prompt_start = time.perf_counter()
            batch = llm.generate([prompt], sampling_params, use_tqdm=False)
            prompt_elapsed = time.perf_counter() - prompt_start
            outputs.extend(batch)
            after = _collect_vllm_spec_decode_metrics(llm, gamma, allow_zero=True)
            output = batch[0] if batch else None
            accepted = proposed = None
            if before is not None and after is not None:
                accepted = after["total_accepted"] - before["total_accepted"]
                proposed = after["total_proposed"] - before["total_proposed"]
            per_prompt.append(
                {
                    "prompt_index": prompt_index,
                    "prompt_tokens": len(getattr(output, "prompt_token_ids", []) or []),
                    "output_tokens": len(output.outputs[0].token_ids)
                    if output is not None and output.outputs
                    else 0,
                    "accepted": accepted,
                    "proposed": proposed,
                    "elapsed_sec": round(prompt_elapsed, 4),
                    "detail_source": "vllm_cumulative_counter_delta",
                }
            )
    else:
        outputs = llm.generate(prompts, sampling_params, use_tqdm=True)
    elapsed = time.perf_counter() - start

    total_output_tokens = sum(len(o.outputs[0].token_ids) for o in outputs if o.outputs)
    total_prompt_tokens = sum(len(getattr(o, "prompt_token_ids", []) or []) for o in outputs)
    total_tokens = total_prompt_tokens + total_output_tokens
    tokens_per_sec = total_tokens / elapsed if elapsed > 0 else 0.0
    output_tokens_per_sec = total_output_tokens / elapsed if elapsed > 0 else 0.0

    worker_metrics = _collect_vllm_spec_decode_metrics(llm, gamma)
    if worker_metrics is not None:
        total_accepted = worker_metrics["total_accepted"]
        total_proposed = worker_metrics["total_proposed"]
        acceptance_rate = worker_metrics["acceptance_rate"]
    else:
        total_accepted, total_proposed, acceptance_rate = _extract_acceptance(outputs)
    result = {
        "target_model": target_model,
        "draft_model": draft_model,
        "num_prompts": len(prompts),
        "total_prompt_tokens": int(total_prompt_tokens),
        "total_output_tokens": int(total_output_tokens),
        "total_accepted": int(total_accepted) if total_accepted is not None else None,
        "total_proposed": int(total_proposed) if total_proposed is not None else None,
        "elapsed_sec": round(elapsed, 2),
        "tokens_per_sec": round(tokens_per_sec, 2),
        "output_tokens_per_sec": round(output_tokens_per_sec, 2),
        "acceptance_rate": round(acceptance_rate, 4) if acceptance_rate is not None else None,
        "prompt_source": os.environ.get("BENCH_PROMPT_SOURCE"),
        "prompt_data_path": os.environ.get("BENCH_PROMPT_DATA_PATH"),
        "spec_decode_metrics": worker_metrics,
        "per_prompt": per_prompt if record_details else None,
        "detail_schema": "per_prompt_cumulative_counter_delta" if record_details else None,
        "backend": "vllm",
        "gamma": int(gamma),
        "tensor_parallel_size": int(tensor_parallel_size),
    }

    print("\n" + "=" * 50)
    print("Speculative Decoding Benchmark (vLLM)")
    print("=" * 50)
    print(f"  Target: {target_model}")
    print(f"  Draft:  {draft_model}")
    print(f"  Prompts: {len(prompts)}, Output tokens: {total_output_tokens}")
    print(f"  Elapsed: {elapsed:.2f}s")
    print(f"  Throughput: {tokens_per_sec:.2f} tokens/s (total)")
    print(f"  Output speed: {output_tokens_per_sec:.2f} output tokens/s")
    if acceptance_rate is not None:
        print(f"  Acceptance rate: {acceptance_rate:.1%} ({total_accepted}/{total_proposed})")
    else:
        print("  Acceptance rate: unavailable in current vLLM output (check runtime logs)")
    print("=" * 50)

    if output_json:
        import json

        output_path = Path(output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"Results saved to {output_json}")
    return result


def main():
    parser = argparse.ArgumentParser(description="vLLM speculative benchmark: speed + acceptance")
    parser.add_argument("--target", required=True)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--prompt-data-path", required=True)
    parser.add_argument("--num-prompts", type=int, default=200)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--gamma", type=int, default=4, help="num_speculative_tokens")
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--root", default=None, help="Project root for resolving relative model paths")
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=None,
        help="Multi-GPU TP (default: env TENSOR_PARALLEL_SIZE or 1)",
    )
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--gpu-memory-utilization", type=float, default=None)
    parser.add_argument("--enforce-eager", action="store_true", help="Disable cuda graph, save memory")
    parser.add_argument("--max-num-seqs", type=int, default=None)
    parser.add_argument("--max-num-batched-tokens", type=int, default=None)
    parser.add_argument(
        "--record-details",
        action="store_true",
        help="Write prompt-level speculative counter deltas.",
    )
    args = parser.parse_args()

    tp = args.tensor_parallel_size
    if tp is None:
        tp = int(os.environ.get("TENSOR_PARALLEL_SIZE", "1"))
    max_len = args.max_model_len or int(os.environ.get("VLLM_MAX_MODEL_LEN", "1536"))
    gpu_util = (
        args.gpu_memory_utilization
        if args.gpu_memory_utilization is not None
        else float(os.environ.get("VLLM_GPU_MEMORY_UTILIZATION", "0.85"))
    )
    max_num_seqs = (
        args.max_num_seqs
        if args.max_num_seqs is not None
        else (
            int(os.environ["VLLM_MAX_NUM_SEQS"])
            if "VLLM_MAX_NUM_SEQS" in os.environ and os.environ["VLLM_MAX_NUM_SEQS"].strip()
            else None
        )
    )
    max_num_batched_tokens = (
        args.max_num_batched_tokens
        if args.max_num_batched_tokens is not None
        else (
            int(os.environ["VLLM_MAX_NUM_BATCHED_TOKENS"])
            if "VLLM_MAX_NUM_BATCHED_TOKENS" in os.environ and os.environ["VLLM_MAX_NUM_BATCHED_TOKENS"].strip()
            else None
        )
    )
    root = args.root or _root

    run_benchmark(
        target_model=args.target,
        draft_model=args.draft,
        root_dir=root,
        num_prompts=args.num_prompts,
        max_tokens=args.max_tokens,
        gamma=args.gamma,
        output_json=args.output_json,
        tensor_parallel_size=tp,
        max_model_len=max_len,
        gpu_memory_utilization=gpu_util,
        enforce_eager=args.enforce_eager,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        prompt_data_path=args.prompt_data_path,
        record_details=args.record_details,
    )


if __name__ == "__main__":
    main()
