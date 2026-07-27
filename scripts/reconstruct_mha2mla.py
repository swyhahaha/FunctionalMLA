#!/usr/bin/env python3
"""Run matched Partial-RoPE or functional reconstruction for MHA2MLA.

Both objectives begin with the MHA2MLA paper's S2-norm Partial-RoPE and joint
SVD initialization. The Partial-RoPE objective matches a dense-K/V reference
after coordinate selection. Functional Reconstruction instead matches the
original MHA/GQA attention output, thereby covering coordinate selection and
low-rank KV conversion jointly. The data, optimizer budget, capacity, and
trainable projections remain identical.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transmla.mha2mla_llama import (
    MHA2MLA_LLAMA_FORMAT,
    MHA2MLALlamaAttention,
    load_mha2mla_llama,
)
from transmla.mha2mla_qwen import (
    MHA2MLAConfig,
    MHA2MLAQwen2Attention,
    load_mha2mla_qwen2,
    masks_from_qk_ranks,
)
from transmla.utils import get_attn_io_outputs, get_dataset, prepare_dataloader


class ExactKVProjection(nn.Module):
    """Dense K-content/V path used only for the Partial-RoPE reference."""

    def __init__(
        self,
        hidden_size: int,
        key_content_size: int,
        value_size: int,
        has_bias: bool,
    ) -> None:
        super().__init__()
        self.k_content_proj = nn.Linear(hidden_size, key_content_size, bias=has_bias)
        self.v_proj = nn.Linear(hidden_size, value_size, bias=has_bias)

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.k_content_proj(hidden_states), self.v_proj(hidden_states)


def copy_linear(target: nn.Linear, weight: torch.Tensor, bias: torch.Tensor | None) -> None:
    if tuple(target.weight.shape) != tuple(weight.shape):
        raise ValueError(f"Weight shape mismatch: {tuple(target.weight.shape)} != {tuple(weight.shape)}")
    target.weight.data.copy_(weight.to(device=target.weight.device, dtype=target.weight.dtype))
    if target.bias is not None:
        if bias is None:
            target.bias.data.zero_()
        else:
            if tuple(target.bias.shape) != tuple(bias.shape):
                raise ValueError(f"Bias shape mismatch: {tuple(target.bias.shape)} != {tuple(bias.shape)}")
            target.bias.data.copy_(bias.to(device=target.bias.device, dtype=target.bias.dtype))


def calibration_loader(tokenizer, samples: int, sequence_length: int, seed: int) -> list[dict]:
    dataset = get_dataset("alpaca")["train"]
    loader = list(
        prepare_dataloader(
            dataset=dataset,
            tokenizer=tokenizer,
            max_seqlen=sequence_length,
            batch_size=1,
            nsamples=samples,
            seed=seed,
        )
    )
    if len(loader) != samples:
        raise RuntimeError(f"Expected {samples} Alpaca calibration batches, got {len(loader)}")
    return loader


def load_student(checkpoint: Path):
    config = AutoConfig.from_pretrained(checkpoint, trust_remote_code=True)
    spec = getattr(config, "mha2mla", None)
    if not isinstance(spec, dict):
        raise ValueError(f"Checkpoint has no MHA2MLA metadata: {checkpoint}")
    if spec.get("format") == MHA2MLA_LLAMA_FORMAT:
        return load_mha2mla_llama(checkpoint, torch_dtype=torch.bfloat16, device="cuda")
    if getattr(config, "model_type", None) == "qwen2":
        return load_mha2mla_qwen2(checkpoint, torch_dtype=torch.bfloat16, device="cuda")
    raise ValueError(f"Unsupported MHA2MLA model type: {getattr(config, 'model_type', None)}")


def load_conversion(checkpoint: Path, source_config) -> tuple[MHA2MLAConfig, torch.Tensor, torch.Tensor]:
    checkpoint_config = AutoConfig.from_pretrained(checkpoint, trust_remote_code=True)
    spec = getattr(checkpoint_config, "mha2mla", None)
    if not isinstance(spec, dict):
        raise ValueError(f"Checkpoint has no MHA2MLA conversion metadata: {checkpoint}")
    ranks_path = checkpoint / "qk_2norm_ranks.pt"
    if not ranks_path.is_file():
        raise FileNotFoundError(f"Missing persisted 2-norm RoPE ranks: {ranks_path}")
    try:
        ranks = torch.load(ranks_path, map_location="cpu", weights_only=True)
    except TypeError:
        ranks = torch.load(ranks_path, map_location="cpu")
    if not isinstance(ranks, torch.Tensor):
        raise TypeError(f"Expected tensor ranks in {ranks_path}, got {type(ranks).__name__}")
    conversion = MHA2MLAConfig.from_dict(spec)
    q_masks, k_masks = masks_from_qk_ranks(source_config, conversion, ranks)
    return conversion, q_masks, k_masks


def make_partial_reference_attention(
    attention,
    config,
    layer_index: int,
    conversion: MHA2MLAConfig,
    q_mask: torch.Tensor,
    k_mask: torch.Tensor,
):
    """Retain Partial RoPE exactly while replacing MHA2MLA's SVD path by dense K/V."""

    attention_type = MHA2MLALlamaAttention if getattr(config, "model_type", None) == "llama" else MHA2MLAQwen2Attention
    q_indices = torch.where(q_mask.to(torch.bool))[0]
    k_indices = torch.where(k_mask.to(torch.bool))[0]
    reference = attention_type(config, layer_index, conversion, q_indices, k_indices)
    device = attention.q_proj.weight.device
    dtype = attention.q_proj.weight.dtype
    reference.to(device=device, dtype=dtype)

    q_weight = attention.q_proj.weight.detach()
    q_bias = attention.q_proj.bias.detach() if attention.q_proj.bias is not None else None
    k_weight = attention.k_proj.weight.detach()
    k_bias = attention.k_proj.bias.detach() if attention.k_proj.bias is not None else None
    v_weight = attention.v_proj.weight.detach()
    v_bias = attention.v_proj.bias.detach() if attention.v_proj.bias is not None else None
    o_bias = attention.o_proj.bias.detach() if attention.o_proj.bias is not None else None

    q_content_indices = torch.where(~q_mask.to(torch.bool))[0]
    q_reordered_indices = torch.cat((q_indices, q_content_indices))
    copy_linear(
        reference.q_proj,
        q_weight[q_reordered_indices],
        q_bias[q_reordered_indices] if q_bias is not None else None,
    )
    copy_linear(reference.o_proj, attention.o_proj.weight.detach(), o_bias)
    copy_linear(
        reference.k_r_proj,
        k_weight[k_indices],
        k_bias[k_indices] if k_bias is not None else None,
    )

    k_content_indices = torch.where(~k_mask.to(torch.bool))[0]
    exact_kv = ExactKVProjection(
        config.hidden_size,
        int(k_content_indices.numel()),
        int(v_weight.shape[0]),
        has_bias=k_bias is not None,
    ).to(device=device, dtype=dtype)
    copy_linear(
        exact_kv.k_content_proj,
        k_weight[k_content_indices],
        k_bias[k_content_indices] if k_bias is not None else None,
    )
    copy_linear(exact_kv.v_proj, v_weight, v_bias)
    reference.kv_proj = exact_kv
    reference.eval()
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
    return reference


def convert_to_partial_rope_reference(
    model,
    conversion: MHA2MLAConfig,
    q_masks: torch.Tensor,
    k_masks: torch.Tensor,
) -> None:
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        raise TypeError(f"Model has no decoder layer list: {type(model).__name__}")
    for layer_index, layer in enumerate(layers):
        layer.self_attn = make_partial_reference_attention(
            layer.self_attn,
            model.config,
            layer_index,
            conversion,
            q_masks[layer_index],
            k_masks[layer_index],
        )


def cache_reference_io(
    objective: str,
    checkpoint: Path,
    base_model: str,
    loader: list[dict],
):
    """Cache the matched Partial-side or original-attention reconstruction target."""

    if objective not in {"partial", "functional"}:
        raise ValueError(f"Unsupported reconstruction objective: {objective}")

    reference = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="eager",
    ).to("cuda")
    reference.config.use_cache = False
    reference.eval()
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
    if objective == "partial":
        conversion, q_masks, k_masks = load_conversion(checkpoint, reference.config)
        convert_to_partial_rope_reference(reference, conversion, q_masks, k_masks)
        description = "Caching Partial-RoPE dense-K/V attention I/O"
    else:
        description = "Caching original MHA/GQA attention I/O"
    references = get_attn_io_outputs(reference, loader, message=description)
    del reference
    gc.collect()
    torch.cuda.empty_cache()
    return references


def additive_padding_mask(mask: torch.Tensor, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    mask = mask.to(device=device, non_blocking=True)
    if mask.ndim != 2:
        raise ValueError(f"Expected [batch, sequence] attention mask, got {tuple(mask.shape)}")
    batch_size, sequence_length = mask.shape
    additive = torch.zeros(batch_size, 1, 1, sequence_length, device=device, dtype=dtype)
    additive.masked_fill_(mask[:, None, None, :] == 0, torch.finfo(dtype).min)
    return additive


def trainable_attention_parameters(attention) -> list[torch.nn.Parameter]:
    """Match TransMLA reconstruction: tune conversion projections, not output projection."""

    parameters: list[torch.nn.Parameter] = []
    for name in ("q_proj", "k_r_proj", "kv_proj"):
        module = getattr(attention, name, None)
        if module is None:
            continue
        for parameter in module.parameters():
            parameter.requires_grad_(True)
            parameters.append(parameter)
    if not parameters:
        raise RuntimeError(f"No MHA2MLA conversion parameters found in {type(attention).__name__}")
    return parameters


def train_layerwise_reconstruction(student, references, steps: int, learning_rate: float) -> tuple[int, list[dict]]:
    ref_inputs, ref_outputs, ref_positions, ref_masks = references
    layers = getattr(getattr(student, "model", None), "layers", None)
    if layers is None:
        raise TypeError(f"Student has no decoder layer list: {type(student).__name__}")
    if not (len(ref_positions) == len(ref_masks) and ref_positions):
        raise RuntimeError("Incomplete cached position embeddings or masks")
    for parameter in student.parameters():
        parameter.requires_grad_(False)

    history: list[dict] = []
    total_trainable = 0
    for layer_index, layer in enumerate(layers):
        if layer_index not in ref_inputs or layer_index not in ref_outputs:
            raise RuntimeError(f"Missing cached reference I/O for layer {layer_index}")
        inputs = ref_inputs[layer_index]
        targets = ref_outputs[layer_index]
        if not (len(inputs) == len(targets) == len(ref_positions) == len(ref_masks)):
            raise RuntimeError(f"Reference batch count mismatch at layer {layer_index}")
        attention = layer.self_attn
        parameters = trainable_attention_parameters(attention)
        total_trainable += sum(parameter.numel() for parameter in parameters)
        optimizer = torch.optim.AdamW(parameters, lr=learning_rate, betas=(0.9, 0.999), weight_decay=0.0)
        started = time.perf_counter()
        layer_history: list[dict] = []
        for step in range(1, steps + 1):
            batch_index = (step - 1) % len(inputs)
            device = parameters[0].device
            dtype = parameters[0].dtype
            hidden_states = inputs[batch_index].to(device=device, dtype=dtype, non_blocking=True)
            target = targets[batch_index].to(device=device, dtype=dtype, non_blocking=True)
            cos, sin = ref_positions[batch_index]
            position_embeddings = (
                cos.to(device=device, dtype=dtype, non_blocking=True),
                sin.to(device=device, dtype=dtype, non_blocking=True),
            )
            mask = ref_masks[batch_index]
            attention.train()
            optimizer.zero_grad(set_to_none=True)
            predicted = attention(
                hidden_states,
                attention_mask=additive_padding_mask(mask, dtype, device),
                position_embeddings=position_embeddings,
                use_cache=False,
            )[0]
            valid = mask.to(device=device, dtype=dtype, non_blocking=True)[:, :, None]
            diff = (predicted - target) * valid
            denominator = valid.sum().clamp(min=1.0) * predicted.size(-1)
            loss = diff.float().pow(2).sum() / denominator
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            attention.eval()
            if step == 1 or step % 10 == 0 or step == steps:
                layer_history.append(
                    {
                        "step": step,
                        "loss": float(loss.detach()),
                        "elapsed_sec": round(time.perf_counter() - started, 2),
                    }
                )
        history.append({"layer": layer_index, "records": layer_history})
        print(json.dumps({"layer": layer_index, "final_loss": layer_history[-1]["loss"]}), flush=True)
    return total_trainable, history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--objective",
        choices=("partial", "functional"),
        required=True,
        help="Reference function used for layer-wise attention-output reconstruction.",
    )
    parser.add_argument("--steps", type=int, default=300, help="Reconstruction steps per attention layer")
    parser.add_argument("--calibration-samples", type=int, required=True)
    parser.add_argument("--sequence-length", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty checkpoint: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    loader = calibration_loader(tokenizer, args.calibration_samples, args.sequence_length, args.seed)
    references = cache_reference_io(args.objective, args.checkpoint, args.base_model, loader)
    student = load_student(args.checkpoint)
    student.config.use_cache = False
    student.eval()
    trainable, history = train_layerwise_reconstruction(student, references, args.steps, args.learning_rate)

    spec = dict(getattr(student.config, "mha2mla", {}))
    target_kind = (
        "partial_rope_dense_kv_attention_io"
        if args.objective == "partial"
        else "original_gqa_attention_io"
    )
    spec["training"] = {
        "method": (
            "partial_rope_reconstruction"
            if args.objective == "partial"
            else "functional_reconstruction"
        ),
        "objective": target_kind,
        "loss": "masked_layer_attention_output_mse",
        "reference_input": "cached_same_layer_attention_input",
        "reference_target": target_kind,
        "calibration_dataset": "tatsu-lab/alpaca/train",
        "calibration_samples": args.calibration_samples,
        "sequence_length": args.sequence_length,
        "steps_per_layer": args.steps,
        "learning_rate": args.learning_rate,
        "optimizer": "AdamW(beta1=0.9,beta2=0.999,weight_decay=0.0)",
        "trainable_modules": ["q_proj", "k_r_proj", "kv_proj"],
        "protocol_alignment": "matched_layerwise_reconstruction_v1",
    }
    student.config.mha2mla = spec
    student.save_pretrained(args.output, safe_serialization=True)
    tokenizer.save_pretrained(args.output)
    (args.output / "mha2mla_run_metadata.json").write_text(
        json.dumps(
            {
                "method": (
                    "partial_rope_reconstruction"
                    if args.objective == "partial"
                    else "functional_reconstruction"
                ),
                "objective": target_kind,
                "trainable_parameters_across_layers": trainable,
                "loss_history": history,
                "protocol_alignment": "matched_layerwise_reconstruction_v1",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": "complete", "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
