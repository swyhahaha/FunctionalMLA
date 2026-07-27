"""vLLM TP=1 reconstructed-KV model for MHA2MLA Llama checkpoints."""

from __future__ import annotations

from typing import Iterable, Optional, Set, Tuple

import torch
from torch import nn

from vllm import ModelRegistry
from vllm.attention import Attention
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models.llama import LlamaForCausalLM, LlamaMLP
from vllm.model_executor.models.utils import is_pp_missing_parameter

from .mha2mla_rope import IndexedPartialRoPE


class JointKVProjection(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        rank: int,
        key_content_size: int,
        value_size: int,
        bias: bool,
    ) -> None:
        super().__init__()
        self.down_kv = nn.Linear(hidden_size, rank, bias=False)
        self.up_k = nn.Linear(rank, key_content_size, bias=bias)
        self.up_v = nn.Linear(rank, value_size, bias=bias)


class MHA2MLALlamaAttention(nn.Module):
    def __init__(
        self,
        config,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        rope_theta: float,
        rope_scaling,
        max_position_embeddings: int,
        quant_config: Optional[QuantizationConfig],
        bias: bool,
        bias_o_proj: bool,
        cache_config: Optional[CacheConfig],
        prefix: str,
    ) -> None:
        super().__init__()
        if get_tensor_model_parallel_world_size() != 1:
            raise ValueError("MHA2MLA vLLM reconstructed-KV path is fixed to TP=1")
        spec = getattr(config, "mha2mla", None)
        if not isinstance(spec, dict):
            raise ValueError("Missing mha2mla checkpoint metadata")
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(
            getattr(config, "head_dim", hidden_size // self.num_heads)
        )
        self.rope_dim = int(spec["rope_dim"])
        if self.rope_dim <= 0 or self.rope_dim > self.head_dim:
            raise ValueError(f"Invalid rope_dim={self.rope_dim}")
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        key_content_size = self.num_kv_heads * (self.head_dim - self.rope_dim)
        latent_rank = int(spec["low_rank_per_kv_head"]) * self.num_kv_heads
        self.scaling = self.head_dim**-0.5
        self.q_proj = nn.Linear(hidden_size, self.q_size, bias=bias)
        self.k_r_proj = nn.Linear(
            hidden_size,
            self.num_kv_heads * self.rope_dim,
            bias=bias,
        )
        self.kv_proj = JointKVProjection(
            hidden_size,
            latent_rank,
            key_content_size,
            self.kv_size,
            bias,
        )
        self.o_proj = RowParallelLinear(
            input_size=self.q_size,
            output_size=hidden_size,
            bias=bias_o_proj,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.partial_rope = IndexedPartialRoPE(
            config,
            num_query_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            rope_dim=self.rope_dim,
        )
        self.register_buffer(
            "mha2mla_q_rope_indices",
            torch.zeros(self.num_heads * self.rope_dim, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "mha2mla_k_rope_indices",
            torch.zeros(self.num_kv_heads * self.rope_dim, dtype=torch.long),
            persistent=True,
        )
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        token_count = hidden_states.shape[0]
        q_raw = self.q_proj(hidden_states)
        q_rope = q_raw[:, : self.num_heads * self.rope_dim].view(
            token_count, self.num_heads, self.rope_dim
        )
        q_content = q_raw[:, self.num_heads * self.rope_dim :].view(
            token_count, self.num_heads, self.head_dim - self.rope_dim
        )
        q = torch.cat((q_rope, q_content), dim=-1).reshape(token_count, -1)
        latent = self.kv_proj.down_kv(hidden_states)
        k_rope = self.k_r_proj(hidden_states).view(
            token_count, self.num_kv_heads, self.rope_dim
        )
        k_content = self.kv_proj.up_k(latent).view(
            token_count,
            self.num_kv_heads,
            self.head_dim - self.rope_dim,
        )
        k = torch.cat((k_rope, k_content), dim=-1).reshape(token_count, -1)
        v = self.kv_proj.up_v(latent)
        q, k = self.partial_rope(
            positions,
            q,
            k,
            self.mha2mla_q_rope_indices,
            self.mha2mla_k_rope_indices,
        )
        output = self.attn(q, k, v)
        output, _ = self.o_proj(output)
        return output


class MHA2MLALlamaDecoderLayer(nn.Module):
    def __init__(
        self,
        config,
        cache_config: Optional[CacheConfig] = None,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        # Do not construct LlamaDecoderLayer first: it registers a standard
        # Attention with the same vLLM prefix before we install MHA2MLA.
        super().__init__()
        self.hidden_size = config.hidden_size
        rope_theta = getattr(config, "rope_theta", 10000)
        rope_scaling = getattr(config, "rope_scaling", None)
        if rope_scaling is not None and getattr(
            config, "original_max_position_embeddings", None
        ):
            rope_scaling["original_max_position_embeddings"] = (
                config.original_max_position_embeddings
            )
        max_position_embeddings = getattr(config, "max_position_embeddings", 8192)
        attention_bias = getattr(config, "attention_bias", False) or getattr(
            config, "bias", False
        )
        bias_o_proj = attention_bias
        if hasattr(config, "qkv_bias"):
            attention_bias = config.qkv_bias
        self.self_attn = MHA2MLALlamaAttention(
            config=config,
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=getattr(
                config, "num_key_value_heads", config.num_attention_heads
            ),
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            max_position_embeddings=max_position_embeddings,
            quant_config=quant_config,
            bias=attention_bias,
            bias_o_proj=bias_o_proj,
            cache_config=cache_config,
            prefix=f"{prefix}.self_attn",
        )
        self.mlp = LlamaMLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            bias=getattr(config, "mlp_bias", False),
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual

class MHA2MLALlamaForCausalLM(LlamaForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(
            vllm_config=vllm_config,
            prefix=prefix,
            layer_type=MHA2MLALlamaDecoderLayer,
        )

    def load_weights(
        self, weights: Iterable[Tuple[str, torch.Tensor]]
    ) -> Set[str]:
        stacked_params_mapping = (
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
        )
        params_dict = dict(self.named_parameters())
        buffers_dict = dict(self.named_buffers())
        loaded_params: Set[str] = set()
        for name, loaded_weight in weights:
            if "rotary_emb." in name:
                continue
            buffer = buffers_dict.get(name)
            if buffer is not None:
                buffer.copy_(loaded_weight.to(device=buffer.device, dtype=buffer.dtype))
                loaded_params.add(name)
                continue
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                if name.endswith(".bias") and name not in params_dict:
                    continue
                if is_pp_missing_parameter(name, self):
                    continue
                parameter = params_dict[name]
                parameter.weight_loader(parameter, loaded_weight, shard_id)
                break
            else:
                if name.endswith(".bias") and name not in params_dict:
                    continue
                if is_pp_missing_parameter(name, self):
                    continue
                parameter = params_dict.get(name)
                if parameter is None:
                    raise KeyError(f"Unexpected MHA2MLA checkpoint weight: {name}")
                weight_loader = getattr(parameter, "weight_loader", default_weight_loader)
                weight_loader(parameter, loaded_weight)
            loaded_params.add(name)
        if (
            getattr(self.config, "tie_word_embeddings", False)
            and "model.embed_tokens.weight" in loaded_params
            and "lm_head.weight" in params_dict
        ):
            loaded_params.add("lm_head.weight")
        return loaded_params


ModelRegistry.register_model("MHA2MLALlamaForCausalLM", MHA2MLALlamaForCausalLM)
