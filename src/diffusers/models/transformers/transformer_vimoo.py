# Copyright 2025 The Hunyuan Team and The HuggingFace Team. All rights reserved.
# Copyright 2026 Vimoo authors and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...configuration_utils import ConfigMixin, register_to_config
from ...loaders import PeftAdapterMixin
from ...utils import apply_lora_scale, logging
from ..attention import AttentionMixin, AttentionModuleMixin, FeedForward
from ..attention_dispatch import dispatch_attention_fn
from ..cache_utils import CacheMixin
from ..embeddings import PixArtAlphaTextProjection, Timesteps, apply_rotary_emb
from ..modeling_outputs import Transformer2DModelOutput
from ..modeling_utils import ModelMixin, get_parameter_dtype


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


# Copied from diffusers.models.transformers.transformer_flux._get_projections with FluxAttention->VimooAttention
def _get_projections(attn: "VimooAttention", hidden_states, encoder_hidden_states=None):
    query = attn.to_q(hidden_states)
    key = attn.to_k(hidden_states)
    value = attn.to_v(hidden_states)

    encoder_query = encoder_key = encoder_value = None
    if encoder_hidden_states is not None and attn.added_kv_proj_dim is not None:
        encoder_query = attn.add_q_proj(encoder_hidden_states)
        encoder_key = attn.add_k_proj(encoder_hidden_states)
        encoder_value = attn.add_v_proj(encoder_hidden_states)

    return query, key, value, encoder_query, encoder_key, encoder_value


# Copied from diffusers.models.transformers.transformer_flux._get_fused_projections with FluxAttention->VimooAttention
def _get_fused_projections(attn: "VimooAttention", hidden_states, encoder_hidden_states=None):
    query, key, value = attn.to_qkv(hidden_states).chunk(3, dim=-1)

    encoder_query = encoder_key = encoder_value = (None,)
    if encoder_hidden_states is not None and hasattr(attn, "to_added_qkv"):
        encoder_query, encoder_key, encoder_value = attn.to_added_qkv(encoder_hidden_states).chunk(3, dim=-1)

    return query, key, value, encoder_query, encoder_key, encoder_value


# Copied from diffusers.models.transformers.transformer_flux._get_qkv_projections with FluxAttention->VimooAttention
def _get_qkv_projections(attn: "VimooAttention", hidden_states, encoder_hidden_states=None):
    if attn.fused_projections:
        return _get_fused_projections(attn, hidden_states, encoder_hidden_states)
    return _get_projections(attn, hidden_states, encoder_hidden_states)


class VimooAttnProcessor:
    r"""
    Joint attention processor for Vimoo. Video and condition tokens have their own projections and query/key norms and
    attend to each other in a single attention call. Only the video tokens are rotated.
    """

    _attention_backend = None
    _parallel_config = None

    def __call__(
        self,
        attn: "VimooAttention",
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query, key, value, encoder_query, encoder_key, encoder_value = _get_qkv_projections(
            attn, hidden_states, encoder_hidden_states
        )

        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))

        query, key = attn.norm_qk(query, key)
        query = apply_rotary_emb(query.type_as(value), image_rotary_emb, sequence_dim=1)
        key = apply_rotary_emb(key.type_as(value), image_rotary_emb, sequence_dim=1)

        encoder_query = encoder_query.unflatten(-1, (attn.heads, -1))
        encoder_key = encoder_key.unflatten(-1, (attn.heads, -1))
        encoder_value = encoder_value.unflatten(-1, (attn.heads, -1))

        encoder_query, encoder_key = attn.norm_added_qk(encoder_query, encoder_key)

        query = torch.cat([query, encoder_query.type_as(encoder_value)], dim=1)
        key = torch.cat([key, encoder_key.type_as(encoder_value)], dim=1)
        value = torch.cat([value, encoder_value], dim=1)

        hidden_states = dispatch_attention_fn(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        )
        hidden_states = hidden_states.flatten(2, 3).type_as(query)

        hidden_states, encoder_hidden_states = hidden_states.split_with_sizes(
            [hidden_states.shape[1] - encoder_hidden_states.shape[1], encoder_hidden_states.shape[1]], dim=1
        )
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        encoder_hidden_states = attn.to_add_out(encoder_hidden_states)
        return hidden_states, encoder_hidden_states


class VimooQKNorm(nn.Module):
    r"""RMS norm of the queries and the keys of one stream, each with its own learned scale."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.query_weight = nn.Parameter(torch.ones(dim))
        self.key_weight = nn.Parameter(torch.ones(dim))

    def _norm(self, hidden_states: torch.Tensor) -> torch.Tensor:
        norm_hidden_states = hidden_states.float()
        norm_hidden_states = norm_hidden_states * torch.rsqrt(
            norm_hidden_states.pow(2).mean(-1, keepdim=True) + self.eps
        )
        return norm_hidden_states.type_as(hidden_states)

    def forward(self, query: torch.Tensor, key: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._norm(query) * self.query_weight, self._norm(key) * self.key_weight


class VimooAttention(nn.Module, AttentionModuleMixin):
    _default_processor_cls = VimooAttnProcessor
    _available_processors = [VimooAttnProcessor]

    def __init__(self, dim: int, heads: int, dim_head: int, eps: float = 1e-6, processor=None):
        super().__init__()
        self.heads = heads
        self.inner_dim = heads * dim_head
        self.use_bias = True
        self.added_kv_proj_dim = dim
        self.added_proj_bias = True

        self.to_q = nn.Linear(dim, self.inner_dim)
        self.to_k = nn.Linear(dim, self.inner_dim)
        self.to_v = nn.Linear(dim, self.inner_dim)
        self.norm_qk = VimooQKNorm(dim_head, eps=eps)
        self.to_out = nn.ModuleList([nn.Linear(self.inner_dim, dim), nn.Dropout(0.0)])

        self.add_q_proj = nn.Linear(dim, self.inner_dim)
        self.add_k_proj = nn.Linear(dim, self.inner_dim)
        self.add_v_proj = nn.Linear(dim, self.inner_dim)
        self.norm_added_qk = VimooQKNorm(dim_head, eps=eps)
        self.to_add_out = nn.Linear(self.inner_dim, dim)

        if processor is None:
            processor = self._default_processor_cls()
        self.set_processor(processor)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.processor(self, hidden_states, encoder_hidden_states, image_rotary_emb, attention_mask)


class VimooTokenRefinerAttnProcessor:
    r"""Self-attention processor of the Vimoo token refiner, whose query, key and value share one projection."""

    _attention_backend = None
    _parallel_config = None

    def __call__(
        self,
        attn: "VimooTokenRefinerAttention",
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        query, key, value = attn.to_qkv(hidden_states).unflatten(-1, (3, attn.heads, -1)).unbind(2)

        hidden_states = dispatch_attention_fn(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        )
        hidden_states = hidden_states.flatten(2, 3).type_as(query)
        return attn.to_out(hidden_states)


class VimooTokenRefinerAttention(nn.Module, AttentionModuleMixin):
    _default_processor_cls = VimooTokenRefinerAttnProcessor
    _available_processors = [VimooTokenRefinerAttnProcessor]
    _supports_qkv_fusion = False

    def __init__(self, dim: int, heads: int, processor=None):
        super().__init__()
        self.heads = heads

        self.to_qkv = nn.Linear(dim, dim * 3)
        self.to_out = nn.Linear(dim, dim)

        if processor is None:
            processor = self._default_processor_cls()
        self.set_processor(processor)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.processor(self, hidden_states, attention_mask)


# Copied from diffusers.models.transformers.transformer_hunyuan_video15.HunyuanVideo15PatchEmbed with HunyuanVideo15->Vimoo
class VimooPatchEmbed(nn.Module):
    def __init__(
        self,
        patch_size: int | tuple[int, int, int] = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
    ) -> None:
        super().__init__()

        patch_size = (patch_size, patch_size, patch_size) if isinstance(patch_size, int) else patch_size
        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.proj(hidden_states)
        hidden_states = hidden_states.flatten(2).transpose(1, 2)  # BCFHW -> BNC
        return hidden_states


class VimooHiddenMergePatchEmbed(nn.Module):
    r"""
    Patch embedding that first projects every latent position to the hidden size, and then merges the positions of a
    spatial patch into one token with a linear layer.
    """

    def __init__(self, patch_size: tuple[int, int, int], in_chans: int, embed_dim: int) -> None:
        super().__init__()

        self.patch_size = patch_size
        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=1)
        self.patch_merge = nn.Linear(patch_size[1] * patch_size[2] * embed_dim, embed_dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        _, p_h, p_w = self.patch_size
        hidden_states = self.proj(hidden_states)
        # BCFHW -> BN(p_h * p_w * C): the positions of a patch in row-major order, each with its channels.
        hidden_states = hidden_states.unfold(3, p_h, p_h).unfold(4, p_w, p_w)
        hidden_states = hidden_states.movedim(1, -1).flatten(4).flatten(1, 3)
        return self.patch_merge(hidden_states)


class VimooImageProjection(nn.Module):
    def __init__(self, in_channels: int, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.norm_in = nn.LayerNorm(in_channels, eps=eps)
        self.linear_1 = nn.Linear(in_channels, in_channels)
        self.act_fn = nn.GELU()
        self.linear_2 = nn.Linear(in_channels, hidden_size)
        self.norm_out = nn.LayerNorm(hidden_size, eps=eps)

    def forward(self, image_embeds: torch.Tensor) -> torch.Tensor:
        hidden_states = self.norm_in(image_embeds)
        hidden_states = self.linear_1(hidden_states)
        hidden_states = self.act_fn(hidden_states)
        hidden_states = self.linear_2(hidden_states)
        hidden_states = self.norm_out(hidden_states)
        return hidden_states


class VimooByT5TextProjection(nn.Module):
    def __init__(self, in_features: int, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.layernorm = nn.LayerNorm(in_features, eps=eps)
        self.fc1 = nn.Linear(in_features, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size)
        self.act_fn = nn.GELU()

    def forward(self, encoder_hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.layernorm(encoder_hidden_states)
        hidden_states = self.fc1(hidden_states)
        hidden_states = self.act_fn(hidden_states)
        hidden_states = self.fc2(hidden_states)
        hidden_states = self.act_fn(hidden_states)
        hidden_states = self.fc3(hidden_states)
        return hidden_states


class VimooTimestepEmbedding(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.mlp = nn.Sequential(nn.Linear(256, embedding_dim), nn.SiLU(), nn.Linear(embedding_dim, embedding_dim))

    def forward(self, timestep: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return self.mlp(self.time_proj(timestep).to(dtype))


class VimooRotaryPosEmbed(nn.Module):
    r"""
    Rotary embedding over the `(t, h, w)` axes of the video tokens. The spatial frequencies are interpolated for
    resolutions above the reference area ([YaRN](https://huggingface.co/papers/2309.00071)), and the frame positions
    are rescaled to the reference frame rate.

    `temporal_interpolation_mode` selects how the frame positions are rescaled: `"multiply_reciprocal"` multiplies them
    by `temporal_ref_fps / fps` and `"divide"` divides them by `fps / temporal_ref_fps`. The two only differ in float
    rounding, a checkpoint keeps the one it was trained with.
    """

    def __init__(
        self,
        patch_size: tuple[int, int, int],
        rope_dim: tuple[int, int, int],
        theta: float,
        spatial_ref_area: float,
        temporal_ref_fps: float,
        temporal_interpolation_mode: str = "multiply_reciprocal",
    ) -> None:
        super().__init__()

        self.patch_size = patch_size
        self.rope_dim = rope_dim
        self.theta = theta
        self.spatial_ref_area = spatial_ref_area
        self.temporal_ref_fps = temporal_ref_fps
        self.temporal_interpolation_mode = temporal_interpolation_mode

    def forward(self, hidden_states: torch.Tensor, fps: float) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, num_frames, height, width = hidden_states.shape
        device = hidden_states.device
        spatial_scale = max(1.0, math.sqrt(height * width / self.spatial_ref_area))
        if fps <= 0:
            raise ValueError(f"`fps` must be positive, got {fps}.")
        temporal_scale = self.temporal_ref_fps / fps

        axes_grids = []
        for size, patch_size in zip((num_frames, height, width), self.patch_size):
            grid = torch.arange(0, size, patch_size, device=device, dtype=torch.float32)
            axes_grids.append(grid)
        if self.temporal_interpolation_mode == "divide":
            axes_grids[0] = axes_grids[0] / (fps / self.temporal_ref_fps)
        else:
            axes_grids[0] = axes_grids[0] * temporal_scale
        grid = torch.stack(torch.meshgrid(*axes_grids, indexing="ij"), dim=0)  # [3, T, H, W]

        freqs_cos, freqs_sin = [], []
        for i, dim in enumerate(self.rope_dim):
            freqs = 1.0 / (self.theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
            if i > 0:
                # The lowest quarter of the spatial frequency pairs is kept, the highest quarter is fully rescaled.
                ramp = torch.linspace(0.0, 1.0, dim // 2, device=device, dtype=torch.float32)
                ramp = ((ramp - 0.25) / 0.5).clamp(0.0, 1.0)
                freqs = freqs / (1.0 + (spatial_scale - 1.0) * ramp)
            angles = torch.outer(grid[i].reshape(-1), freqs)
            freqs_cos.append(angles.cos().repeat_interleave(2, dim=1))
            freqs_sin.append(angles.sin().repeat_interleave(2, dim=1))

        freqs_cos = torch.cat(freqs_cos, dim=1)  # (T * H * W, D)
        freqs_sin = torch.cat(freqs_sin, dim=1)  # (T * H * W, D)
        return freqs_cos, freqs_sin


class VimooIndividualTokenRefinerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()

        self.norm1 = nn.LayerNorm(dim, elementwise_affine=True, eps=1e-6)
        self.attn = VimooTokenRefinerAttention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=True, eps=1e-6)
        self.mlp = FeedForward(dim, inner_dim=int(dim * mlp_ratio), activation_fn="linear-silu")
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        gate_msa, gate_mlp = self.adaLN_modulation(temb).chunk(2, dim=1)

        attn_output = self.attn(self.norm1(hidden_states), attention_mask=attention_mask)
        hidden_states = hidden_states + attn_output * gate_msa.unsqueeze(1)

        ff_output = self.mlp(self.norm2(hidden_states))
        hidden_states = hidden_states + ff_output * gate_mlp.unsqueeze(1)
        return hidden_states


class VimooIndividualTokenRefiner(nn.Module):
    def __init__(self, dim: int, heads: int, num_layers: int) -> None:
        super().__init__()

        self.blocks = nn.ModuleList([VimooIndividualTokenRefinerBlock(dim, heads) for _ in range(num_layers)])

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attention_mask is not None:
            attention_mask = attention_mask[:, None, None, :]
        for block in self.blocks:
            hidden_states = block(hidden_states, temb, attention_mask)
        return hidden_states


class VimooTokenRefiner(nn.Module):
    def __init__(self, in_channels: int, dim: int, heads: int, num_layers: int = 2) -> None:
        super().__init__()

        self.input_embedder = nn.Linear(in_channels, dim)
        self.t_embedder = VimooTimestepEmbedding(dim)
        self.c_embedder = PixArtAlphaTextProjection(in_channels, dim, act_fn="silu")
        self.individual_token_refiner = VimooIndividualTokenRefiner(dim, heads, num_layers)

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attention_mask is None:
            pooled_projections = hidden_states.mean(dim=1)
        else:
            mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
            pooled_projections = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)

        temb = self.t_embedder(timestep, dtype=hidden_states.dtype) + self.c_embedder(pooled_projections)
        hidden_states = self.input_embedder(hidden_states)
        hidden_states = self.individual_token_refiner(hidden_states, temb, attention_mask)
        return hidden_states


def _right_pad_tokens(tokens: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Varlen kernels that accept sequence lengths require valid keys to form a prefix.
    order = mask.int().argsort(dim=1, descending=True, stable=True)
    return tokens.gather(1, order.unsqueeze(-1).expand_as(tokens)), mask.gather(1, order)


class VimooConditionEmbedding(nn.Module):
    r"""
    Embeds the timestep and builds the condition sequence of the joint attention: the projected image tokens (only for
    image-to-video), the projected glyph tokens and the refined text tokens.
    """

    def __init__(
        self,
        hidden_size: int,
        heads_num: int,
        text_states_dim: int,
        byt5_states_dim: int,
        vision_states_dim: int,
        block_modulation_rank: int,
        projection_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()

        self.time_in = VimooTimestepEmbedding(hidden_size)
        self.block_projection = nn.Linear(hidden_size, block_modulation_rank)

        self.txt_in = VimooTokenRefiner(text_states_dim, hidden_size, heads_num)
        self.byt5_in = VimooByT5TextProjection(byt5_states_dim, hidden_size, eps=projection_norm_eps)
        self.vision_in = VimooImageProjection(vision_states_dim, hidden_size, eps=projection_norm_eps)
        self.cond_type_embedding = nn.Embedding(3, hidden_size)

    def embed_timestep(self, timestep: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # `time_in` and `block_projection` are kept in float32, see `_keep_in_fp32_modules`.
        temb = self.time_in(timestep, dtype=get_parameter_dtype(self.time_in.mlp[0]))
        block_temb = self.block_projection(F.silu(temb))
        return temb, block_temb

    def forward(
        self,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor | None = None,
        encoder_hidden_states_2: torch.Tensor | None = None,
        encoder_attention_mask_2: torch.Tensor | None = None,
        image_embeds: torch.Tensor | None = None,
        vision_attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        temb, block_temb = self.embed_timestep(timestep)

        # Type embeddings: 0 for the text tokens, 1 for the glyph tokens and 2 for the image tokens.
        cond_type_embeds = self.cond_type_embedding(torch.arange(3, device=encoder_hidden_states.device))

        hidden_states, attention_masks = [], []
        if image_embeds is not None:
            hidden_states.append(self.vision_in(image_embeds) + cond_type_embeds[2])
            attention_masks.append(vision_attention_mask)
        if encoder_hidden_states_2 is not None:
            hidden_states.append(self.byt5_in(encoder_hidden_states_2) + cond_type_embeds[1])
            attention_masks.append(encoder_attention_mask_2)
        if encoder_attention_mask is not None:
            encoder_hidden_states, encoder_attention_mask = _right_pad_tokens(
                encoder_hidden_states, encoder_attention_mask
            )
        encoder_hidden_states = self.txt_in(encoder_hidden_states, timestep, encoder_attention_mask)
        hidden_states.append(encoder_hidden_states + cond_type_embeds[0])
        attention_masks.append(encoder_attention_mask)

        # The condition tokens only need a mask when one of the image, glyph or text sequences is padded.
        attention_mask = None
        if any(mask is not None for mask in attention_masks):
            attention_mask = torch.cat(
                [
                    tokens.new_ones(tokens.shape[:2], dtype=torch.bool) if mask is None else mask
                    for tokens, mask in zip(hidden_states, attention_masks)
                ],
                dim=1,
            )

        hidden_states = torch.cat(hidden_states, dim=1)
        # The text tokens are right-padded above, so only padding in a sequence before them breaks the prefix.
        if any(mask is not None for mask in attention_masks[:-1]):
            hidden_states, attention_mask = _right_pad_tokens(hidden_states, attention_mask)
        return temb, block_temb, hidden_states, attention_mask


class VimooModulation(nn.Module):
    r"""
    Expands the shared low-rank timestep projection into the shift, scale and gate values of one stream of a block.
    """

    def __init__(self, dim: int, rank: int):
        super().__init__()
        self.linear = nn.Linear(rank, 6 * dim, bias=False)
        self.compact_bias = nn.Parameter(torch.zeros(6 * dim))

    def forward(self, temb: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        # The expansion runs in the dtype of the tokens. Its bias is kept in float32 (see `_keep_in_fp32_modules`) and
        # added before the result is rounded back.
        modulation = self.linear(temb.type_as(hidden_states)).float() + self.compact_bias
        return modulation.type_as(hidden_states)


class VimooTransformerBlock(nn.Module):
    r"""
    Joint-attention block. Video and condition tokens attend to each other in a single attention call, but each stream
    has its own timestep modulation, attention projections and feed-forward network.
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        mlp_ratio: float,
        modulation_rank: int,
        eps: float = 1e-6,
        activation_fn: str = "gelu-approximate",
    ):
        super().__init__()

        self.img_mod = VimooModulation(dim, modulation_rank)
        self.img_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.attn = VimooAttention(dim, heads=heads, dim_head=dim // heads, eps=eps)
        self.img_norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.img_mlp = FeedForward(dim, inner_dim=int(dim * mlp_ratio), activation_fn=activation_fn)

        self.txt_mod = VimooModulation(dim, modulation_rank)
        self.txt_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.txt_norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.txt_mlp = FeedForward(dim, inner_dim=int(dim * mlp_ratio), activation_fn=activation_fn)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        image_rotary_emb: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        frame_temb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if frame_temb is None:
            img_modulation = self.img_mod(temb, hidden_states).unsqueeze(1)
        else:
            # One modulation per frame. The video tokens are `(batch, frames, tokens per frame, dim)` in this block
            # and only flattened for the attention, which leaves the `flatten` and `view_as` below without effect on
            # the usual `(batch, tokens, dim)` layout.
            img_modulation = self.img_mod(frame_temb, hidden_states).unsqueeze(2)
            hidden_states = hidden_states.unflatten(1, (frame_temb.shape[1], -1))
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = img_modulation.chunk(6, dim=-1)
        c_shift_msa, c_scale_msa, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = (
            self.txt_mod(temb, encoder_hidden_states).unsqueeze(1).chunk(6, dim=-1)
        )

        # 1. Joint attention
        norm_hidden_states = self.img_norm1(hidden_states) * (1 + scale_msa) + shift_msa
        norm_encoder_hidden_states = self.txt_norm1(encoder_hidden_states) * (1 + c_scale_msa) + c_shift_msa

        attn_output, context_attn_output = self.attn(
            hidden_states=norm_hidden_states.flatten(1, -2),
            encoder_hidden_states=norm_encoder_hidden_states,
            image_rotary_emb=image_rotary_emb,
            attention_mask=attention_mask,
        )
        hidden_states = hidden_states + attn_output.view_as(hidden_states) * gate_msa
        encoder_hidden_states = encoder_hidden_states + context_attn_output * c_gate_msa

        # 2. Feed-forward
        norm_hidden_states = self.img_norm2(hidden_states) * (1 + scale_mlp) + shift_mlp
        norm_encoder_hidden_states = self.txt_norm2(encoder_hidden_states) * (1 + c_scale_mlp) + c_shift_mlp

        hidden_states = hidden_states + self.img_mlp(norm_hidden_states) * gate_mlp
        encoder_hidden_states = encoder_hidden_states + self.txt_mlp(norm_encoder_hidden_states) * c_gate_mlp

        return hidden_states.flatten(1, -2), encoder_hidden_states


class VimooFinalLayer(nn.Module):
    def __init__(self, dim: int, out_features: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.linear = nn.Linear(dim, out_features)

    def forward(self, hidden_states: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(temb).unsqueeze(1).chunk(2, dim=-1)
        hidden_states = self.norm_final(hidden_states) * (1 + scale) + shift
        return self.linear(hidden_states)


class VimooHiddenSplitFinalLayer(nn.Module):
    r"""
    Final layer that splits every token back into the positions of its patch in the hidden space, and then projects
    each position to the output channels.
    """

    def __init__(self, dim: int, patch_size: tuple[int, int, int], out_channels: int):
        super().__init__()
        self.num_positions = patch_size[0] * patch_size[1] * patch_size[2]

        self.norm_final = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.patch_split = nn.Linear(dim, self.num_positions * dim)
        self.output_projection = nn.Linear(dim, out_channels)

    def forward(self, hidden_states: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(temb).unsqueeze(1).chunk(2, dim=-1)
        # Every position of a patch is its token plus an offset of its own.
        offsets = self.patch_split(hidden_states).unflatten(-1, (self.num_positions, -1))
        hidden_states = (hidden_states.unsqueeze(2) + offsets).flatten(1, 2)
        hidden_states = self.norm_final(hidden_states) * (1 + scale) + shift
        hidden_states = self.output_projection(hidden_states)
        # (batch, tokens * positions, channels) -> (batch, tokens, channels * positions), as in `VimooFinalLayer`.
        return hidden_states.unflatten(1, (-1, self.num_positions)).transpose(2, 3).flatten(2)


def _remap_hidden_merge_split_state_dict(state_dict: dict[str, torch.Tensor], prefix: str, *args) -> None:
    # The released `hidden_merge_split` checkpoints name a few parameters differently: the output projections of the
    # attention and feed-forward layers keep their weight under `projection`, the feed-forward layers are `in_proj` and
    # `out_proj`, and the modulation bias is the bias of its linear layer. The tensors are the same, so renaming the
    # keys lets `load_state_dict` take such a state dict as it is.
    for key in list(state_dict.keys()):
        if not key.startswith(prefix):
            continue
        new_key = key.replace("mlp.in_proj.", "mlp.net.0.proj.").replace("mlp.out_proj.", "mlp.net.2.")
        new_key = new_key.replace(".projection.weight", ".weight")
        new_key = new_key.replace("_mod.linear.bias", "_mod.compact_bias")
        if new_key != key and new_key not in state_dict:
            state_dict[new_key] = state_dict.pop(key)


class VimooTransformer3DModel(ModelMixin, ConfigMixin, AttentionMixin, PeftAdapterMixin, CacheMixin):
    r"""
    The diffusion transformer of [Vimoo 1.0](https://huggingface.co/Vimoo-AI/Vimoo-1.0-Diffusers) and
    [Vimoo 1.0 Lite](https://huggingface.co/Vimoo-AI/Vimoo-1.0-Lite-Diffusers).

    A stack of joint-attention blocks over the patchified video latents and the condition tokens: text tokens refined
    from Qwen2.5-VL, glyph tokens from ByT5 and, for image-to-video, SigLIP tokens of the first frame. The video input
    carries the noisy latents, the conditioning latents and a conditioning mask stacked along the channel axis.

    Args:
        patch_size (`tuple[int, int, int]`, defaults to `(1, 1, 1)`):
            The `(t, h, w)` patch size of the patch embedding.
        in_channels (`int`, defaults to `48`):
            The number of latent channels. The patch embedding takes `2 * in_channels + 1` channels: noisy latents,
            conditioning latents and one conditioning mask channel.
        out_channels (`int`, *optional*):
            The number of output channels. Defaults to `in_channels`.
        hidden_size (`int`, defaults to `3072`):
            The hidden dimension of the transformer.
        heads_num (`int`, defaults to `24`):
            The number of attention heads.
        mlp_width_ratio (`float`, defaults to `4.0`):
            The ratio of the feed-forward inner dimension to the hidden dimension.
        mm_double_blocks_depth (`int`, defaults to `40`):
            The number of joint-attention blocks.
        block_modulation_rank (`int`, defaults to `1536`):
            The dimension of the timestep projection shared by the modulation of all blocks.
        text_states_dim (`int`, defaults to `3584`):
            The dimension of the Qwen2.5-VL hidden states.
        byt5_states_dim (`int`, defaults to `1472`):
            The dimension of the ByT5 hidden states.
        vision_states_dim (`int`, defaults to `1152`):
            The dimension of the SigLIP hidden states.
        rope_dim_list (`tuple[int, int, int]`, defaults to `(16, 56, 56)`):
            The number of channels of each `(t, h, w)` axis in the rotary embedding.
        rope_theta (`float`, defaults to `256.0`):
            The base of the rotary embedding.
        rope_spatial_interpolation_ref_area (`float`, defaults to `1600.0`):
            The latent area (`height * width`) above which the spatial frequencies of the rotary embedding are
            interpolated.
        rope_temporal_interpolation_ref_fps (`float`, defaults to `16.0`):
            The frame rate the frame positions of the rotary embedding are rescaled to.
        patch_architecture (`str`, defaults to `"direct"`):
            How latent patches become tokens and back. `"direct"` embeds a patch with a strided convolution and
            predicts it with one linear layer. `"hidden_merge_split"`, used by Vimoo 1.0 Lite, projects every latent
            position to the hidden size before merging the positions of a spatial patch into a token, and splits the
            tokens back into positions before the output projection. These checkpoints also use an exact GELU in
            the feed-forward layers of the blocks and an epsilon of `1e-6` in the layer norms of the glyph and image
            projections.
        rope_temporal_interpolation_mode (`str`, defaults to `"multiply_reciprocal"`):
            How the frame positions of the rotary embedding are rescaled to the reference frame rate, either
            `"multiply_reciprocal"` or `"divide"`. The two only differ in float rounding.
    """

    _supports_gradient_checkpointing = True
    # The timestep embedding, its low-rank projection shared by all blocks, and the modulation bias of every block
    # (`img_mod.compact_bias` and `txt_mod.compact_bias`) run in float32.
    _keep_in_fp32_modules = ["time_in", "block_projection", "compact_bias"]
    _skip_layerwise_casting_patterns = ["img_in", "condition_embedder", "norm", "final_layer"]
    _no_split_modules = [
        "VimooConditionEmbedding",
        "VimooTransformerBlock",
        "VimooFinalLayer",
        "VimooHiddenSplitFinalLayer",
    ]
    _repeated_blocks = ["VimooTransformerBlock"]

    @register_to_config
    def __init__(
        self,
        patch_size: tuple[int, int, int] = (1, 1, 1),
        in_channels: int = 48,
        out_channels: int | None = None,
        hidden_size: int = 3072,
        heads_num: int = 24,
        mlp_width_ratio: float = 4.0,
        mm_double_blocks_depth: int = 40,
        block_modulation_rank: int = 1536,
        text_states_dim: int = 3584,
        byt5_states_dim: int = 1472,
        vision_states_dim: int = 1152,
        rope_dim_list: tuple[int, int, int] = (16, 56, 56),
        rope_theta: float = 256.0,
        rope_spatial_interpolation_ref_area: float = 1600.0,
        rope_temporal_interpolation_ref_fps: float = 16.0,
        patch_architecture: str = "direct",
        rope_temporal_interpolation_mode: str = "multiply_reciprocal",
    ) -> None:
        super().__init__()
        out_channels = out_channels or in_channels

        if patch_architecture not in ("direct", "hidden_merge_split"):
            raise ValueError(
                f"`patch_architecture` must be 'direct' or 'hidden_merge_split', got {patch_architecture!r}."
            )
        if rope_temporal_interpolation_mode not in ("multiply_reciprocal", "divide"):
            raise ValueError(
                "`rope_temporal_interpolation_mode` must be 'multiply_reciprocal' or 'divide', got "
                f"{rope_temporal_interpolation_mode!r}."
            )
        hidden_merge_split = patch_architecture == "hidden_merge_split"
        if hidden_merge_split and patch_size[0] != 1:
            raise ValueError(
                f"`patch_architecture='hidden_merge_split'` only merges spatial patches, got `patch_size={patch_size}`."
            )

        if hidden_merge_split:
            self.img_in = VimooHiddenMergePatchEmbed(tuple(patch_size), in_channels * 2 + 1, hidden_size)
        else:
            self.img_in = VimooPatchEmbed(tuple(patch_size), in_channels * 2 + 1, hidden_size)
        self.rope = VimooRotaryPosEmbed(
            patch_size,
            rope_dim_list,
            rope_theta,
            rope_spatial_interpolation_ref_area,
            rope_temporal_interpolation_ref_fps,
            rope_temporal_interpolation_mode,
        )
        self.condition_embedder = VimooConditionEmbedding(
            hidden_size,
            heads_num,
            text_states_dim,
            byt5_states_dim,
            vision_states_dim,
            block_modulation_rank,
            projection_norm_eps=1e-6 if hidden_merge_split else 1e-5,
        )

        self.double_blocks = nn.ModuleList(
            [
                VimooTransformerBlock(
                    hidden_size,
                    heads_num,
                    mlp_width_ratio,
                    block_modulation_rank,
                    activation_fn="gelu" if hidden_merge_split else "gelu-approximate",
                )
                for _ in range(mm_double_blocks_depth)
            ]
        )

        if hidden_merge_split:
            self.final_layer = VimooHiddenSplitFinalLayer(hidden_size, tuple(patch_size), out_channels)
            self._register_load_state_dict_pre_hook(_remap_hidden_merge_split_state_dict)
        else:
            self.final_layer = VimooFinalLayer(
                hidden_size, patch_size[0] * patch_size[1] * patch_size[2] * out_channels
            )

        self.gradient_checkpointing = False

    @apply_lora_scale("attention_kwargs")
    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor | None = None,
        encoder_hidden_states_2: torch.Tensor | None = None,
        encoder_attention_mask_2: torch.Tensor | None = None,
        image_embeds: torch.Tensor | None = None,
        fps: float = 24.0,
        attention_kwargs: dict[str, Any] | None = None,
        return_dict: bool = True,
        vision_attention_mask: torch.Tensor | None = None,
        observed_first_frame: bool = False,
        observed_first_frame_timesteps: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor] | Transformer2DModelOutput:
        r"""
        The [`VimooTransformer3DModel`] forward method.

        Args:
            hidden_states (`torch.Tensor` of shape `(batch_size, 2 * in_channels + 1, num_frames, height, width)`):
                The noisy latents, the conditioning latents and the conditioning mask, concatenated along channels.
            timestep (`torch.Tensor` of shape `(batch_size,)`):
                The denoising timestep in `[0, 1000]`.
            encoder_hidden_states (`torch.Tensor` of shape `(batch_size, text_seq_len, text_states_dim)`):
                The Qwen2.5-VL hidden states of the prompt.
            encoder_attention_mask (`torch.Tensor` of shape `(batch_size, text_seq_len)`, *optional*):
                Boolean mask of `encoder_hidden_states`, `False` for padding. Not needed without padding.
            encoder_hidden_states_2 (`torch.Tensor` of shape `(batch_size, glyph_seq_len, byt5_states_dim)`, *optional*):
                The ByT5 hidden states of the text to render in the video.
            encoder_attention_mask_2 (`torch.Tensor` of shape `(batch_size, glyph_seq_len)`, *optional*):
                Boolean mask of `encoder_hidden_states_2`, `False` for padding. Not needed without padding.
            image_embeds (`torch.Tensor` of shape `(batch_size, image_seq_len, vision_states_dim)`, *optional*):
                The SigLIP hidden states of the first frame, for image-to-video.
            fps (`float`, defaults to `24.0`):
                The frame rate of the video.
            attention_kwargs (`dict`, *optional*):
                A kwargs dictionary passed along to the `AttentionProcessor`; only used for the LoRA scale.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~models.modeling_outputs.Transformer2DModelOutput`] instead of a plain
                tuple.
            vision_attention_mask (`torch.Tensor` of shape `(batch_size, image_seq_len)`, *optional*):
                Boolean mask of `image_embeds`, `False` for tokens to ignore. Not needed when all tokens are used.
            observed_first_frame (`bool`, defaults to `False`):
                Whether the first latent frame is given at a noise level of its own. Its tokens are then modulated
                with `observed_first_frame_timesteps` instead of `timestep`.
            observed_first_frame_timesteps (`torch.Tensor` of shape `(batch_size,)`, *optional*):
                The timestep of the first latent frame in `[0, 1000]`. Required when `observed_first_frame` is set.

        Returns:
            [`~models.modeling_outputs.Transformer2DModelOutput`] or `tuple`:
                The predicted velocity of shape `(batch_size, out_channels, num_frames, height, width)`.
        """
        batch_size, _, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = self.config.patch_size

        if observed_first_frame != (observed_first_frame_timesteps is not None):
            raise ValueError(
                "`observed_first_frame_timesteps` has to be passed when `observed_first_frame` is set, and only then."
            )
        if observed_first_frame:
            observed_first_frame_timesteps = observed_first_frame_timesteps.to(hidden_states.device).reshape(-1)
            if observed_first_frame_timesteps.numel() not in (1, batch_size):
                raise ValueError("`observed_first_frame_timesteps` must contain one value or one per batch element.")
        if vision_attention_mask is not None and image_embeds is None:
            raise ValueError("`vision_attention_mask` was passed without `image_embeds`.")

        if encoder_attention_mask is not None:
            encoder_attention_mask = encoder_attention_mask.to(device=encoder_hidden_states.device, dtype=torch.bool)
        if encoder_attention_mask_2 is not None:
            encoder_attention_mask_2 = encoder_attention_mask_2.to(
                device=encoder_hidden_states.device, dtype=torch.bool
            )
        if vision_attention_mask is not None:
            if vision_attention_mask.shape != image_embeds.shape[:2]:
                raise ValueError(
                    "`vision_attention_mask` must match the batch and sequence dimensions of `image_embeds`."
                )
            vision_attention_mask = vision_attention_mask.to(device=encoder_hidden_states.device, dtype=torch.bool)

        # 1. Rotary embedding and patch embedding
        image_rotary_emb = self.rope(hidden_states, fps)
        if num_frames % p_t or height % p_h or width % p_w:
            hidden_states = F.pad(hidden_states, (0, -width % p_w, 0, -height % p_h, 0, -num_frames % p_t))
        post_patch_num_frames = hidden_states.shape[2] // p_t
        post_patch_height = hidden_states.shape[3] // p_h
        post_patch_width = hidden_states.shape[4] // p_w
        hidden_states = self.img_in(hidden_states)

        # 2. Timestep embedding and condition tokens
        temb, block_temb, encoder_hidden_states, encoder_attention_mask = self.condition_embedder(
            timestep,
            encoder_hidden_states,
            encoder_attention_mask,
            encoder_hidden_states_2,
            encoder_attention_mask_2,
            image_embeds,
            vision_attention_mask,
        )

        # The tokens of an observed first frame are modulated with its own timestep, all other tokens with `timestep`.
        frame_block_temb = None
        if observed_first_frame:
            _, first_frame_block_temb = self.condition_embedder.embed_timestep(observed_first_frame_timesteps)
            frame_block_temb = block_temb.unsqueeze(1).repeat(1, post_patch_num_frames, 1)
            frame_block_temb[:, 0] = first_frame_block_temb

        # The joint sequence is `[video; condition]`, and video tokens are never padded.
        attention_mask = None
        if encoder_attention_mask is not None:
            attention_mask = F.pad(encoder_attention_mask, (hidden_states.shape[1], 0), value=True)[:, None, None, :]

        # 3. Joint-attention blocks
        for block in self.double_blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                hidden_states, encoder_hidden_states = self._gradient_checkpointing_func(
                    block,
                    hidden_states,
                    encoder_hidden_states,
                    block_temb,
                    image_rotary_emb,
                    attention_mask,
                    frame_block_temb,
                )
            else:
                hidden_states, encoder_hidden_states = block(
                    hidden_states,
                    encoder_hidden_states,
                    block_temb,
                    image_rotary_emb,
                    attention_mask,
                    frame_block_temb,
                )

        # 4. Output projection and unpatchify
        hidden_states = self.final_layer(hidden_states, temb.type_as(hidden_states))

        hidden_states = hidden_states.reshape(
            batch_size, post_patch_num_frames, post_patch_height, post_patch_width, -1, p_t, p_h, p_w
        )
        hidden_states = hidden_states.permute(0, 4, 1, 5, 2, 6, 3, 7)
        output = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)[:, :, :num_frames, :height, :width]

        if not return_dict:
            return (output,)

        return Transformer2DModelOutput(sample=output)
