# coding=utf-8
# Copyright 2026 HuggingFace Inc.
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

import pytest
import torch

from diffusers import VimooTransformer3DModel
from diffusers.utils.torch_utils import randn_tensor

from ...testing_utils import enable_full_determinism, torch_device
from ..testing_utils import (
    AttentionTesterMixin,
    BaseModelTesterConfig,
    MemoryTesterMixin,
    ModelTesterMixin,
    TorchCompileTesterMixin,
    TrainingTesterMixin,
)


enable_full_determinism()


@pytest.fixture(scope="module")
def tiny_vimoo_checkpoint(tmp_path_factory):
    repo = tmp_path_factory.mktemp("vimoo-transformer")
    config = VimooTransformer3DModelTesterConfig()
    config.model_class(**config.get_init_dict()).save_pretrained(repo)
    return str(repo)


class VimooTransformer3DModelTesterConfig(BaseModelTesterConfig):
    @pytest.fixture(scope="class", autouse=True)
    @classmethod
    def local_checkpoint(cls, tiny_vimoo_checkpoint):
        cls.pretrained_model_name_or_path = tiny_vimoo_checkpoint

    @property
    def model_class(self):
        return VimooTransformer3DModel

    @property
    def main_input_name(self):
        return "hidden_states"

    @property
    def input_shape(self):
        return (9, 2, 4, 4)

    @property
    def output_shape(self):
        return (4, 2, 4, 4)

    @property
    def generator(self):
        return torch.Generator("cpu").manual_seed(0)

    def get_init_dict(self) -> dict[str, int | float | tuple[int, ...]]:
        return {
            "patch_size": (1, 2, 2),
            "in_channels": 4,
            "out_channels": 4,
            "hidden_size": 32,
            "heads_num": 2,
            "mlp_width_ratio": 2.0,
            "mm_double_blocks_depth": 2,
            "block_modulation_rank": 8,
            "text_states_dim": 16,
            "byt5_states_dim": 12,
            "vision_states_dim": 8,
            "rope_dim_list": (4, 6, 6),
        }

    def get_dummy_inputs(self, height: int = 4, width: int = 4, batch_size: int = 1) -> dict[str, torch.Tensor]:
        generator = self.generator
        return {
            "hidden_states": randn_tensor(
                (batch_size, 9, 2, height, width), generator=generator, device=torch_device, dtype=self.torch_dtype
            ),
            "encoder_hidden_states": randn_tensor(
                (batch_size, 2, 16), generator=generator, device=torch_device, dtype=self.torch_dtype
            ),
            "timestep": torch.full((batch_size,), 500.0, device=torch_device),
        }


class TestVimooTransformer3DModel(VimooTransformer3DModelTesterConfig, ModelTesterMixin):
    @pytest.mark.skipif(torch_device == "mps", reason="This test requires bfloat16 inference.")
    @pytest.mark.parametrize("load_dtype", [torch.bfloat16, torch.float32], ids=["from_pretrained", "to_bf16"])
    @torch.no_grad()
    def test_bf16_time_embedding(self, load_dtype):
        inputs = self.get_dummy_inputs()
        for name in ("hidden_states", "encoder_hidden_states"):
            inputs[name] = inputs[name].to(torch.bfloat16)
        model = self.model_class.from_pretrained(self.pretrained_model_name_or_path, dtype=load_dtype)
        model.to(torch_device)
        expected_dtype = torch.float32
        if load_dtype == torch.float32:
            model.to(torch.bfloat16)
            expected_dtype = torch.bfloat16
        assert model.condition_embedder.time_in.mlp[0].weight.dtype == expected_dtype
        output = model(**inputs).sample
        assert output.dtype == torch.bfloat16 and torch.isfinite(output).all()

    @pytest.mark.parametrize("backend", ["native", "_native_math"])
    @torch.no_grad()
    def test_left_padded_text(self, backend):
        model = self.model_class(**self.get_init_dict()).to(torch_device).eval()
        model.set_attention_backend(backend)
        inputs = self.get_dummy_inputs(batch_size=2)
        text = inputs.pop("encoder_hidden_states")
        mask = torch.tensor([[False, True], [True, False]], device=torch_device)

        expected = model(**inputs, encoder_hidden_states=text[mask].reshape(2, 1, -1)).sample
        perturbed = text.clone()
        perturbed[~mask] = 10 * text[~mask].flip(-1)
        for padded in (text, perturbed):
            actual = model(**inputs, encoder_hidden_states=padded, encoder_attention_mask=mask).sample
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

        # A batch member with no valid text still has video keys in every joint-attention block.
        mask[1] = False
        actual = model(**inputs, encoder_hidden_states=text, encoder_attention_mask=mask).sample
        assert torch.isfinite(actual[1]).all()

    @torch.no_grad()
    def test_optional_glyph_embeddings(self):
        model = self.model_class(**self.get_init_dict()).to(torch_device).eval()
        inputs = self.get_dummy_inputs()
        glyphs = randn_tensor((1, 2, 12), generator=self.generator, device=torch_device)

        without_glyphs = model(**inputs, encoder_hidden_states_2=None).sample
        masked_glyphs = model(
            **inputs,
            encoder_hidden_states_2=glyphs,
            encoder_attention_mask_2=torch.zeros(1, 2, dtype=torch.bool, device=torch_device),
        ).sample
        torch.testing.assert_close(masked_glyphs, without_glyphs, atol=1e-5, rtol=1e-5)

        with_glyphs = model(**inputs, encoder_hidden_states_2=glyphs).sample
        assert torch.isfinite(with_glyphs).all()
        assert not torch.allclose(with_glyphs, without_glyphs)

    @torch.no_grad()
    def test_image_embeddings(self):
        model = self.model_class(**self.get_init_dict()).to(torch_device).eval()
        inputs = self.get_dummy_inputs()
        image_embeds = randn_tensor((1, 3, 8), generator=self.generator, device=torch_device)
        first = model(**inputs, image_embeds=image_embeds).sample
        second = model(**inputs, image_embeds=-image_embeds).sample
        assert first.shape == (1, *self.output_shape)
        assert torch.isfinite(first).all() and torch.isfinite(second).all()
        assert not torch.allclose(first, second)

    @torch.no_grad()
    def test_partial_spatial_patches(self):
        model = self.model_class(**self.get_init_dict()).to(torch_device).eval()
        inputs = self.get_dummy_inputs(height=5, width=7)
        actual = model(**inputs).sample
        inputs["hidden_states"] = torch.nn.functional.pad(inputs["hidden_states"], (0, 1, 0, 1))
        expected = model(**inputs).sample[:, :, :, :5, :7]
        torch.testing.assert_close(actual, expected)


class TestVimooTransformer3DModelAttention(VimooTransformer3DModelTesterConfig, AttentionTesterMixin):
    @torch.no_grad()
    def test_refiner_keeps_first_token_masked(self):
        model = self.model_class(**self.get_init_dict()).to(torch_device).eval()
        refiner = model.condition_embedder.txt_in.individual_token_refiner
        tokens = randn_tensor((1, 2, 32), generator=self.generator, device=torch_device)
        temb = randn_tensor((1, 32), generator=self.generator, device=torch_device)
        mask = torch.tensor([[False, True]], device=torch_device)
        expected = refiner(tokens[:, 1:], temb)
        perturbed = tokens.clone()
        perturbed[:, 0] = tokens[:, 0].flip(-1)
        for padded in (tokens, perturbed):
            actual = refiner(padded, temb, attention_mask=mask)
            torch.testing.assert_close(actual[:, 1:], expected, atol=1e-5, rtol=1e-5)


class TestVimooTransformer3DModelMemory(VimooTransformer3DModelTesterConfig, MemoryTesterMixin):
    pass


class TestVimooTransformer3DModelTraining(VimooTransformer3DModelTesterConfig, TrainingTesterMixin):
    def test_gradient_checkpointing_is_applied(self):
        super().test_gradient_checkpointing_is_applied(expected_set={"VimooTransformer3DModel"})

    def test_low_rank_modulation_gradients(self):
        config = self.get_init_dict()
        model = self.model_class(**config).to(torch_device)
        projection = model.condition_embedder.block_projection
        block = model.double_blocks[0]
        rank = config["block_modulation_rank"]
        assert projection.out_features == rank < config["hidden_size"]
        assert block.img_mod.linear.in_features == block.txt_mod.linear.in_features == rank

        output = model(**self.get_dummy_inputs()).sample
        output.square().mean().backward()
        for parameter in (projection.weight, block.img_mod.linear.weight, block.txt_mod.linear.weight):
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()
            assert parameter.grad.count_nonzero() > 0


class TestVimooTransformer3DModelCompile(VimooTransformer3DModelTesterConfig, TorchCompileTesterMixin):
    @property
    def different_shapes_for_compilation(self):
        return [(4, 4), (4, 8), (8, 8)]


class TestVimooHiddenMergeSplit(VimooTransformer3DModelTesterConfig):
    @pytest.fixture
    def model(self):
        return (
            self.model_class(
                **self.get_init_dict(),
                patch_architecture="hidden_merge_split",
                rope_temporal_interpolation_mode="divide",
            )
            .to(torch_device)
            .eval()
        )

    @torch.no_grad()
    def test_partial_patches(self, model):
        inputs = self.get_dummy_inputs(height=45, width=5)
        actual = model(**inputs).sample
        inputs["hidden_states"] = torch.nn.functional.pad(inputs["hidden_states"], (0, 1, 0, 1))
        padded = model(**inputs).sample
        assert padded.shape == (1, 4, 2, 46, 6)
        torch.testing.assert_close(actual, padded[:, :, :, :45, :5])

    def test_temporal_rope_divide(self, model):
        grid = torch.empty(1, 9, 31, 2, 2)
        cos, sin = model.rope(grid, fps=30.0)
        angles = torch.arange(31, dtype=torch.float32) / (30 / 16)
        torch.testing.assert_close(cos[:, 0], angles.cos(), atol=0, rtol=0)
        torch.testing.assert_close(sin[:, 0], angles.sin(), atol=0, rtol=0)

    @torch.no_grad()
    def test_observed_first_frame_timesteps(self, model):
        inputs = self.get_dummy_inputs(batch_size=2)
        t = inputs["timestep"]
        with pytest.raises(ValueError, match="observed_first_frame_timesteps"):
            model(**inputs, observed_first_frame=True)
        with pytest.raises(ValueError, match="observed_first_frame_timesteps"):
            model(**inputs, observed_first_frame_timesteps=t)
        with pytest.raises(ValueError, match="observed_first_frame_timesteps"):
            model(**inputs, observed_first_frame=True, observed_first_frame_timesteps=torch.zeros(3))

        baseline = model(**inputs).sample
        times = torch.tensor([1.0, 500.0])
        actual = model(**inputs, observed_first_frame=True, observed_first_frame_timesteps=times).sample
        assert not torch.allclose(actual[0], baseline[0])
        torch.testing.assert_close(actual[1], baseline[1], rtol=1e-5, atol=1e-5)
        shared = model(**inputs, observed_first_frame=True, observed_first_frame_timesteps=times[0]).sample
        torch.testing.assert_close(shared[0], actual[0], rtol=1e-5, atol=1e-5)

    @torch.no_grad()
    def test_vision_attention_mask(self, model):
        inputs = self.get_dummy_inputs()
        embeds = randn_tensor((1, 3, 8), generator=self.generator, device=torch_device)
        mask = torch.tensor([[False, True, False]], device=torch_device)
        with pytest.raises(ValueError, match="vision_attention_mask"):
            model(**inputs, vision_attention_mask=mask)
        with pytest.raises(ValueError, match="vision_attention_mask"):
            model(**inputs, image_embeds=embeds, vision_attention_mask=mask[:, :1])
        masked = model(**inputs, image_embeds=embeds, vision_attention_mask=mask).sample
        expected = model(**inputs, image_embeds=embeds[:, 1:2]).sample
        torch.testing.assert_close(masked, expected, rtol=1e-5, atol=1e-5)
        assert not torch.allclose(masked, model(**inputs, image_embeds=embeds).sample)

    def test_load_legacy_keys(self, model):
        legacy_suffixes = {
            "attn.to_out.weight": "attn.to_out.projection.weight",
            "attn.to_out.0.weight": "attn.to_out.0.projection.weight",
            "attn.to_add_out.weight": "attn.to_add_out.projection.weight",
            "mlp.net.0.proj.weight": "mlp.in_proj.projection.weight",
            "mlp.net.0.proj.bias": "mlp.in_proj.bias",
            "mlp.net.2.weight": "mlp.out_proj.projection.weight",
            "mlp.net.2.bias": "mlp.out_proj.bias",
            "_mod.compact_bias": "_mod.linear.bias",
        }
        native = model.state_dict()
        legacy = native.copy()
        for key in native:
            for suffix, old_suffix in legacy_suffixes.items():
                if key.endswith(suffix):
                    legacy[key.removesuffix(suffix) + old_suffix] = legacy.pop(key)
                    break
        loaded = self.model_class.from_config(model.config).to(torch_device)
        for weights in (native, legacy):
            original = weights.copy()
            loaded.load_state_dict(weights, strict=True)
            assert weights.keys() == original.keys()
            assert all(weights[k] is v for k, v in original.items())
            for key, value in loaded.state_dict().items():
                torch.testing.assert_close(value, native[key], rtol=0, atol=0)
        with pytest.raises(RuntimeError, match="Unexpected key"):
            loaded.load_state_dict({**native, **legacy}, strict=True)
