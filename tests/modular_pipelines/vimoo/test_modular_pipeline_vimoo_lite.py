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

import PIL.Image
import pytest
import torch
from transformers import SiglipImageProcessor

from diffusers import (
    FlowMatchEulerDiscreteScheduler,
    ModularPipeline,
    VimooLiteBlocks,
    VimooLiteModularPipeline,
    VimooTransformer3DModel,
)
from diffusers.modular_pipelines import insert_step_callback
from diffusers.modular_pipelines.vimoo.before_denoise import VimooLiteSetTimestepsStep
from diffusers.modular_pipelines.vimoo.modular_blocks_vimoo_lite import VimooLiteImage2VideoCoreDenoiseStep

from ...testing_utils import torch_device
from ..testing_utils import (
    ModularGuiderTesterMixin,
    ModularLoadingTesterMixin,
    ModularMemoryTesterMixin,
    ModularPipelineTesterMixin,
    ModularWorkflowTesterMixin,
)
from .test_modular_pipeline_vimoo import (
    _SHARED_COMPONENTS,
    _SHARED_INPUTS,
    VimooModularPipelineConfig,
    get_tiny_vimoo_components,
)


def make_tiny_vimoo_lite_repo(tmp_path_factory, with_byt5=True):
    components, config = get_tiny_vimoo_components(tmp_path_factory)
    if not with_byt5:
        del components["text_encoder_2"], components["tokenizer_2"]
    torch.manual_seed(0)
    transformer = VimooTransformer3DModel(
        **config,
        patch_size=(1, 2, 2),
        patch_architecture="hidden_merge_split",
        rope_temporal_interpolation_mode="divide",
    )
    pipe = VimooLiteBlocks().init_pipeline()
    pipe.update_components(**components, transformer=transformer, scheduler=FlowMatchEulerDiscreteScheduler(shift=8.0))
    repo = str(tmp_path_factory.mktemp("vimoo-lite"))
    pipe.save_pretrained(repo)
    return repo


@pytest.fixture(scope="module")
def tiny_vimoo_lite_repo(tmp_path_factory):
    return make_tiny_vimoo_lite_repo(tmp_path_factory)


class VimooLiteModularPipelineConfig(VimooModularPipelineConfig):
    pipeline_class = VimooLiteModularPipeline
    pipeline_blocks_class = VimooLiteBlocks
    expected_workflow_blocks = {
        "t2v": [
            ("text_encoder", "VimooLiteTextEncoderStep"),
            ("denoise.input", "VimooTextInputStep"),
            ("denoise.set_timesteps", "VimooLiteSetTimestepsStep"),
            ("denoise.prepare_latents", "VimooPrepareLatentsStep"),
            ("denoise.prepare_condition_latents", "VimooPrepareConditionLatentsStep"),
            ("denoise.denoise", "VimooLiteDenoiseStep"),
            ("decode", "VimooVaeDecoderStep"),
        ],
        "i2v": [
            ("vae_encoder", "VimooVaeEncoderStep"),
            ("text_encoder", "VimooLiteTextEncoderStep"),
            ("image_encoder", "VimooImageEncoderStep"),
            ("denoise.input", "VimooTextInputStep"),
            ("denoise.image_input", "VimooImage2VideoInputStep"),
            ("denoise.set_timesteps", "VimooLiteSetTimestepsStep"),
            ("denoise.prepare_latents", "VimooPrepareLatentsStep"),
            ("denoise.prepare_condition_latents", "VimooImage2VideoPrepareConditionLatentsStep"),
            ("denoise.anchor_first_frame", "VimooLiteImage2VideoAnchorStep"),
            ("denoise.denoise", "VimooLiteImage2VideoDenoiseStep"),
            ("decode", "VimooVaeDecoderStep"),
        ],
    }
    shared_components = {
        **_SHARED_COMPONENTS,
        "transformer": "VimooTransformer3DModel",
        "scheduler": "FlowMatchEulerDiscreteScheduler",
    }
    shared_inputs = {**_SHARED_INPUTS, "max_sequence_length": 1400}
    expected_workflow_defaults = {
        "t2v": {
            "components": {**shared_components, "guider": "ClassifierFreeGuidance"},
            "required_inputs": ["prompt"],
            "inputs": shared_inputs,
            "component_configs": {"guider": {"guidance_scale": 4.0, "guidance_rescale": 0.85}},
        },
        "i2v": {
            "components": {
                **shared_components,
                "vision_encoder": "SiglipVisionModel",
                "image_processor": SiglipImageProcessor.__name__,
                "guider_i2v": "DualConditionClassifierFreeGuidance",
            },
            "required_inputs": ["prompt", "image"],
            "inputs": {**shared_inputs, "i2v_anchor_tau": 0.001, "vision_attention_mask": None},
            "component_configs": {
                "guider_i2v": {"guidance_scale": 5.0, "reference_guidance_scale": 3.0, "guidance_rescale": 0.85},
            },
        },
    }

    @pytest.fixture(scope="class", autouse=True)
    @classmethod
    def local_checkpoint(cls, tiny_vimoo_lite_repo):
        cls.pretrained_model_name_or_path = tiny_vimoo_lite_repo


class TestVimooLiteModularPipelineFast(VimooLiteModularPipelineConfig, ModularPipelineTesterMixin):
    def test_inference_batch_consistent(self):
        pipe = self.get_pipeline().to(torch_device)
        videos = self.run_pipe(pipe, num_videos_per_prompt=2)
        assert videos.shape == (2, 5, 3, 16, 16)

    def test_inference_batch_single_identical(self):
        pipe = self.get_pipeline().to(torch_device)
        single = self.run_pipe(pipe)
        batch = self.run_pipe(pipe, num_videos_per_prompt=2, generator=[self.get_generator(0), self.get_generator(1)])
        torch.testing.assert_close(batch[:1], single, atol=1e-3, rtol=1e-3)

    def test_logit_normal_sigmas(self):
        pipe = VimooLiteSetTimestepsStep().init_pipeline(self.pretrained_model_name_or_path)
        pipe.load_components()
        timesteps = pipe(num_inference_steps=4, output="timesteps")
        normal_quantiles = torch.tensor([float("inf"), 0.67448975, 0.0, -0.67448975])
        sigma = (2.5 * normal_quantiles).sigmoid()
        expected = 8 * sigma / (1 + 7 * sigma)
        torch.testing.assert_close(timesteps.cpu(), 1000 * expected)
        torch.testing.assert_close(pipe.scheduler.sigmas.cpu(), torch.cat([expected, torch.zeros(1)]))

    def test_t2v_without_byt5(self, tmp_path_factory):
        repo = make_tiny_vimoo_lite_repo(tmp_path_factory, with_byt5=False)
        pipe = ModularPipeline.from_pretrained(repo, workflow="t2v")
        pipe.load_components()
        pipe.to(torch_device)
        assert getattr(pipe, "text_encoder_2", None) is None
        state = pipe(**self.get_dummy_inputs())
        assert state.prompt_embeds_2 is None
        assert state.videos.shape == (1, 5, 3, 16, 16)
        assert torch.isfinite(state.videos).all()

    def test_i2v_dual_guidance_and_anchor(self):
        pipe = self.get_pipeline().to(torch_device)
        insert_step_callback(pipe)
        noise = torch.randn(self.expected_latents_shape, generator=self.get_generator()).to(torch_device)
        original = noise.clone()
        vision_mask = torch.arange(16, device=torch_device)[None] % 2 == 0
        predictions, steps = [], []

        def record_prediction(module, args, kwargs, output):
            predictions.append((kwargs, output[0]))

        def record_step(pipeline, step, timestep, values):
            steps.append((values["latents"].clone(), values["noise_pred"].clone()))

        inputs = self.get_dummy_inputs()
        with pipe.transformer.register_forward_hook(record_prediction, with_kwargs=True):
            state = pipe(
                **inputs,
                image=PIL.Image.new("RGB", (16, 16), "red"),
                latents=noise,
                vision_attention_mask=vision_mask[0],
                callback_on_step_end=record_step,
            )
        assert len(predictions) == 6 and len(steps) == 2
        anchor = 0.999 * state.image_latents + 0.001 * original[:, :, :1]
        tail_latents = original[:, :, 1:]
        sigmas = pipe.scheduler.sigmas
        for step, (latents, flow) in enumerate(steps):
            (cond, tr), (uncond, u), (ref, r) = predictions[3 * step : 3 * step + 3]
            for observed in (cond, ref):
                assert observed["observed_first_frame"]
                torch.testing.assert_close(observed["vision_attention_mask"], vision_mask)
                torch.testing.assert_close(observed["image_embeds"], state.image_embeds)
                torch.testing.assert_close(observed["hidden_states"][:, :4, :1], anchor)
                assert observed["observed_first_frame_timesteps"].item() == 1
            assert uncond["image_embeds"] is None and uncond["vision_attention_mask"] is None
            assert uncond["observed_first_frame_timesteps"].item() == 1000
            torch.testing.assert_close(uncond["hidden_states"][:, :4, :1], original[:, :, :1])
            assert uncond["hidden_states"][:, 4:].count_nonzero() == 0
            torch.testing.assert_close(cond["encoder_hidden_states"], state.prompt_embeds)
            torch.testing.assert_close(cond["encoder_hidden_states_2"], state.prompt_embeds_2)
            for dropped in (ref, uncond):
                assert dropped["encoder_hidden_states_2"] is None
                torch.testing.assert_close(dropped["encoder_hidden_states"], state.negative_prompt_embeds)

            tail = (u + 3 * (r - u) + 5 * (tr - r))[:, :, 1:]
            expected = tail * (0.15 + 0.85 * tr[:, :, 1:].std() / tail.std())
            torch.testing.assert_close(flow[:, :, 1:], expected)
            tail_latents = tail_latents + (sigmas[step + 1] - sigmas[step]) * expected
            torch.testing.assert_close(latents[:, :, 1:], tail_latents)
            assert flow[:, :, :1].count_nonzero() == 0
            torch.testing.assert_close(latents[:, :, :1], (anchor, state.image_latents)[step], atol=0, rtol=0)
        assert torch.equal(noise, original)
        assert torch.isfinite(state.videos).all()

    def test_i2v_single_frame(self):
        pipe = self.get_pipeline().to(torch_device)
        inputs = self.get_dummy_inputs()
        inputs.update(image=PIL.Image.new("RGB", (16, 16)), num_frames=1)
        state = pipe(**inputs)
        torch.testing.assert_close(state.latents, state.image_latents, atol=0, rtol=0)
        assert state.videos.shape == (1, 1, 3, 16, 16)

    def test_i2v_batched_mask(self):
        pipe = VimooLiteImage2VideoCoreDenoiseStep().init_pipeline(self.pretrained_model_name_or_path)
        pipe.load_components()
        pipe.to(torch_device)
        generator = self.get_generator()
        embeds = torch.randn(2, 3, 16, generator=generator)
        mask = torch.tensor([[False, True, False], [True, False, False]])
        inputs = {
            "prompt_embeds": torch.randn(2, 4, 16, generator=generator),
            "negative_prompt_embeds": torch.randn(2, 4, 16, generator=generator),
            "image_latents": torch.randn(2, 4, 1, 2, 2, generator=generator),
            "latents": torch.randn(4, 4, 2, 2, 2, generator=generator),
            "num_videos_per_prompt": 2,
            "num_inference_steps": 2,
            "num_frames": 5,
            "output": "latents",
        }
        masked = pipe(**inputs, image_embeds=embeds, vision_attention_mask=mask)
        pruned = pipe(**inputs, image_embeds=embeds[mask].reshape(2, 1, 16))
        torch.testing.assert_close(masked, pruned, atol=1e-5, rtol=1e-5)
        assert not torch.allclose(masked, pipe(**inputs, image_embeds=embeds))


class TestVimooLiteModularPipelineLoading(VimooLiteModularPipelineConfig, ModularLoadingTesterMixin):
    pass


class TestVimooLiteModularPipelineWorkflow(VimooLiteModularPipelineConfig, ModularWorkflowTesterMixin):
    pass


class TestVimooLiteModularPipelineMemory(VimooLiteModularPipelineConfig, ModularMemoryTesterMixin):
    pass


class TestVimooLiteModularPipelineGuider(VimooLiteModularPipelineConfig, ModularGuiderTesterMixin):
    pass
