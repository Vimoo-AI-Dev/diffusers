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

import json
import shutil

import PIL.Image
import pytest
import torch
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from transformers import (
    ByT5Tokenizer,
    Qwen2_5_VLTextConfig,
    Qwen2_5_VLTextModel,
    Qwen2Tokenizer,
    SiglipImageProcessor,
    SiglipVisionConfig,
    SiglipVisionModel,
    T5Config,
    T5EncoderModel,
)

from diffusers import (
    AutoencoderKLWan,
    FlowMatchEulerDiscreteScheduler,
    ModularPipeline,
    UniPCMultistepScheduler,
    VimooBlocks,
    VimooModularPipeline,
    VimooTransformer3DModel,
)
from diffusers.modular_pipelines import insert_step_callback
from diffusers.modular_pipelines.vimoo.before_denoise import VimooSetTimestepsStep
from diffusers.modular_pipelines.vimoo.encoders import VIMOO_DEFAULT_NEGATIVE_PROMPT, VIMOO_I2V_DEFAULT_NEGATIVE_PROMPT
from diffusers.modular_pipelines.vimoo.modular_blocks_vimoo import VimooCoreDenoiseStep

from ...testing_utils import torch_device
from ..testing_utils import (
    BaseModularPipelineTesterConfig,
    ModularGuiderTesterMixin,
    ModularLoadingTesterMixin,
    ModularMemoryTesterMixin,
    ModularPipelineTesterMixin,
    ModularWorkflowTesterMixin,
)


VIMOO_WORKFLOWS = {
    "t2v": [
        ("text_encoder", "VimooTextEncoderStep"),
        ("denoise.input", "VimooTextInputStep"),
        ("denoise.set_timesteps", "VimooSetTimestepsStep"),
        ("denoise.prepare_latents", "VimooPrepareLatentsStep"),
        ("denoise.prepare_condition_latents", "VimooPrepareConditionLatentsStep"),
        ("denoise.denoise", "VimooDenoiseStep"),
        ("decode", "VimooVaeDecoderStep"),
    ],
    "i2v": [
        ("vae_encoder", "VimooVaeEncoderStep"),
        ("text_encoder", "VimooImage2VideoTextEncoderStep"),
        ("image_encoder", "VimooImageEncoderStep"),
        ("denoise.input", "VimooTextInputStep"),
        ("denoise.image_input", "VimooImage2VideoInputStep"),
        ("denoise.set_timesteps", "VimooImage2VideoSetTimestepsStep"),
        ("denoise.prepare_latents", "VimooPrepareLatentsStep"),
        ("denoise.prepare_condition_latents", "VimooImage2VideoPrepareConditionLatentsStep"),
        ("denoise.denoise", "VimooImage2VideoDenoiseStep"),
        ("decode", "VimooVaeDecoderStep"),
    ],
}

_SHARED_COMPONENTS = {
    "text_encoder": "Qwen2_5_VLTextModel",
    "tokenizer": "Qwen2Tokenizer",
    "text_encoder_2": "T5EncoderModel",
    "tokenizer_2": "ByT5Tokenizer",
    "vae": "AutoencoderKLWan",
    "video_processor": "VideoProcessor",
}
_SHARED_INPUTS = {
    "negative_prompt": None,
    "max_sequence_length": 1000,
    "num_videos_per_prompt": 1,
    "num_inference_steps": 50,
    "sigmas": None,
    "height": None,
    "width": None,
    "num_frames": 121,
    "latents": None,
    "generator": None,
    "attention_kwargs": None,
    "fps": 24.0,
    "output_type": "np",
}


def get_tiny_vimoo_components(tmp_path_factory):
    tokenizer_dir = tmp_path_factory.mktemp("qwen-tokenizer")
    vocab = {token: i for i, token in enumerate(["<|endoftext|>", *sorted(ByteLevel.alphabet())])}
    BPE(vocab, []).save(str(tokenizer_dir))
    tokenizer = Qwen2Tokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    tokenizer.add_tokens(["<|im_start|>", "<|im_end|>"], special_tokens=True)
    tokenizer.chat_template = (
        "{% for m in messages %}{{ '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
    )
    torch.manual_seed(0)
    text_encoder = Qwen2_5_VLTextModel(
        Qwen2_5_VLTextConfig(
            vocab_size=len(tokenizer),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=3,
            bos_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            num_attention_heads=2,
            num_key_value_heads=2,
            rope_scaling={"rope_type": "default", "mrope_section": [1, 1, 2]},
        )
    )
    tokenizer_2 = ByT5Tokenizer()
    torch.manual_seed(0)
    text_encoder_2 = T5EncoderModel(
        T5Config(vocab_size=len(tokenizer_2), d_model=12, d_kv=4, d_ff=24, num_layers=1, num_heads=2)
    )
    torch.manual_seed(0)
    vision_encoder = SiglipVisionModel(
        SiglipVisionConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            image_size=16,
            patch_size=4,
        )
    )
    torch.manual_seed(0)
    vae = AutoencoderKLWan(
        base_dim=4,
        z_dim=4,
        dim_mult=[1, 1, 1, 1],
        num_res_blocks=1,
        temperal_downsample=[False, True, True],
        latents_mean=[0.1] * 4,
        latents_std=[0.5] * 4,
    )
    transformer_config = {
        "in_channels": 4,
        "hidden_size": 32,
        "heads_num": 2,
        "rope_dim_list": (4, 6, 6),
        "text_states_dim": 16,
        "byt5_states_dim": 12,
        "vision_states_dim": 16,
        "mm_double_blocks_depth": 1,
        "mlp_width_ratio": 2,
        "block_modulation_rank": 8,
    }
    components = {
        "text_encoder": text_encoder,
        "tokenizer": tokenizer,
        "text_encoder_2": text_encoder_2,
        "tokenizer_2": tokenizer_2,
        "vision_encoder": vision_encoder,
        "image_processor": SiglipImageProcessor(size={"height": 16, "width": 16}),
        "vae": vae,
    }
    return components, transformer_config


@pytest.fixture(scope="module")
def tiny_vimoo_repo(tmp_path_factory):
    components, transformer_config = get_tiny_vimoo_components(tmp_path_factory)
    torch.manual_seed(0)
    transformer = VimooTransformer3DModel(**transformer_config)
    torch.manual_seed(1)
    transformer_i2v = VimooTransformer3DModel(**transformer_config)
    pipe = VimooBlocks().init_pipeline()
    pipe.update_components(
        **components,
        transformer=transformer,
        transformer_i2v=transformer_i2v,
        scheduler=UniPCMultistepScheduler(use_flow_sigmas=True, flow_shift=12.0, prediction_type="flow_prediction"),
        scheduler_i2v=FlowMatchEulerDiscreteScheduler(shift=6.0),
    )
    repo = str(tmp_path_factory.mktemp("vimoo"))
    pipe.save_pretrained(repo)
    return repo


class VimooModularPipelineConfig(BaseModularPipelineTesterConfig):
    pipeline_class = VimooModularPipeline
    pipeline_blocks_class = VimooBlocks
    output_name = "videos"
    expected_latents_shape = (1, 4, 2, 2, 2)
    params = frozenset(["prompt", "height", "width", "num_frames"])
    batch_params = frozenset()
    optional_params = frozenset(["num_inference_steps", "num_videos_per_prompt", "latents", "output_type"])
    expected_workflow_blocks = VIMOO_WORKFLOWS
    expected_workflow_defaults = {
        "t2v": {
            "components": {
                **_SHARED_COMPONENTS,
                "transformer": "VimooTransformer3DModel",
                "scheduler": "UniPCMultistepScheduler",
                "guider": "ClassifierFreeGuidance",
            },
            "required_inputs": ["prompt"],
            "inputs": _SHARED_INPUTS,
            "component_configs": {"guider": {"guidance_scale": 4.5, "guidance_rescale": 1.2}},
        },
        "i2v": {
            "components": {
                **_SHARED_COMPONENTS,
                "vision_encoder": "SiglipVisionModel",
                "image_processor": SiglipImageProcessor.__name__,
                "transformer_i2v": "VimooTransformer3DModel",
                "scheduler_i2v": "FlowMatchEulerDiscreteScheduler",
                "guider_i2v": "ClassifierFreeGuidance",
            },
            "required_inputs": ["prompt", "image"],
            "inputs": _SHARED_INPUTS,
            "component_configs": {"guider_i2v": {"guidance_scale": 3.0, "guidance_rescale": 0.5}},
        },
    }

    @pytest.fixture(scope="class", autouse=True)
    @classmethod
    def local_checkpoint(cls, tiny_vimoo_repo):
        cls.pretrained_model_name_or_path = tiny_vimoo_repo

    def get_dummy_inputs(self, seed=0):
        return {
            "prompt": 'A sign reading "OPEN"',
            "max_sequence_length": 16,
            "height": 16,
            "width": 16,
            "num_frames": 5,
            "num_inference_steps": 2,
            "generator": self.get_generator(seed),
            "output_type": "pt",
        }


class TestVimooModularPipelineFast(VimooModularPipelineConfig, ModularPipelineTesterMixin):
    def test_inference_batch_consistent(self):
        pipe = self.get_pipeline().to(torch_device)
        videos = self.run_pipe(pipe, num_videos_per_prompt=2)
        assert videos.shape == (2, 5, 3, 16, 16)

    def test_inference_batch_single_identical(self):
        pipe = self.get_pipeline().to(torch_device)
        single = self.run_pipe(pipe)
        batch = self.run_pipe(pipe, num_videos_per_prompt=2, generator=[self.get_generator(0), self.get_generator(1)])
        torch.testing.assert_close(batch[:1], single, atol=1e-3, rtol=1e-3)

    def test_t2v_double_shift_sigmas(self):
        pipe = VimooSetTimestepsStep().init_pipeline(self.pretrained_model_name_or_path)
        pipe.load_components()
        timesteps = pipe(num_inference_steps=4, output="timesteps")
        torch.testing.assert_close(timesteps.cpu(), torch.tensor([999, 972, 923, 799]))
        expected = torch.tensor([0.9999930262565613, 0.9729641675949097, 0.9230650663375854, 0.7999821901321411, 0.0])
        torch.testing.assert_close(pipe.scheduler.sigmas.cpu(), expected, atol=0, rtol=0)

    def test_t2v_without_glyphs(self):
        pipe = ModularPipeline.from_pretrained(self.pretrained_model_name_or_path, workflow="t2v")
        pipe.load_components()
        pipe.to(torch_device)
        inputs = self.get_dummy_inputs()
        inputs["prompt"] = "A cat on a roof"
        state = pipe(**inputs)
        assert state.prompt_embeds_2 is None
        assert state.videos.shape == (1, 5, 3, 16, 16)
        assert torch.isfinite(state.videos).all()
        encoder = pipe.blocks.sub_blocks["text_encoder"].init_pipeline(self.pretrained_model_name_or_path)
        encoder.load_components()
        encoder.to(torch_device)
        explicit = encoder(
            prompt="A cat",
            max_sequence_length=16,
            negative_prompt=VIMOO_DEFAULT_NEGATIVE_PROMPT,
            output="negative_prompt_embeds",
        )
        torch.testing.assert_close(state.negative_prompt_embeds, explicit)

    def test_i2v_first_frame_at_each_step(self):
        pipe = ModularPipeline.from_pretrained(self.pretrained_model_name_or_path, workflow="i2v")
        pipe.load_components()
        pipe.to(torch_device)
        insert_step_callback(pipe)
        inputs = self.get_dummy_inputs()
        noise = torch.randn(self.expected_latents_shape, generator=self.get_generator()).to(torch_device)
        first_frames = []

        def record_frame(pipeline, step, timestep, callback_kwargs):
            first_frames.append(callback_kwargs["latents"][:, :, :1].clone())

        inputs.update(image=PIL.Image.new("RGB", (20, 16), "red"), latents=noise)
        state = pipe(**inputs, callback_on_step_end=record_frame)
        assert state.prompt_embeds_2.shape[-1] == 12
        assert state.videos.shape == (1, 5, 3, 16, 16)
        assert torch.isfinite(state.videos).all()
        torch.testing.assert_close(pipe.scheduler_i2v.sigmas.cpu(), torch.tensor([1.0, 6 / 7, 0.0]))
        assert len(first_frames) == 2
        expected = (1 - 6 / 7) * state.image_latents + (6 / 7) * noise[:, :, :1]
        torch.testing.assert_close(first_frames[0], expected)
        torch.testing.assert_close(first_frames[-1], state.image_latents, atol=0, rtol=0)

        fresh_pipe = ModularPipeline.from_pretrained(self.pretrained_model_name_or_path, workflow="i2v")
        fresh_pipe.load_components()
        fresh_pipe.to(torch_device)
        with pytest.warns(UserWarning, match="Unexpected input.*callback_on_step_end"):
            fresh_pipe(**inputs, callback_on_step_end=record_frame)
        assert len(first_frames) == 2

    def test_precomputed_image_uses_i2v_negative_prompt(self):
        pipe = self.get_pipeline().to(torch_device)
        inputs = self.get_dummy_inputs()
        image = PIL.Image.new("RGB", (16, 16))
        reference = pipe(**inputs, image=image, negative_prompt=VIMOO_I2V_DEFAULT_NEGATIVE_PROMPT)
        actual = pipe(
            **self.get_dummy_inputs(),
            image_latents=reference.image_latents.cpu(),
            image_embeds=reference.image_embeds.cpu(),
        )
        torch.testing.assert_close(actual.negative_prompt_embeds, reference.negative_prompt_embeds)
        torch.testing.assert_close(actual.videos, reference.videos)

    def test_standalone_denoise_requires_negative_embeds_for_cfg(self):
        denoise = VimooCoreDenoiseStep().init_pipeline(self.pretrained_model_name_or_path)
        denoise.load_components()
        denoise.to(torch_device)
        prompt_embeds = torch.randn(1, 4, 16, device=torch_device)
        init_latents = torch.randn(self.expected_latents_shape, generator=self.get_generator()).to(torch_device)
        with pytest.raises(ValueError, match="negative_prompt_embeds"):
            denoise(
                prompt_embeds=prompt_embeds,
                latents=init_latents.clone(),
                height=32,
                width=32,
                num_frames=5,
                num_inference_steps=2,
                output="latents",
            )
        denoise.update_components(guider=denoise.guider.new(guidance_scale=1.0))
        latents = denoise(
            prompt_embeds=prompt_embeds,
            latents=init_latents.clone(),
            height=32,
            width=32,
            num_frames=5,
            num_inference_steps=2,
            output="latents",
        )
        assert latents.shape == self.expected_latents_shape

    def test_i2v_rejects_invalid_resolution(self):
        pipe = ModularPipeline.from_pretrained(self.pretrained_model_name_or_path, workflow="i2v")
        pipe.load_components()
        pipe.to(torch_device)
        inputs = self.get_dummy_inputs()
        inputs.update(image=PIL.Image.new("RGB", (20, 17), "red"), height=17, width=16)
        with pytest.raises(ValueError, match="divisible by"):
            pipe(**inputs)

    def test_runs_without_optional_byt5_components(self, tmp_path):
        repo_dir = tmp_path / "vimoo-no-byt5"
        shutil.copytree(self.pretrained_model_name_or_path, repo_dir)
        shutil.rmtree(repo_dir / "text_encoder_2")
        shutil.rmtree(repo_dir / "tokenizer_2")
        index_path = repo_dir / "modular_model_index.json"
        index = json.loads(index_path.read_text())
        index.pop("text_encoder_2", None)
        index.pop("tokenizer_2", None)
        index_path.write_text(json.dumps(index, indent=2))

        pipe = ModularPipeline.from_pretrained(str(repo_dir), workflow="t2v")
        pipe.load_components()
        pipe.to(torch_device)
        assert getattr(pipe, "text_encoder_2", None) is None
        assert getattr(pipe, "tokenizer_2", None) is None

        # Plain prompt runs cleanly without ByT5
        plain_inputs = self.get_dummy_inputs()
        plain_inputs["prompt"] = "A cat on a roof"
        plain_state = pipe(**plain_inputs)
        assert plain_state.prompt_embeds_2 is None
        assert plain_state.videos.shape == (1, 5, 3, 16, 16)
        assert torch.isfinite(plain_state.videos).all()

        # Quoted prompt also degrades gracefully without crashing
        quoted_state = pipe(**self.get_dummy_inputs())
        assert quoted_state.prompt_embeds_2 is None
        assert quoted_state.videos.shape == (1, 5, 3, 16, 16)
        assert torch.isfinite(quoted_state.videos).all()


class TestVimooModularPipelineLoading(VimooModularPipelineConfig, ModularLoadingTesterMixin):
    pass


class TestVimooModularPipelineWorkflow(VimooModularPipelineConfig, ModularWorkflowTesterMixin):
    pass


class TestVimooModularPipelineMemory(VimooModularPipelineConfig, ModularMemoryTesterMixin):
    pass


class TestVimooModularPipelineGuider(VimooModularPipelineConfig, ModularGuiderTesterMixin):
    pass
