# Copyright 2026 The HuggingFace Team. All rights reserved.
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

import numpy as np
import torch

from ...schedulers import FlowMatchEulerDiscreteScheduler, UniPCMultistepScheduler
from ...utils import logging
from ...utils.torch_utils import randn_tensor
from ..modular_pipeline import ModularPipelineBlocks, PipelineState
from ..modular_pipeline_utils import ComponentSpec, InputParam, OutputParam
from .modular_pipeline import VimooModularPipeline


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


class VimooTextInputStep(ModularPipelineBlocks):
    model_name = "vimoo"

    @property
    def description(self) -> str:
        return (
            "Input step that determines `batch_size` from the prompt embeddings and repeats the text conditioning "
            "`num_videos_per_prompt` times."
        )

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam.template(
                "num_images_per_prompt",
                name="num_videos_per_prompt",
                description="The number of videos to generate per prompt.",
            ),
            InputParam.template("prompt_embeds", description="Text embeddings used to guide the video generation."),
            InputParam(
                "prompt_embeds_2",
                type_hint=torch.Tensor,
                description="Glyph embeddings of the text to render in the video.",
            ),
            InputParam.template(
                "negative_prompt_embeds",
                description="Negative text embeddings used to guide the video generation.",
            ),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam(
                "batch_size",
                type_hint=int,
                description="Number of prompts; the model batch size is `batch_size * num_videos_per_prompt`.",
            ),
            OutputParam.template("prompt_embeds"),
            OutputParam(
                "prompt_embeds_2",
                type_hint=torch.Tensor,
                kwargs_type="denoiser_input_fields",
                description="The glyph embeddings of the text to render.",
            ),
            OutputParam.template("negative_prompt_embeds"),
        ]

    @torch.no_grad()
    def __call__(
        self, components: VimooModularPipeline, state: PipelineState
    ) -> tuple[VimooModularPipeline, PipelineState]:
        block_state = self.get_block_state(state)
        num_videos_per_prompt = block_state.num_videos_per_prompt

        block_state.batch_size = block_state.prompt_embeds.shape[0]
        block_state.prompt_embeds = block_state.prompt_embeds.repeat_interleave(num_videos_per_prompt, dim=0)
        if block_state.prompt_embeds_2 is not None:
            block_state.prompt_embeds_2 = block_state.prompt_embeds_2.repeat_interleave(num_videos_per_prompt, dim=0)
        if block_state.negative_prompt_embeds is not None:
            block_state.negative_prompt_embeds = block_state.negative_prompt_embeds.repeat_interleave(
                num_videos_per_prompt, dim=0
            )

        self.set_block_state(state, block_state)
        return components, state


class VimooImage2VideoInputStep(ModularPipelineBlocks):
    model_name = "vimoo"

    @property
    def description(self) -> str:
        return (
            "Input step that derives `height` and `width` from the first-frame latents and repeats the image "
            "embeddings to the model batch size."
        )

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam(
                "image_latents",
                required=True,
                type_hint=torch.Tensor,
                description="The normalized first-frame latents. Can be generated from the vae_encoder step.",
            ),
            InputParam(
                "image_embeds",
                required=True,
                type_hint=torch.Tensor,
                description="The SigLIP hidden states of the first frame. Can be generated from the image_encoder step.",
            ),
            InputParam.template(
                "num_images_per_prompt",
                name="num_videos_per_prompt",
                description="The number of videos to generate per prompt.",
            ),
            InputParam.template("batch_size", required=True, default=None),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam("height", type_hint=int, description="The height in pixels of the generated video."),
            OutputParam("width", type_hint=int, description="The width in pixels of the generated video."),
            OutputParam(
                "image_embeds",
                type_hint=torch.Tensor,
                description="The SigLIP hidden states of the first frame, repeated to the model batch size.",
            ),
        ]

    @torch.no_grad()
    def __call__(
        self, components: VimooModularPipeline, state: PipelineState
    ) -> tuple[VimooModularPipeline, PipelineState]:
        block_state = self.get_block_state(state)

        latent_height, latent_width = block_state.image_latents.shape[-2:]
        block_state.height = latent_height * components.vae_scale_factor_spatial
        block_state.width = latent_width * components.vae_scale_factor_spatial

        batch_size = block_state.batch_size * block_state.num_videos_per_prompt
        image_embeds = block_state.image_embeds
        if batch_size % image_embeds.shape[0] != 0:
            raise ValueError(
                f"The batch size of `image_embeds` ({image_embeds.shape[0]}) has to divide the model batch size "
                f"({batch_size})."
            )
        block_state.image_embeds = image_embeds.repeat_interleave(batch_size // image_embeds.shape[0], dim=0)

        self.set_block_state(state, block_state)
        return components, state


class VimooSetTimestepsStep(ModularPipelineBlocks):
    model_name = "vimoo"

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [ComponentSpec("scheduler", UniPCMultistepScheduler)]

    @property
    def description(self) -> str:
        return "Step that sets the scheduler's timesteps for text-to-video inference."

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam.template("num_inference_steps", default=50),
            InputParam.template("sigmas"),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam("timesteps", type_hint=torch.Tensor, description="The timesteps to denoise over."),
            OutputParam("num_inference_steps", type_hint=int, description="The number of denoising steps."),
        ]

    @torch.no_grad()
    def __call__(
        self, components: VimooModularPipeline, state: PipelineState
    ) -> tuple[VimooModularPipeline, PipelineState]:
        block_state = self.get_block_state(state)
        device = components._execution_device
        scheduler = components.scheduler

        # Vimoo text-to-video shifts its sigmas twice. The sigmas are uniformly spaced from the largest training sigma
        # after the flow shift down to (excluding) 0, and the scheduler then shifts them again.
        sigmas = block_state.sigmas
        if sigmas is None:
            shift = scheduler.config.flow_shift
            sigma_max = torch.tensor(
                1.0 - 1.0 / scheduler.config.num_train_timesteps, dtype=torch.float32, device="cpu"
            )
            sigma_max = shift * sigma_max / (1 + (shift - 1) * sigma_max)
            sigmas = np.linspace(sigma_max.item(), 0.0, block_state.num_inference_steps + 1)[:-1]
        scheduler.set_timesteps(sigmas=np.asarray(sigmas, dtype=np.float64), device=device)
        block_state.timesteps = scheduler.timesteps
        block_state.num_inference_steps = len(block_state.timesteps)

        self.set_block_state(state, block_state)
        return components, state


class VimooImage2VideoSetTimestepsStep(ModularPipelineBlocks):
    model_name = "vimoo"

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [ComponentSpec("scheduler_i2v", FlowMatchEulerDiscreteScheduler)]

    @property
    def description(self) -> str:
        return "Step that sets the scheduler's timesteps for image-to-video inference."

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam.template("num_inference_steps", default=50),
            InputParam.template("sigmas"),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam("timesteps", type_hint=torch.Tensor, description="The timesteps to denoise over."),
            OutputParam("num_inference_steps", type_hint=int, description="The number of denoising steps."),
        ]

    @torch.no_grad()
    def __call__(
        self, components: VimooModularPipeline, state: PipelineState
    ) -> tuple[VimooModularPipeline, PipelineState]:
        block_state = self.get_block_state(state)
        device = components._execution_device
        scheduler = components.scheduler_i2v

        # Vimoo image-to-video samples on uniformly spaced sigmas from 1 down to (excluding) 0, then shifted by the
        # scheduler.
        sigmas = block_state.sigmas
        if sigmas is None:
            sigmas = torch.linspace(1.0, 0.0, block_state.num_inference_steps + 1, dtype=torch.float32, device="cpu")[
                :-1
            ].numpy()
        scheduler.set_timesteps(sigmas=sigmas, device=device)
        block_state.timesteps = scheduler.timesteps
        block_state.num_inference_steps = len(block_state.timesteps)

        self.set_block_state(state, block_state)
        return components, state


class VimooPrepareLatentsStep(ModularPipelineBlocks):
    model_name = "vimoo"

    @property
    def description(self) -> str:
        return "Prepare latents step that prepares the initial noise latents for video generation."

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam.template("height", description="The height in pixels of the generated video, 720 by default."),
            InputParam.template("width", description="The width in pixels of the generated video, 1280 by default."),
            InputParam(
                "num_frames",
                type_hint=int,
                default=121,
                description="Number of video frames to generate, of the form `4 * n + 1`.",
            ),
            InputParam.template(
                "latents", description="Pre-generated noisy latents to use as inputs for video generation."
            ),
            InputParam.template(
                "num_images_per_prompt",
                name="num_videos_per_prompt",
                description="The number of videos to generate per prompt.",
            ),
            InputParam.template("generator"),
            InputParam.template("batch_size", required=True, default=None),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam(
                "latents", type_hint=torch.Tensor, description="The initial float32 noise latents to denoise."
            ),
        ]

    @staticmethod
    def check_inputs(components, height, width, num_frames):
        if height % components.vae_scale_factor_spatial != 0 or width % components.vae_scale_factor_spatial != 0:
            raise ValueError(
                f"`height` and `width` have to be divisible by {components.vae_scale_factor_spatial} but are {height} "
                f"and {width}."
            )
        if (num_frames - 1) % components.vae_scale_factor_temporal != 0:
            raise ValueError(
                f"`num_frames - 1` has to be divisible by {components.vae_scale_factor_temporal}, got {num_frames}."
            )

    @torch.no_grad()
    def __call__(
        self, components: VimooModularPipeline, state: PipelineState
    ) -> tuple[VimooModularPipeline, PipelineState]:
        block_state = self.get_block_state(state)
        block_state.height = block_state.height or components.default_height
        block_state.width = block_state.width or components.default_width
        self.check_inputs(components, block_state.height, block_state.width, block_state.num_frames)
        device = components._execution_device
        # The latents stay in float32 across the denoising loop and are cast to the transformer dtype per step.
        dtype = torch.float32

        batch_size = block_state.batch_size * block_state.num_videos_per_prompt
        shape = (
            batch_size,
            components.num_channels_latents,
            (block_state.num_frames - 1) // components.vae_scale_factor_temporal + 1,
            block_state.height // components.vae_scale_factor_spatial,
            block_state.width // components.vae_scale_factor_spatial,
        )

        if block_state.latents is not None:
            if block_state.latents.shape != shape:
                raise ValueError(f"`latents` should have shape {shape}, but got {tuple(block_state.latents.shape)}.")
            block_state.latents = block_state.latents.to(device=device, dtype=dtype)
        else:
            if isinstance(block_state.generator, list) and len(block_state.generator) != batch_size:
                raise ValueError(
                    f"You have passed a list of generators of length {len(block_state.generator)}, but requested an "
                    f"effective batch size of {batch_size}. Make sure the batch size matches the length of the "
                    "generators."
                )
            block_state.latents = randn_tensor(shape, generator=block_state.generator, device=device, dtype=dtype)

        self.set_block_state(state, block_state)
        return components, state


class VimooPrepareConditionLatentsStep(ModularPipelineBlocks):
    model_name = "vimoo"

    @property
    def description(self) -> str:
        return "Prepare the conditioning latents for text-to-video: empty conditioning latents and mask."

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam("latents", required=True, type_hint=torch.Tensor, description="The initial noise latents."),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam(
                "condition_latents",
                type_hint=torch.Tensor,
                description=(
                    "The conditioning latents and the conditioning mask stacked along channels, concatenated to the "
                    "noisy latents at every denoising step."
                ),
            ),
        ]

    @torch.no_grad()
    def __call__(
        self, components: VimooModularPipeline, state: PipelineState
    ) -> tuple[VimooModularPipeline, PipelineState]:
        block_state = self.get_block_state(state)
        batch_size, num_channels, num_frames, height, width = block_state.latents.shape
        block_state.condition_latents = block_state.latents.new_zeros(
            batch_size, num_channels + 1, num_frames, height, width
        )

        self.set_block_state(state, block_state)
        return components, state


class VimooImage2VideoPrepareConditionLatentsStep(ModularPipelineBlocks):
    model_name = "vimoo"

    @property
    def description(self) -> str:
        return (
            "Prepare the conditioning latents for image-to-video: the first-frame latents in the first latent frame, "
            "and a mask marking that frame as given."
        )

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam("latents", required=True, type_hint=torch.Tensor, description="The initial noise latents."),
            InputParam(
                "image_latents",
                required=True,
                type_hint=torch.Tensor,
                description="The normalized first-frame latents. Can be generated from the vae_encoder step.",
            ),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam(
                "condition_latents",
                type_hint=torch.Tensor,
                description=(
                    "The conditioning latents and the conditioning mask stacked along channels, concatenated to the "
                    "noisy latents at every denoising step."
                ),
            ),
            OutputParam(
                "first_frame_noise",
                type_hint=torch.Tensor,
                description="The initial noise of the first latent frame, used to re-noise the first-frame latents.",
            ),
        ]

    @torch.no_grad()
    def __call__(
        self, components: VimooModularPipeline, state: PipelineState
    ) -> tuple[VimooModularPipeline, PipelineState]:
        block_state = self.get_block_state(state)
        latents = block_state.latents
        batch_size, num_channels, num_frames, height, width = latents.shape

        image_latents = block_state.image_latents.to(device=latents.device, dtype=latents.dtype)
        if image_latents.shape[0] != batch_size:
            if batch_size % image_latents.shape[0] != 0:
                raise ValueError(
                    f"The batch size of `image_latents` ({image_latents.shape[0]}) has to divide the batch size of "
                    f"`latents` ({batch_size})."
                )
            image_latents = image_latents.repeat_interleave(batch_size // image_latents.shape[0], dim=0)

        condition_latents = latents.new_zeros(batch_size, num_channels + 1, num_frames, height, width)
        condition_latents[:, :num_channels, :1] = image_latents
        condition_latents[:, num_channels:, :1] = 1.0
        block_state.condition_latents = condition_latents
        block_state.first_frame_noise = latents[:, :, :1].clone()

        self.set_block_state(state, block_state)
        return components, state


class VimooLiteSetTimestepsStep(ModularPipelineBlocks):
    model_name = "vimoo-lite"
    # The standard deviation of the logit-normal distribution the default sigmas are quantiles of.
    schedule_std = 2.5

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [ComponentSpec("scheduler", FlowMatchEulerDiscreteScheduler)]

    @property
    def description(self) -> str:
        return "Step that sets the scheduler's timesteps for Vimoo Lite inference."

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam.template("num_inference_steps", default=50),
            InputParam.template("sigmas"),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam("timesteps", type_hint=torch.Tensor, description="The timesteps to denoise over."),
            OutputParam("num_inference_steps", type_hint=int, description="The number of denoising steps."),
        ]

    @torch.no_grad()
    def __call__(
        self, components: VimooModularPipeline, state: PipelineState
    ) -> tuple[VimooModularPipeline, PipelineState]:
        block_state = self.get_block_state(state)
        device = components._execution_device
        scheduler = components.scheduler

        # Vimoo Lite samples on evenly spaced quantiles of a logit-normal distribution, from 1 down to (excluding) 0,
        # then shifted by the scheduler.
        sigmas = block_state.sigmas
        if sigmas is None:
            quantiles = torch.linspace(1.0, 0.0, block_state.num_inference_steps + 1, dtype=torch.float64)[:-1]
            sigmas = torch.sigmoid(self.schedule_std * torch.special.ndtri(quantiles)).numpy()
        scheduler.set_timesteps(sigmas=sigmas, device=device)
        block_state.timesteps = scheduler.timesteps
        block_state.num_inference_steps = len(block_state.timesteps)

        self.set_block_state(state, block_state)
        return components, state


class VimooLiteImage2VideoAnchorStep(ModularPipelineBlocks):
    model_name = "vimoo-lite"

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [ComponentSpec("scheduler", FlowMatchEulerDiscreteScheduler)]

    @property
    def description(self) -> str:
        return (
            "Step that anchors the first latent frame for Vimoo Lite image-to-video: the frame is set to the "
            "first-frame latents at the low noise level `i2v_anchor_tau`, which it keeps over the denoising loop."
        )

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam("latents", required=True, type_hint=torch.Tensor, description="The initial noise latents."),
            InputParam(
                "condition_latents",
                required=True,
                type_hint=torch.Tensor,
                description="The conditioning latents and mask. Can be generated from a prepare condition step.",
            ),
            InputParam(
                "first_frame_noise",
                required=True,
                type_hint=torch.Tensor,
                description="The initial noise of the first latent frame. Can be generated from a prepare condition step.",
            ),
            InputParam(
                "i2v_anchor_tau",
                type_hint=float,
                default=0.001,
                description="The noise level in `[0, 1]` the first latent frame is kept at while denoising.",
            ),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam(
                "latents",
                type_hint=torch.Tensor,
                description="The initial latents, with the first latent frame set to the noised first-frame latents.",
            ),
            OutputParam(
                "first_frame_timestep",
                type_hint=torch.Tensor,
                description="The timestep of the first latent frame, of shape `(batch_size,)`.",
            ),
        ]

    @torch.no_grad()
    def __call__(
        self, components: VimooModularPipeline, state: PipelineState
    ) -> tuple[VimooModularPipeline, PipelineState]:
        block_state = self.get_block_state(state)
        tau = block_state.i2v_anchor_tau
        if not 0.0 <= tau <= 1.0:
            raise ValueError(f"`i2v_anchor_tau` has to be in [0, 1], got {tau}.")

        latents = block_state.latents
        image_latents = block_state.condition_latents[:, : latents.shape[1], :1]
        first_frame = (1 - tau) * image_latents + tau * block_state.first_frame_noise
        block_state.latents = torch.cat([first_frame, latents[:, :, 1:]], dim=2)
        block_state.first_frame_timestep = latents.new_full(
            (latents.shape[0],), tau * components.scheduler.config.num_train_timesteps
        )

        self.set_block_state(state, block_state)
        return components, state
