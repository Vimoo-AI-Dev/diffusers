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

import torch

from ...configuration_utils import FrozenDict
from ...guiders import ClassifierFreeGuidance
from ...models import VimooTransformer3DModel
from ...schedulers import FlowMatchEulerDiscreteScheduler, UniPCMultistepScheduler
from ...utils import logging
from ..modular_pipeline import (
    BlockState,
    LoopSequentialPipelineBlocks,
    ModularPipelineBlocks,
    PipelineState,
)
from ..modular_pipeline_utils import ComponentSpec, InputParam, OutputParam
from .modular_pipeline import VimooModularPipeline


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


class VimooLoopBeforeDenoiser(ModularPipelineBlocks):
    model_name = "vimoo"

    @property
    def description(self) -> str:
        return (
            "Step within the denoising loop that stacks the conditioning latents onto the noisy latents. "
            "This block should be used to compose the `sub_blocks` attribute of a `LoopSequentialPipelineBlocks` "
            "object (e.g. `VimooDenoiseLoopWrapper`)"
        )

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam("latents", required=True, type_hint=torch.Tensor, description="The latents to denoise."),
            InputParam(
                "condition_latents",
                required=True,
                type_hint=torch.Tensor,
                description="The conditioning latents and mask. Can be generated from a prepare condition step.",
            ),
        ]

    @torch.no_grad()
    def __call__(
        self, components: VimooModularPipeline, block_state: BlockState, i: int, t: torch.Tensor
    ) -> tuple[VimooModularPipeline, BlockState]:
        block_state.latent_model_input = torch.cat([block_state.latents, block_state.condition_latents], dim=1)
        return components, block_state


class VimooLoopDenoiser(ModularPipelineBlocks):
    model_name = "vimoo"

    @property
    def description(self) -> str:
        return (
            "Step within the denoising loop that predicts the velocity with guidance for text-to-video. "
            "This block should be used to compose the `sub_blocks` attribute of a `LoopSequentialPipelineBlocks` "
            "object (e.g. `VimooDenoiseLoopWrapper`)"
        )

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [
            ComponentSpec(
                "guider",
                ClassifierFreeGuidance,
                config=FrozenDict({"guidance_scale": 4.5, "guidance_rescale": 1.2}),
                default_creation_method="from_config",
            ),
            ComponentSpec("transformer", VimooTransformer3DModel),
        ]

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam.template("attention_kwargs"),
            InputParam(
                "num_inference_steps",
                required=True,
                type_hint=int,
                description="The number of denoising steps. Can be generated in set_timesteps step.",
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
            InputParam(
                "fps",
                type_hint=float,
                default=24.0,
                description="The frame rate of the generated video.",
            ),
        ]

    @torch.no_grad()
    def __call__(
        self, components: VimooModularPipeline, block_state: BlockState, i: int, t: torch.Tensor
    ) -> tuple[VimooModularPipeline, BlockState]:
        dtype = components.transformer.dtype
        latent_model_input = block_state.latent_model_input.to(dtype)
        timestep = t.expand(latent_model_input.shape[0])

        # Only the prompt has glyph embeddings.
        guider_inputs = {
            "encoder_hidden_states": (block_state.prompt_embeds, block_state.negative_prompt_embeds),
            "encoder_hidden_states_2": (block_state.prompt_embeds_2, None),
        }

        components.guider.set_state(step=i, num_inference_steps=block_state.num_inference_steps, timestep=t)
        if components.guider.num_conditions > 1 and block_state.negative_prompt_embeds is None:
            raise ValueError("`negative_prompt_embeds` is required when classifier-free guidance is enabled.")
        guider_state = components.guider.prepare_inputs(guider_inputs)

        for guider_state_batch in guider_state:
            components.guider.prepare_models(components.transformer)
            try:
                cond_kwargs = {input_name: getattr(guider_state_batch, input_name) for input_name in guider_inputs}
                cond_kwargs["encoder_hidden_states"] = cond_kwargs["encoder_hidden_states"].to(latent_model_input)
                if cond_kwargs["encoder_hidden_states_2"] is not None:
                    cond_kwargs["encoder_hidden_states_2"] = cond_kwargs["encoder_hidden_states_2"].to(
                        latent_model_input
                    )

                context_name = getattr(guider_state_batch, components.guider._identifier_key)
                with components.transformer.cache_context(context_name, timestep=t):
                    guider_state_batch.noise_pred = components.transformer(
                        hidden_states=latent_model_input,
                        timestep=timestep,
                        fps=block_state.fps,
                        attention_kwargs=block_state.attention_kwargs,
                        return_dict=False,
                        **cond_kwargs,
                    )[0]
            finally:
                components.guider.cleanup_models(components.transformer)

        block_state.noise_pred = components.guider(guider_state).pred
        return components, block_state


class VimooImage2VideoLoopDenoiser(ModularPipelineBlocks):
    model_name = "vimoo"

    @property
    def description(self) -> str:
        return (
            "Step within the denoising loop that predicts the velocity with guidance for image-to-video. "
            "This block should be used to compose the `sub_blocks` attribute of a `LoopSequentialPipelineBlocks` "
            "object (e.g. `VimooDenoiseLoopWrapper`)"
        )

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [
            ComponentSpec(
                "guider_i2v",
                ClassifierFreeGuidance,
                config=FrozenDict({"guidance_scale": 3.0, "guidance_rescale": 0.5}),
                default_creation_method="from_config",
            ),
            ComponentSpec("transformer_i2v", VimooTransformer3DModel),
        ]

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam.template("attention_kwargs"),
            InputParam(
                "num_inference_steps",
                required=True,
                type_hint=int,
                description="The number of denoising steps. Can be generated in set_timesteps step.",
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
            InputParam(
                "image_embeds",
                required=True,
                type_hint=torch.Tensor,
                description="The SigLIP hidden states of the first frame. Can be generated from the image_encoder step.",
            ),
            InputParam(
                "fps",
                type_hint=float,
                default=24.0,
                description="The frame rate of the generated video.",
            ),
        ]

    @torch.no_grad()
    def __call__(
        self, components: VimooModularPipeline, block_state: BlockState, i: int, t: torch.Tensor
    ) -> tuple[VimooModularPipeline, BlockState]:
        dtype = components.transformer_i2v.dtype
        latent_model_input = block_state.latent_model_input.to(dtype)
        timestep = t.expand(latent_model_input.shape[0])

        # Only the prompt has glyph embeddings. The image embeddings condition both predictions.
        guider_inputs = {
            "encoder_hidden_states": (block_state.prompt_embeds, block_state.negative_prompt_embeds),
            "encoder_hidden_states_2": (block_state.prompt_embeds_2, None),
        }

        components.guider_i2v.set_state(step=i, num_inference_steps=block_state.num_inference_steps, timestep=t)
        if components.guider_i2v.num_conditions > 1 and block_state.negative_prompt_embeds is None:
            raise ValueError("`negative_prompt_embeds` is required when classifier-free guidance is enabled.")
        guider_state = components.guider_i2v.prepare_inputs(guider_inputs)

        for guider_state_batch in guider_state:
            components.guider_i2v.prepare_models(components.transformer_i2v)
            try:
                cond_kwargs = {input_name: getattr(guider_state_batch, input_name) for input_name in guider_inputs}
                cond_kwargs["encoder_hidden_states"] = cond_kwargs["encoder_hidden_states"].to(latent_model_input)
                if cond_kwargs["encoder_hidden_states_2"] is not None:
                    cond_kwargs["encoder_hidden_states_2"] = cond_kwargs["encoder_hidden_states_2"].to(
                        latent_model_input
                    )

                context_name = getattr(guider_state_batch, components.guider_i2v._identifier_key)
                with components.transformer_i2v.cache_context(context_name, timestep=t):
                    guider_state_batch.noise_pred = components.transformer_i2v(
                        hidden_states=latent_model_input,
                        timestep=timestep,
                        image_embeds=block_state.image_embeds.to(latent_model_input),
                        fps=block_state.fps,
                        attention_kwargs=block_state.attention_kwargs,
                        return_dict=False,
                        **cond_kwargs,
                    )[0]
            finally:
                components.guider_i2v.cleanup_models(components.transformer_i2v)

        block_state.noise_pred = components.guider_i2v(guider_state).pred
        return components, block_state


class VimooLoopAfterDenoiser(ModularPipelineBlocks):
    model_name = "vimoo"

    @property
    def description(self) -> str:
        return (
            "Step within the denoising loop that updates the latents with the scheduler for text-to-video. "
            "This block should be used to compose the `sub_blocks` attribute of a `LoopSequentialPipelineBlocks` "
            "object (e.g. `VimooDenoiseLoopWrapper`)"
        )

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [ComponentSpec("scheduler", UniPCMultistepScheduler)]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [OutputParam("latents", type_hint=torch.Tensor, description="The latents after this denoising step.")]

    @torch.no_grad()
    def __call__(
        self, components: VimooModularPipeline, block_state: BlockState, i: int, t: torch.Tensor
    ) -> tuple[VimooModularPipeline, BlockState]:
        # Keep the scheduler step in float32 for numerical stability across the denoising loop.
        block_state.latents = components.scheduler.step(
            block_state.noise_pred.float(), t, block_state.latents, return_dict=False
        )[0]
        return components, block_state


class VimooImage2VideoLoopAfterDenoiser(ModularPipelineBlocks):
    model_name = "vimoo"

    @property
    def description(self) -> str:
        return (
            "Step within the denoising loop that updates the latents with the scheduler for image-to-video and resets "
            "the first latent frame to the first-frame latents. "
            "This block should be used to compose the `sub_blocks` attribute of a `LoopSequentialPipelineBlocks` "
            "object (e.g. `VimooDenoiseLoopWrapper`)"
        )

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [ComponentSpec("scheduler_i2v", FlowMatchEulerDiscreteScheduler)]

    @property
    def inputs(self) -> list[InputParam]:
        return [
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
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [OutputParam("latents", type_hint=torch.Tensor, description="The latents after this denoising step.")]

    @torch.no_grad()
    def __call__(
        self, components: VimooModularPipeline, block_state: BlockState, i: int, t: torch.Tensor
    ) -> tuple[VimooModularPipeline, BlockState]:
        scheduler = components.scheduler_i2v
        # Vimoo keeps the latents in float32 across the loop, so the prediction is upcast first.
        latents = scheduler.step(block_state.noise_pred.float(), t, block_state.latents, return_dict=False)[0]

        # The first latent frame is given: it is set to the first-frame latents, noised to the sigma the step ends at.
        sigma = scheduler.sigmas[scheduler.step_index].to(latents)
        image_latents = block_state.condition_latents[:, : latents.shape[1], :1]
        latents[:, :, :1] = (1 - sigma) * image_latents + sigma * block_state.first_frame_noise
        block_state.latents = latents
        return components, block_state


class VimooDenoiseLoopWrapper(LoopSequentialPipelineBlocks):
    model_name = "vimoo"

    @property
    def description(self) -> str:
        return (
            "Pipeline block that iteratively denoises the latents over `timesteps`. "
            "The specific steps within each iteration can be customized with `sub_blocks` attribute"
        )

    @property
    def loop_inputs(self) -> list[InputParam]:
        return [
            InputParam(
                "timesteps",
                required=True,
                type_hint=torch.Tensor,
                description="The timesteps to denoise over. Can be generated in set_timesteps step.",
            ),
            InputParam(
                "num_inference_steps",
                required=True,
                type_hint=int,
                description="The number of denoising steps. Can be generated in set_timesteps step.",
            ),
        ]

    @torch.no_grad()
    def __call__(
        self, components: VimooModularPipeline, state: PipelineState
    ) -> tuple[VimooModularPipeline, PipelineState]:
        block_state = self.get_block_state(state)

        with self.progress_bar(total=block_state.num_inference_steps) as progress_bar:
            for i, t in enumerate(block_state.timesteps):
                components, block_state = self.loop_step(components, block_state, i=i, t=t)
                progress_bar.update()

        self.set_block_state(state, block_state)
        return components, state


class VimooDenoiseStep(VimooDenoiseLoopWrapper):
    block_classes = [VimooLoopBeforeDenoiser, VimooLoopDenoiser, VimooLoopAfterDenoiser]
    block_names = ["before_denoiser", "denoiser", "after_denoiser"]

    @property
    def description(self) -> str:
        return (
            "Denoise step that iteratively denoises the latents for text-to-video.\n"
            "Its loop logic is defined in `VimooDenoiseLoopWrapper.__call__` method.\n"
            "At each iteration, it runs blocks defined in `sub_blocks` sequentially:\n"
            " - `VimooLoopBeforeDenoiser`\n"
            " - `VimooLoopDenoiser`\n"
            " - `VimooLoopAfterDenoiser`"
        )


class VimooImage2VideoDenoiseStep(VimooDenoiseLoopWrapper):
    block_classes = [VimooLoopBeforeDenoiser, VimooImage2VideoLoopDenoiser, VimooImage2VideoLoopAfterDenoiser]
    block_names = ["before_denoiser", "denoiser", "after_denoiser"]

    @property
    def description(self) -> str:
        return (
            "Denoise step that iteratively denoises the latents for image-to-video.\n"
            "Its loop logic is defined in `VimooDenoiseLoopWrapper.__call__` method.\n"
            "At each iteration, it runs blocks defined in `sub_blocks` sequentially:\n"
            " - `VimooLoopBeforeDenoiser`\n"
            " - `VimooImage2VideoLoopDenoiser`\n"
            " - `VimooImage2VideoLoopAfterDenoiser`"
        )
