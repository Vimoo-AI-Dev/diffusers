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

import re

import PIL.Image
import torch
from transformers import (
    ByT5Tokenizer,
    Qwen2_5_VLTextModel,
    Qwen2Tokenizer,
    SiglipImageProcessor,
    SiglipVisionModel,
    T5EncoderModel,
)

from ...configuration_utils import FrozenDict
from ...models import AutoencoderKLWan
from ...utils import logging
from ...video_processor import VideoProcessor
from ..modular_pipeline import ModularPipelineBlocks, PipelineState
from ..modular_pipeline_utils import ComponentSpec, InputParam, OutputParam
from .modular_pipeline import VimooModularPipeline


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


# The negative prompt Vimoo 1.0 text-to-video was released with.
VIMOO_DEFAULT_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, overall gray, "
    "worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, extra arms, extra hands, "
    "extra limbs, missing limbs, fused fingers, fused limbs, poorly drawn hands, poorly drawn faces, deformed, "
    "disfigured, misshapen limbs, twisted body, distorted limbs, contorted pose, broken anatomy, blurry face, blurry "
    "body, motion blur, ghosting, afterimage, melting face, warped features, duplicated person, cloned character, "
    "repeated subject, two identical people, extra person, person appearing out of nowhere, identical faces on "
    "different people, same face repeated, morphing body, changing identity, shapeshifting subject, object "
    "transforming, inconsistent character, many people in the background, three legs, still picture, messy "
    "background, walking backwards, distorted, artifacts, oversmooth, painting, cartoon."
)

# The negative prompt Vimoo 1.0 image-to-video was released with.
VIMOO_I2V_DEFAULT_NEGATIVE_PROMPT = (
    "静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，"
    "画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，"
    "背景人很多，倒着走,static, blurry details, subtitles, style, painting, still image, grayish overall tone, worst "
    "quality, low quality, JPEG artifacts, ugly, mutilated, extra fingers, poorly drawn hands, poorly drawn face, "
    "deformed, disfigured, malformed limbs, fused fingers, motionless scene, cluttered background, three legs, many "
    "people in the background, walking backwards"
)

# The negative prompt Vimoo 1.0 Lite was released with, for both text-to-video and image-to-video.
VIMOO_LITE_DEFAULT_NEGATIVE_PROMPT = (
    "oversaturated colors, overexposed, static, blurry details, subtitles, style, artwork, painting, still image, "
    "grayish overall tone, worst quality, low quality, JPEG artifacts, ugly, mutilated, extra fingers, poorly drawn "
    "hands, poorly drawn face, deformed, disfigured, malformed limbs, fused fingers, motionless scene, cluttered "
    "background, three legs, many people in the background, walking backwards"
)


def get_vimoo_prompt_embeds(
    text_encoder: Qwen2_5_VLTextModel,
    tokenizer: Qwen2Tokenizer,
    prompt: str,
    system_message: str,
    num_hidden_layers_to_skip: int,
    max_sequence_length: int,
    device: torch.device,
) -> torch.Tensor:
    if max_sequence_length < 1:
        raise ValueError(f"`max_sequence_length` must be positive, got {max_sequence_length}.")
    # An empty prompt is encoded as a single space.
    messages = [{"role": "system", "content": system_message}, {"role": "user", "content": prompt or " "}]

    # Vimoo conditions on the tokens after the `<|im_start|>user\n` header: the prompt and the assistant header after it.
    header_ids = tokenizer("<|im_start|>user\n", add_special_tokens=False).input_ids
    input_ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True
    ).input_ids
    crop_start = next(
        (i + len(header_ids) for i in range(len(input_ids)) if input_ids[i : i + len(header_ids)] == header_ids),
        None,
    )
    if crop_start is None:
        raise ValueError("The tokenizer chat template must include the Qwen user header.")
    input_ids = torch.tensor([input_ids[: crop_start + max_sequence_length]], device=device)

    prompt_embeds = text_encoder(input_ids=input_ids, output_hidden_states=True).hidden_states[
        -(num_hidden_layers_to_skip + 1)
    ]
    return prompt_embeds[:, crop_start:]


def _extract_glyph_texts(prompt: str) -> list[str]:
    # The text to render in the video is the text the prompt puts in double quotes.
    glyph_texts = re.findall(r'"(.*?)"|“(.*?)”', prompt)
    return list(dict.fromkeys(straight or curly for straight, curly in glyph_texts))


def get_vimoo_glyph_prompt_embeds(
    text_encoder: T5EncoderModel,
    tokenizer: ByT5Tokenizer,
    prompt: str,
    device: torch.device,
) -> torch.Tensor | None:
    glyph_texts = _extract_glyph_texts(prompt)
    if not glyph_texts:
        return None

    glyph_prompt = "".join(f'Text "{text}". ' for text in glyph_texts)
    input_ids = tokenizer(glyph_prompt, truncation=True, max_length=256, return_tensors="pt").input_ids.to(device)
    return text_encoder(input_ids=input_ids)[0]


class VimooTextEncoderStep(ModularPipelineBlocks):
    model_name = "vimoo"
    default_negative_prompt = VIMOO_DEFAULT_NEGATIVE_PROMPT

    @property
    def description(self) -> str:
        return (
            "Text encoder step for text-to-video that encodes the prompt and the negative prompt with Qwen2.5-VL, and "
            "optionally encodes quoted text to render in the video with ByT5 when `text_encoder_2` and `tokenizer_2` "
            "are loaded."
        )

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [
            ComponentSpec("text_encoder", Qwen2_5_VLTextModel),
            ComponentSpec("tokenizer", Qwen2Tokenizer),
            ComponentSpec(
                "text_encoder_2",
                T5EncoderModel,
                description="Optional ByT5 encoder for rendering quoted text in the video.",
            ),
            ComponentSpec(
                "tokenizer_2",
                ByT5Tokenizer,
                description="Optional ByT5 tokenizer paired with `text_encoder_2`.",
            ),
        ]

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam.template(
                "prompt",
                description=(
                    "The prompt to guide generation, a single string. Text in double quotes is rendered in the video."
                ),
            ),
            InputParam.template(
                "negative_prompt",
                description=(
                    "The prompt not to guide generation, a single string. When none is passed, Vimoo's default negative "
                    "prompt for the workflow is used."
                ),
            ),
            InputParam.template("max_sequence_length", default=1000),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam.template("prompt_embeds"),
            OutputParam(
                "prompt_embeds_2",
                type_hint=torch.Tensor,
                kwargs_type="denoiser_input_fields",
                description="The glyph embeddings of the text to render, `None` when the prompt quotes no text.",
            ),
            OutputParam.template("negative_prompt_embeds"),
        ]

    @staticmethod
    def check_inputs(prompt, negative_prompt):
        # Every prompt is its own attention sequence without padding, so a call takes a single prompt.
        if not isinstance(prompt, str):
            raise ValueError(f"`prompt` must be a single string, got {type(prompt)}.")
        if negative_prompt is not None and not isinstance(negative_prompt, str):
            raise ValueError(f"`negative_prompt` must be a single string, got {type(negative_prompt)}.")

    @torch.no_grad()
    def __call__(
        self, components: VimooModularPipeline, state: PipelineState
    ) -> tuple[VimooModularPipeline, PipelineState]:
        block_state = self.get_block_state(state)
        self.check_inputs(block_state.prompt, block_state.negative_prompt)
        device = components._execution_device

        negative_prompt = block_state.negative_prompt
        if negative_prompt is None:
            negative_prompt = self.default_negative_prompt

        block_state.prompt_embeds = get_vimoo_prompt_embeds(
            components.text_encoder,
            components.tokenizer,
            block_state.prompt,
            system_message=components.system_message,
            num_hidden_layers_to_skip=components.text_encoder_num_hidden_layers_to_skip,
            max_sequence_length=block_state.max_sequence_length,
            device=device,
        )
        block_state.negative_prompt_embeds = get_vimoo_prompt_embeds(
            components.text_encoder,
            components.tokenizer,
            negative_prompt,
            system_message=components.system_message,
            num_hidden_layers_to_skip=components.text_encoder_num_hidden_layers_to_skip,
            max_sequence_length=block_state.max_sequence_length,
            device=device,
        )
        # Only the prompt has glyph embeddings, the negative prompt never renders text.
        text_encoder_2 = getattr(components, "text_encoder_2", None)
        tokenizer_2 = getattr(components, "tokenizer_2", None)
        if text_encoder_2 is not None and tokenizer_2 is not None:
            block_state.prompt_embeds_2 = get_vimoo_glyph_prompt_embeds(
                text_encoder_2, tokenizer_2, block_state.prompt, device=device
            )
        else:
            if _extract_glyph_texts(block_state.prompt):
                logger.warning(
                    "The prompt contains quoted text for glyph rendering, but `text_encoder_2` and/or `tokenizer_2` "
                    "are not loaded. Continuing without ByT5 glyph conditioning; attach them via "
                    "`pipe.update_components(text_encoder_2=..., tokenizer_2=...)` to enable glyph rendering."
                )
            block_state.prompt_embeds_2 = None

        self.set_block_state(state, block_state)
        return components, state


class VimooImage2VideoTextEncoderStep(VimooTextEncoderStep):
    default_negative_prompt = VIMOO_I2V_DEFAULT_NEGATIVE_PROMPT

    @property
    def description(self) -> str:
        return (
            "Text encoder step for image-to-video that encodes the prompt and the negative prompt with Qwen2.5-VL, and "
            "optionally encodes quoted text to render in the video with ByT5 when `text_encoder_2` and `tokenizer_2` "
            "are loaded."
        )


class VimooLiteTextEncoderStep(VimooTextEncoderStep):
    model_name = "vimoo-lite"
    default_negative_prompt = VIMOO_LITE_DEFAULT_NEGATIVE_PROMPT

    @property
    def description(self) -> str:
        return (
            "Text encoder step for Vimoo Lite that encodes the prompt and the negative prompt with Qwen2.5-VL, and "
            "optionally encodes quoted text to render in the video with ByT5 when `text_encoder_2` and `tokenizer_2` "
            "are loaded."
        )

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam.template("max_sequence_length", default=1400) if param.name == "max_sequence_length" else param
            for param in super().inputs
        ]


def resize_and_center_crop(image: PIL.Image.Image, height: int, width: int) -> PIL.Image.Image:
    r"""Scale the image to cover the `(height, width)` canvas, rounding its size, and center crop it."""
    image = image.convert("RGB")
    scale = max(width / image.width, height / image.height)
    image = image.resize((round(image.width * scale), round(image.height * scale)), resample=PIL.Image.LANCZOS)
    left, top = round((image.width - width) / 2), round((image.height - height) / 2)
    return image.crop((left, top, left + width, top + height))


class VimooVaeEncoderStep(ModularPipelineBlocks):
    model_name = "vimoo"

    @property
    def description(self) -> str:
        return (
            "VAE encoder step that resizes and center-crops the first frame onto the target canvas and encodes it into "
            "normalized image latents."
        )

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [
            ComponentSpec("vae", AutoencoderKLWan),
            ComponentSpec(
                "video_processor",
                VideoProcessor,
                config=FrozenDict({"vae_scale_factor": 16}),
                default_creation_method="from_config",
            ),
        ]

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam.template(
                "image", required=True, type_hint=PIL.Image.Image, description="The first frame, a single image."
            ),
            InputParam.template("height", description="The height in pixels of the generated video, 720 by default."),
            InputParam.template("width", description="The width in pixels of the generated video, 1280 by default."),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam(
                "image_latents",
                type_hint=torch.Tensor,
                description="The normalized latents of the first frame, of shape `(1, 48, 1, h, w)`.",
            ),
        ]

    @staticmethod
    def check_inputs(image, height: int, width: int, vae_scale_factor_spatial: int):
        # A call takes a single prompt, so it takes a single first frame too.
        if not isinstance(image, PIL.Image.Image):
            raise ValueError(f"`image` must be a single PIL image, got {type(image)}.")
        if height <= 0 or width <= 0:
            raise ValueError(f"`height` and `width` must be positive, got ({height}, {width}).")
        if height % vae_scale_factor_spatial != 0 or width % vae_scale_factor_spatial != 0:
            raise ValueError(
                f"`height` and `width` must be divisible by {vae_scale_factor_spatial}, got ({height}, {width})."
            )

    @torch.no_grad()
    def __call__(
        self, components: VimooModularPipeline, state: PipelineState
    ) -> tuple[VimooModularPipeline, PipelineState]:
        block_state = self.get_block_state(state)
        block_state.height = block_state.height or components.default_height
        block_state.width = block_state.width or components.default_width
        self.check_inputs(
            block_state.image, block_state.height, block_state.width, components.vae_scale_factor_spatial
        )
        device = components._execution_device
        vae = components.vae

        image = resize_and_center_crop(block_state.image, block_state.height, block_state.width)
        image = components.video_processor.preprocess(image, height=block_state.height, width=block_state.width)
        image = image.unsqueeze(2).to(device=device, dtype=vae.dtype)
        image_latents = vae.encode(image).latent_dist.mode()

        latents_mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(image_latents)
        latents_std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(image_latents)
        block_state.image_latents = (image_latents - latents_mean) / latents_std

        self.set_block_state(state, block_state)
        return components, state


class VimooImageEncoderStep(ModularPipelineBlocks):
    model_name = "vimoo"

    @property
    def description(self) -> str:
        return (
            "Image encoder step that resizes and center-crops the first frame onto the target canvas and encodes it "
            "into image embeddings with SigLIP."
        )

    @property
    def expected_components(self) -> list[ComponentSpec]:
        return [
            ComponentSpec("vision_encoder", SiglipVisionModel),
            ComponentSpec("image_processor", SiglipImageProcessor),
        ]

    @property
    def inputs(self) -> list[InputParam]:
        return [
            InputParam.template(
                "image", required=True, type_hint=PIL.Image.Image, description="The first frame, a single image."
            ),
            InputParam.template("height", description="The height in pixels of the generated video, 720 by default."),
            InputParam.template("width", description="The width in pixels of the generated video, 1280 by default."),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        return [
            OutputParam(
                "image_embeds",
                type_hint=torch.Tensor,
                description="The SigLIP hidden states of the first frame.",
            ),
        ]

    @staticmethod
    def check_inputs(image, height: int, width: int, vae_scale_factor_spatial: int):
        # A call takes a single prompt, so it takes a single first frame too.
        if not isinstance(image, PIL.Image.Image):
            raise ValueError(f"`image` must be a single PIL image, got {type(image)}.")
        if height <= 0 or width <= 0:
            raise ValueError(f"`height` and `width` must be positive, got ({height}, {width}).")
        if height % vae_scale_factor_spatial != 0 or width % vae_scale_factor_spatial != 0:
            raise ValueError(
                f"`height` and `width` must be divisible by {vae_scale_factor_spatial}, got ({height}, {width})."
            )

    @torch.no_grad()
    def __call__(
        self, components: VimooModularPipeline, state: PipelineState
    ) -> tuple[VimooModularPipeline, PipelineState]:
        block_state = self.get_block_state(state)
        block_state.height = block_state.height or components.default_height
        block_state.width = block_state.width or components.default_width
        self.check_inputs(
            block_state.image, block_state.height, block_state.width, components.vae_scale_factor_spatial
        )
        device = components._execution_device
        vision_encoder = components.vision_encoder

        image = resize_and_center_crop(block_state.image, block_state.height, block_state.width)
        pixel_values = components.image_processor.preprocess(images=image, return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(device=device, dtype=vision_encoder.dtype)
        block_state.image_embeds = vision_encoder(pixel_values=pixel_values).last_hidden_state

        self.set_block_state(state, block_state)
        return components, state
