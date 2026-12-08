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

from ...utils import logging
from ..modular_pipeline import AutoPipelineBlocks, SequentialPipelineBlocks
from ..modular_pipeline_utils import InsertableDict, OutputParam
from .before_denoise import (
    VimooImage2VideoInputStep,
    VimooImage2VideoPrepareConditionLatentsStep,
    VimooLiteImage2VideoAnchorStep,
    VimooLiteSetTimestepsStep,
    VimooPrepareConditionLatentsStep,
    VimooPrepareLatentsStep,
    VimooTextInputStep,
)
from .decoders import VimooVaeDecoderStep
from .denoise import VimooLiteDenoiseStep, VimooLiteImage2VideoDenoiseStep
from .encoders import VimooLiteTextEncoderStep
from .modular_blocks_vimoo import VimooAutoImageEncoderStep, VimooAutoVaeEncoderStep


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


VimooLiteCoreDenoiseBlocks = InsertableDict(
    [
        ("input", VimooTextInputStep),
        ("set_timesteps", VimooLiteSetTimestepsStep),
        ("prepare_latents", VimooPrepareLatentsStep),
        ("prepare_condition_latents", VimooPrepareConditionLatentsStep),
        ("denoise", VimooLiteDenoiseStep),
    ]
)


# auto_docstring
class VimooLiteCoreDenoiseStep(SequentialPipelineBlocks):
    """
    Core denoise step that runs the denoising process for Vimoo Lite text-to-video.

      Components:
          - scheduler (`FlowMatchEulerDiscreteScheduler`)
          - guider (`ClassifierFreeGuidance`)
          - transformer (`VimooTransformer3DModel`)

      Inputs:
          num_videos_per_prompt (`int`, *optional*, defaults to 1):
              The number of videos to generate per prompt.
          prompt_embeds (`Tensor`):
              Text embeddings used to guide the video generation.
          prompt_embeds_2 (`Tensor`, *optional*):
              Glyph embeddings of the text to render in the video.
          negative_prompt_embeds (`Tensor`, *optional*):
              Negative text embeddings used to guide the video generation.
          num_inference_steps (`int`, *optional*, defaults to 50):
              The number of denoising steps.
          sigmas (`list`, *optional*):
              Custom sigmas for the denoising process.
          height (`int`, *optional*):
              The height in pixels of the generated video, 720 by default.
          width (`int`, *optional*):
              The width in pixels of the generated video, 1280 by default.
          num_frames (`int`, *optional*, defaults to 121):
              Number of video frames to generate, of the form `4 * n + 1`.
          latents (`Tensor`, *optional*):
              Pre-generated noisy latents to use as inputs for video generation.
          generator (`Generator`, *optional*):
              Torch generator for deterministic generation.
          attention_kwargs (`dict`, *optional*):
              Additional kwargs for attention processors.
          fps (`float`, *optional*, defaults to 24.0):
              The frame rate of the generated video.

      Outputs:
          latents (`Tensor`):
              Denoised latents.
    """

    model_name = "vimoo-lite"
    block_classes = VimooLiteCoreDenoiseBlocks.values()
    block_names = VimooLiteCoreDenoiseBlocks.keys()

    @property
    def description(self):
        return "Core denoise step that runs the denoising process for Vimoo Lite text-to-video."

    @property
    def outputs(self):
        return [OutputParam.template("latents")]


VimooLiteImage2VideoCoreDenoiseBlocks = InsertableDict(
    [
        ("input", VimooTextInputStep),
        ("image_input", VimooImage2VideoInputStep),
        ("set_timesteps", VimooLiteSetTimestepsStep),
        ("prepare_latents", VimooPrepareLatentsStep),
        ("prepare_condition_latents", VimooImage2VideoPrepareConditionLatentsStep),
        ("anchor_first_frame", VimooLiteImage2VideoAnchorStep),
        ("denoise", VimooLiteImage2VideoDenoiseStep),
    ]
)


# auto_docstring
class VimooLiteImage2VideoCoreDenoiseStep(SequentialPipelineBlocks):
    """
    Core denoise step that runs the denoising process for Vimoo Lite image-to-video, conditioned on the first frame.

      Components:
          - scheduler (`FlowMatchEulerDiscreteScheduler`)
          - guider_i2v (`DualConditionClassifierFreeGuidance`)
          - transformer (`VimooTransformer3DModel`)

      Inputs:
          num_videos_per_prompt (`int`, *optional*, defaults to 1):
              The number of videos to generate per prompt.
          prompt_embeds (`Tensor`):
              Text embeddings used to guide the video generation.
          prompt_embeds_2 (`Tensor`, *optional*):
              Glyph embeddings of the text to render in the video.
          negative_prompt_embeds (`Tensor`, *optional*):
              Negative text embeddings used to guide the video generation.
          image_latents (`Tensor`):
              The normalized first-frame latents. Can be generated from the vae_encoder step.
          image_embeds (`Tensor`):
              The SigLIP hidden states of the first frame. Can be generated from the image_encoder step.
          num_inference_steps (`int`, *optional*, defaults to 50):
              The number of denoising steps.
          sigmas (`list`, *optional*):
              Custom sigmas for the denoising process.
          num_frames (`int`, *optional*, defaults to 121):
              Number of video frames to generate, of the form `4 * n + 1`.
          latents (`Tensor`, *optional*):
              Pre-generated noisy latents to use as inputs for video generation.
          generator (`Generator`, *optional*):
              Torch generator for deterministic generation.
          i2v_anchor_tau (`float`, *optional*, defaults to 0.001):
              The noise level in `[0, 1]` the first latent frame is kept at while denoising.
          attention_kwargs (`dict`, *optional*):
              Additional kwargs for attention processors.
          vision_attention_mask (`Tensor`, *optional*):
              Boolean mask of `image_embeds`, `False` for tokens to ignore. All tokens are used by default.
          fps (`float`, *optional*, defaults to 24.0):
              The frame rate of the generated video.

      Outputs:
          latents (`Tensor`):
              Denoised latents.
    """

    model_name = "vimoo-lite"
    block_classes = VimooLiteImage2VideoCoreDenoiseBlocks.values()
    block_names = VimooLiteImage2VideoCoreDenoiseBlocks.keys()

    @property
    def description(self):
        return (
            "Core denoise step that runs the denoising process for Vimoo Lite image-to-video, conditioned on the "
            "first frame."
        )

    @property
    def outputs(self):
        return [OutputParam.template("latents")]


# auto_docstring
class VimooLiteAutoCoreDenoiseStep(AutoPipelineBlocks):
    """
    Core denoise step for Vimoo Lite.
       - `VimooLiteImage2VideoCoreDenoiseStep` is used when `image_latents` is provided (image-to-video).
       - `VimooLiteCoreDenoiseStep` is used otherwise (text-to-video).

      Components:
          - scheduler (`FlowMatchEulerDiscreteScheduler`)
          - guider_i2v (`DualConditionClassifierFreeGuidance`)
          - transformer (`VimooTransformer3DModel`)
          - guider (`ClassifierFreeGuidance`)

      Inputs:
          num_videos_per_prompt (`int`, *optional*, defaults to 1):
              The number of videos to generate per prompt.
          prompt_embeds (`Tensor`):
              Text embeddings used to guide the video generation.
          prompt_embeds_2 (`Tensor`, *optional*):
              Glyph embeddings of the text to render in the video.
          negative_prompt_embeds (`Tensor`, *optional*):
              Negative text embeddings used to guide the video generation.
          image_latents (`Tensor`, *optional*):
              The normalized first-frame latents. Can be generated from the vae_encoder step.
          image_embeds (`Tensor`, *optional*):
              The SigLIP hidden states of the first frame. Can be generated from the image_encoder step.
          num_inference_steps (`int`):
              The number of denoising steps.
          sigmas (`list`, *optional*):
              Custom sigmas for the denoising process.
          num_frames (`int`, *optional*, defaults to 121):
              Number of video frames to generate, of the form `4 * n + 1`.
          latents (`Tensor`):
              Pre-generated noisy latents to use as inputs for video generation.
          generator (`Generator`, *optional*):
              Torch generator for deterministic generation.
          i2v_anchor_tau (`float`, *optional*, defaults to 0.001):
              The noise level in `[0, 1]` the first latent frame is kept at while denoising.
          attention_kwargs (`dict`, *optional*):
              Additional kwargs for attention processors.
          vision_attention_mask (`Tensor`, *optional*):
              Boolean mask of `image_embeds`, `False` for tokens to ignore. All tokens are used by default.
          fps (`float`, *optional*, defaults to 24.0):
              The frame rate of the generated video.
          height (`int`, *optional*):
              The height in pixels of the generated video, 720 by default.
          width (`int`, *optional*):
              The width in pixels of the generated video, 1280 by default.

      Outputs:
          latents (`Tensor`):
              Denoised latents.
    """

    model_name = "vimoo-lite"
    block_classes = [VimooLiteImage2VideoCoreDenoiseStep, VimooLiteCoreDenoiseStep]
    block_names = ["i2v", "t2v"]
    block_trigger_inputs = ["image_latents", None]

    @property
    def description(self):
        return (
            "Core denoise step for Vimoo Lite.\n"
            " - `VimooLiteImage2VideoCoreDenoiseStep` is used when `image_latents` is provided (image-to-video).\n"
            " - `VimooLiteCoreDenoiseStep` is used otherwise (text-to-video)."
        )


# auto_docstring
class VimooLiteBlocks(SequentialPipelineBlocks):
    """
    Modular pipeline blocks for text-to-video and image-to-video generation with Vimoo Lite.

      Supported workflows:
        - `t2v`: requires `prompt`
        - `i2v`: requires `prompt`, `image`

      Components:
          - vae (`AutoencoderKLWan`)
          - video_processor (`VideoProcessor`)
          - text_encoder (`Qwen2_5_VLTextModel`)
          - tokenizer (`Qwen2Tokenizer`)
          - text_encoder_2 (`T5EncoderModel`): Optional ByT5 encoder for rendering quoted text in the video.
          - tokenizer_2 (`ByT5Tokenizer`): Optional ByT5 tokenizer paired with `text_encoder_2`.
          - vision_encoder (`SiglipVisionModel`)
          - image_processor (`SiglipImageProcessor`)
          - scheduler (`FlowMatchEulerDiscreteScheduler`)
          - guider_i2v (`DualConditionClassifierFreeGuidance`)
          - transformer (`VimooTransformer3DModel`)
          - guider (`ClassifierFreeGuidance`)

      Inputs:
          image (`Image`, *optional*):
              The first frame, a single image.
          height (`int`, *optional*):
              The height in pixels of the generated video, 720 by default.
          width (`int`, *optional*):
              The width in pixels of the generated video, 1280 by default.
          prompt (`str`):
              The prompt to guide generation, a single string. Text in double quotes is rendered in the video.
          negative_prompt (`str`, *optional*):
              The prompt not to guide generation, a single string. When none is passed, Vimoo's default negative prompt for the
              workflow is used.
          max_sequence_length (`int`, *optional*, defaults to 1400):
              Maximum sequence length for prompt encoding.
          num_videos_per_prompt (`int`, *optional*, defaults to 1):
              The number of videos to generate per prompt.
          image_latents (`Tensor`, *optional*):
              The normalized first-frame latents. Can be generated from the vae_encoder step.
          image_embeds (`Tensor`, *optional*):
              The SigLIP hidden states of the first frame. Can be generated from the image_encoder step.
          num_inference_steps (`int`):
              The number of denoising steps.
          sigmas (`list`, *optional*):
              Custom sigmas for the denoising process.
          num_frames (`int`, *optional*, defaults to 121):
              Number of video frames to generate, of the form `4 * n + 1`.
          latents (`Tensor`):
              Pre-generated noisy latents to use as inputs for video generation.
          generator (`Generator`, *optional*):
              Torch generator for deterministic generation.
          i2v_anchor_tau (`float`, *optional*, defaults to 0.001):
              The noise level in `[0, 1]` the first latent frame is kept at while denoising.
          attention_kwargs (`dict`, *optional*):
              Additional kwargs for attention processors.
          vision_attention_mask (`Tensor`, *optional*):
              Boolean mask of `image_embeds`, `False` for tokens to ignore. All tokens are used by default.
          fps (`float`, *optional*, defaults to 24.0):
              The frame rate of the generated video.
          output_type (`str`, *optional*, defaults to np):
              Output format: 'pil', 'np', 'pt'.

      Outputs:
          videos (`list`):
              The generated videos.
    """

    model_name = "vimoo-lite"
    block_classes = [
        VimooAutoVaeEncoderStep,
        VimooLiteTextEncoderStep,
        VimooAutoImageEncoderStep,
        VimooLiteAutoCoreDenoiseStep,
        VimooVaeDecoderStep,
    ]
    block_names = ["vae_encoder", "text_encoder", "image_encoder", "denoise", "decode"]
    _workflow_map = {
        "t2v": {"prompt": True},
        "i2v": {"prompt": True, "image": True},
    }

    @property
    def description(self):
        return "Modular pipeline blocks for text-to-video and image-to-video generation with Vimoo Lite."

    @property
    def outputs(self):
        return [OutputParam.template("videos")]
