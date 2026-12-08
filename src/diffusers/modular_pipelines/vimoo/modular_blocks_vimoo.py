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
    VimooImage2VideoSetTimestepsStep,
    VimooPrepareConditionLatentsStep,
    VimooPrepareLatentsStep,
    VimooSetTimestepsStep,
    VimooTextInputStep,
)
from .decoders import VimooVaeDecoderStep
from .denoise import VimooDenoiseStep, VimooImage2VideoDenoiseStep
from .encoders import (
    VimooImage2VideoTextEncoderStep,
    VimooImageEncoderStep,
    VimooTextEncoderStep,
    VimooVaeEncoderStep,
)


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


# auto_docstring
class VimooAutoTextEncoderStep(AutoPipelineBlocks):
    """
    Text encoder step that encodes the prompt and the negative prompt.
       - `VimooImage2VideoTextEncoderStep` is used when `image_latents` is provided (image-to-video).
       - `VimooTextEncoderStep` is used otherwise (text-to-video).

      Components:
          - text_encoder (`Qwen2_5_VLTextModel`)
          - tokenizer (`Qwen2Tokenizer`)
          - text_encoder_2 (`T5EncoderModel`): Optional ByT5 encoder for rendering quoted text in the video.
          - tokenizer_2 (`ByT5Tokenizer`): Optional ByT5 tokenizer paired with `text_encoder_2`.

      Inputs:
          prompt (`str`):
              The prompt to guide generation, a single string. Text in double quotes is rendered in the video.
          negative_prompt (`str`, *optional*):
              The prompt not to guide generation, a single string. When none is passed, Vimoo's default negative prompt for the
              workflow is used.
          max_sequence_length (`int`, *optional*, defaults to 1000):
              Maximum sequence length for prompt encoding.

      Outputs:
          prompt_embeds (`Tensor`):
              The prompt embeddings.
          prompt_embeds_2 (`Tensor`):
              The glyph embeddings of the text to render, `None` when the prompt quotes no text.
          negative_prompt_embeds (`Tensor`):
              The negative prompt embeddings.
    """

    model_name = "vimoo"
    block_classes = [VimooImage2VideoTextEncoderStep, VimooTextEncoderStep]
    block_names = ["i2v", "t2v"]
    block_trigger_inputs = ["image_latents", None]

    @property
    def description(self):
        return (
            "Text encoder step that encodes the prompt and the negative prompt.\n"
            " - `VimooImage2VideoTextEncoderStep` is used when `image_latents` is provided (image-to-video).\n"
            " - `VimooTextEncoderStep` is used otherwise (text-to-video)."
        )


# auto_docstring
class VimooAutoVaeEncoderStep(AutoPipelineBlocks):
    """
    VAE encoder step that encodes the first frame into image latents.
       - `VimooVaeEncoderStep` is used when `image` is provided (image-to-video).
       - If `image` is not provided, this step is skipped (text-to-video).

      Components:
          - vae (`AutoencoderKLWan`)
          - video_processor (`VideoProcessor`)

      Inputs:
          image (`Image`, *optional*):
              The first frame, a single image.
          height (`int`, *optional*):
              The height in pixels of the generated video, 720 by default.
          width (`int`, *optional*):
              The width in pixels of the generated video, 1280 by default.

      Outputs:
          image_latents (`Tensor`):
              The normalized latents of the first frame, of shape `(1, 48, 1, h, w)`.
    """

    model_name = "vimoo"
    block_classes = [VimooVaeEncoderStep]
    block_names = ["i2v"]
    block_trigger_inputs = ["image"]

    @property
    def description(self):
        return (
            "VAE encoder step that encodes the first frame into image latents.\n"
            " - `VimooVaeEncoderStep` is used when `image` is provided (image-to-video).\n"
            " - If `image` is not provided, this step is skipped (text-to-video)."
        )


# auto_docstring
class VimooAutoImageEncoderStep(AutoPipelineBlocks):
    """
    Image encoder step that encodes the first frame into image embeddings.
       - `VimooImageEncoderStep` is used when `image` is provided (image-to-video).
       - If `image` is not provided, this step is skipped (text-to-video).

      Components:
          - vision_encoder (`SiglipVisionModel`)
          - image_processor (`SiglipImageProcessor`)

      Inputs:
          image (`Image`, *optional*):
              The first frame, a single image.
          height (`int`, *optional*):
              The height in pixels of the generated video, 720 by default.
          width (`int`, *optional*):
              The width in pixels of the generated video, 1280 by default.

      Outputs:
          image_embeds (`Tensor`):
              The SigLIP hidden states of the first frame.
    """

    model_name = "vimoo"
    block_classes = [VimooImageEncoderStep]
    block_names = ["i2v"]
    block_trigger_inputs = ["image"]

    @property
    def description(self):
        return (
            "Image encoder step that encodes the first frame into image embeddings.\n"
            " - `VimooImageEncoderStep` is used when `image` is provided (image-to-video).\n"
            " - If `image` is not provided, this step is skipped (text-to-video)."
        )


VimooCoreDenoiseBlocks = InsertableDict(
    [
        ("input", VimooTextInputStep),
        ("set_timesteps", VimooSetTimestepsStep),
        ("prepare_latents", VimooPrepareLatentsStep),
        ("prepare_condition_latents", VimooPrepareConditionLatentsStep),
        ("denoise", VimooDenoiseStep),
    ]
)


# auto_docstring
class VimooCoreDenoiseStep(SequentialPipelineBlocks):
    """
    Core denoise step that runs the denoising process for text-to-video.

      Components:
          - scheduler (`UniPCMultistepScheduler`)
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

    model_name = "vimoo"
    block_classes = VimooCoreDenoiseBlocks.values()
    block_names = VimooCoreDenoiseBlocks.keys()

    @property
    def description(self):
        return "Core denoise step that runs the denoising process for text-to-video."

    @property
    def outputs(self):
        return [OutputParam.template("latents")]


VimooImage2VideoCoreDenoiseBlocks = InsertableDict(
    [
        ("input", VimooTextInputStep),
        ("image_input", VimooImage2VideoInputStep),
        ("set_timesteps", VimooImage2VideoSetTimestepsStep),
        ("prepare_latents", VimooPrepareLatentsStep),
        ("prepare_condition_latents", VimooImage2VideoPrepareConditionLatentsStep),
        ("denoise", VimooImage2VideoDenoiseStep),
    ]
)


# auto_docstring
class VimooImage2VideoCoreDenoiseStep(SequentialPipelineBlocks):
    """
    Core denoise step that runs the denoising process for image-to-video, conditioned on the first frame.

      Components:
          - scheduler_i2v (`FlowMatchEulerDiscreteScheduler`)
          - guider_i2v (`ClassifierFreeGuidance`)
          - transformer_i2v (`VimooTransformer3DModel`)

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
          attention_kwargs (`dict`, *optional*):
              Additional kwargs for attention processors.
          fps (`float`, *optional*, defaults to 24.0):
              The frame rate of the generated video.

      Outputs:
          latents (`Tensor`):
              Denoised latents.
    """

    model_name = "vimoo"
    block_classes = VimooImage2VideoCoreDenoiseBlocks.values()
    block_names = VimooImage2VideoCoreDenoiseBlocks.keys()

    @property
    def description(self):
        return "Core denoise step that runs the denoising process for image-to-video, conditioned on the first frame."

    @property
    def outputs(self):
        return [OutputParam.template("latents")]


# auto_docstring
class VimooAutoCoreDenoiseStep(AutoPipelineBlocks):
    """
    Core denoise step for Vimoo.
       - `VimooImage2VideoCoreDenoiseStep` is used when `image_latents` is provided (image-to-video).
       - `VimooCoreDenoiseStep` is used otherwise (text-to-video).

      Components:
          - scheduler_i2v (`FlowMatchEulerDiscreteScheduler`)
          - guider_i2v (`ClassifierFreeGuidance`)
          - transformer_i2v (`VimooTransformer3DModel`)
          - scheduler (`UniPCMultistepScheduler`)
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
          attention_kwargs (`dict`, *optional*):
              Additional kwargs for attention processors.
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

    model_name = "vimoo"
    block_classes = [VimooImage2VideoCoreDenoiseStep, VimooCoreDenoiseStep]
    block_names = ["i2v", "t2v"]
    block_trigger_inputs = ["image_latents", None]

    @property
    def description(self):
        return (
            "Core denoise step for Vimoo.\n"
            " - `VimooImage2VideoCoreDenoiseStep` is used when `image_latents` is provided (image-to-video).\n"
            " - `VimooCoreDenoiseStep` is used otherwise (text-to-video)."
        )


# auto_docstring
class VimooBlocks(SequentialPipelineBlocks):
    """
    Modular pipeline blocks for text-to-video and image-to-video generation with Vimoo.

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
          - scheduler_i2v (`FlowMatchEulerDiscreteScheduler`)
          - guider_i2v (`ClassifierFreeGuidance`)
          - transformer_i2v (`VimooTransformer3DModel`)
          - scheduler (`UniPCMultistepScheduler`)
          - guider (`ClassifierFreeGuidance`)
          - transformer (`VimooTransformer3DModel`)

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
          max_sequence_length (`int`, *optional*, defaults to 1000):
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
          attention_kwargs (`dict`, *optional*):
              Additional kwargs for attention processors.
          fps (`float`, *optional*, defaults to 24.0):
              The frame rate of the generated video.
          output_type (`str`, *optional*, defaults to np):
              Output format: 'pil', 'np', 'pt'.

      Outputs:
          videos (`list`):
              The generated videos.
    """

    model_name = "vimoo"
    block_classes = [
        VimooAutoVaeEncoderStep,
        VimooAutoTextEncoderStep,
        VimooAutoImageEncoderStep,
        VimooAutoCoreDenoiseStep,
        VimooVaeDecoderStep,
    ]
    block_names = ["vae_encoder", "text_encoder", "image_encoder", "denoise", "decode"]
    _workflow_map = {
        "t2v": {"prompt": True},
        "i2v": {"prompt": True, "image": True},
    }

    @property
    def description(self):
        return "Modular pipeline blocks for text-to-video and image-to-video generation with Vimoo."

    @property
    def outputs(self):
        return [OutputParam.template("videos")]
