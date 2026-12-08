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
from ..modular_pipeline import ModularPipeline


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


class VimooModularPipeline(ModularPipeline):
    """
    A ModularPipeline for Vimoo 1.0: text-to-video, and image-to-video from a first frame.

    ```py
    import torch
    from diffusers import ModularPipeline

    pipe = ModularPipeline.from_pretrained("Vimoo-AI/Vimoo-1.0-Diffusers", workflow="t2v")
    pipe.load_components(dtype=torch.bfloat16)
    ```
    """

    default_blocks_name = "VimooBlocks"

    @property
    def default_height(self):
        return self.default_sample_height * self.vae_scale_factor_spatial

    @property
    def default_width(self):
        return self.default_sample_width * self.vae_scale_factor_spatial

    @property
    def default_sample_height(self):
        return 45

    @property
    def default_sample_width(self):
        return 80

    @property
    def vae_scale_factor_spatial(self):
        if getattr(self, "vae", None) is not None:
            return self.vae.config.scale_factor_spatial
        return 16

    @property
    def vae_scale_factor_temporal(self):
        if getattr(self, "vae", None) is not None:
            return self.vae.config.scale_factor_temporal
        return 4

    @property
    def num_channels_latents(self):
        if getattr(self, "vae", None) is not None:
            return self.vae.config.z_dim
        transformer = getattr(self, "transformer", None) or getattr(self, "transformer_i2v", None)
        if transformer is not None:
            return transformer.config.out_channels or transformer.config.in_channels
        return 48

    @property
    def system_message(self):
        r"""The system message of the chat template the prompt is encoded with."""
        return (
            "You are a helpful assistant. Describe the video by detailing the following aspects:         "
            "1. The main content and theme of the video.         "
            "2. The color, shape, size, texture, quantity, text, and spatial relationships of the objects.         "
            "3. Actions, events, behaviors temporal relationships, physical movement changes of the objects.         "
            "4. background environment, light, style and atmosphere.         "
            "5. camera angles, movements, and transitions used in the video."
        )

    @property
    def text_encoder_num_hidden_layers_to_skip(self):
        r"""Vimoo conditions on `hidden_states[-3]` of the text encoder, i.e. it skips the last two layers."""
        return 2


class VimooLiteModularPipeline(VimooModularPipeline):
    """
    A ModularPipeline for Vimoo 1.0 Lite: text-to-video, and image-to-video from a first frame, with one transformer.

    ```py
    import torch
    from diffusers import ModularPipeline

    pipe = ModularPipeline.from_pretrained("Vimoo-AI/Vimoo-1.0-Lite-Diffusers")
    pipe.load_components(dtype=torch.bfloat16)
    ```
    """

    default_blocks_name = "VimooLiteBlocks"
