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

import math
from typing import TYPE_CHECKING

import torch

from ..configuration_utils import register_to_config
from .guider_utils import BaseGuidance, GuiderOutput, rescale_noise_cfg


if TYPE_CHECKING:
    from ..modular_pipelines.modular_pipeline import BlockState


class DualConditionClassifierFreeGuidance(BaseGuidance):
    """
    Classifier-free guidance over two conditions, each with its own scale: a reference (for example the first frame
    of a video or the image to edit) and the prompt.

    Reference: https://huggingface.co/papers/2211.09800

    Up to three predictions are combined:
      - `pred_uncond`: neither the reference nor the prompt,
      - `pred_ref`: the reference without the prompt,
      - `pred_cond`: the reference and the prompt.

    ```
    pred = pred_uncond + reference_guidance_scale * (pred_ref - pred_uncond) + guidance_scale * (pred_cond - pred_ref)
    ```

    At `reference_guidance_scale=1.0` the `pred_uncond` pass is skipped and this is classifier-free guidance between
    `pred_cond` and `pred_ref`. When `guidance_scale` is `1.0` as well, only `pred_cond` is computed.

    Every guider input is a tuple ordered as `(cond, uncond, ref)`. The calling denoiser block decides what dropping
    a condition means for the model; see `VimooLiteImage2VideoLoopDenoiser` for a usage example.

    Args:
        guidance_scale (`float`, defaults to `5.0`):
            Scale of the prompt guidance, from `pred_ref` towards `pred_cond`.
        reference_guidance_scale (`float`, defaults to `3.0`):
            Scale of the reference guidance, from `pred_uncond` towards `pred_ref`. The `pred_uncond` pass is skipped
            entirely at `1.0`.
        guidance_rescale (`float`, defaults to `0.85`):
            Rescaling factor to prevent overexposure from high guidance scales. Based on [Common Diffusion Noise
            Schedules and Sample Steps are Flawed](https://huggingface.co/papers/2305.08891). Range: 0.0 (no rescaling)
            to 1.0 (full rescaling).
        start (`float`, defaults to `0.0`):
            Fraction of denoising steps (0.0-1.0) after which guidance starts.
        stop (`float`, defaults to `1.0`):
            Fraction of denoising steps (0.0-1.0) after which guidance stops.
        enabled (`bool`, defaults to `True`):
            Whether this guider applies guidance at all. When `False`, only the conditional pass runs.
    """

    _input_predictions = ["pred_cond", "pred_uncond", "pred_ref"]

    # The slot each pass reads from every guider input tuple. `pred_cond` and `pred_uncond` use the same slots as
    # `ClassifierFreeGuidance`, so a denoiser block written for this guider also runs with a two-pass guider.
    _PREDICTION_INDEX = {"pred_cond": 0, "pred_uncond": 1, "pred_ref": 2}

    @register_to_config
    def __init__(
        self,
        guidance_scale: float = 5.0,
        reference_guidance_scale: float = 3.0,
        guidance_rescale: float = 0.85,
        start: float = 0.0,
        stop: float = 1.0,
        enabled: bool = True,
    ):
        super().__init__(start, stop, enabled)

        self.guidance_scale = guidance_scale
        self.reference_guidance_scale = reference_guidance_scale
        self.guidance_rescale = guidance_rescale

    def _within_window(self) -> bool:
        if self._num_inference_steps is None:
            return True
        start_step = int(self._start * self._num_inference_steps)
        stop_step = int(self._stop * self._num_inference_steps)
        return start_step <= self._step < stop_step

    def _is_reference_guidance_enabled(self) -> bool:
        return self._enabled and self._within_window() and not math.isclose(self.reference_guidance_scale, 1.0)

    def _is_cfg_enabled(self) -> bool:
        return self._enabled and self._within_window() and not math.isclose(self.guidance_scale, 1.0)

    def active_predictions(self) -> list[str]:
        if self._is_reference_guidance_enabled():
            return ["pred_cond", "pred_uncond", "pred_ref"]
        if self._is_cfg_enabled():
            return ["pred_cond", "pred_ref"]
        return ["pred_cond"]

    def prepare_inputs(self, data: dict[str, torch.Tensor | tuple[torch.Tensor | None, ...]]) -> list["BlockState"]:
        return [self._prepare_batch(data, self._PREDICTION_INDEX[pred], pred) for pred in self.active_predictions()]

    def prepare_inputs_from_block_state(
        self, data: "BlockState", input_fields: dict[str, str | tuple[str | None, ...]]
    ) -> list["BlockState"]:
        return [
            self._prepare_batch_from_block_state(input_fields, data, self._PREDICTION_INDEX[pred], pred)
            for pred in self.active_predictions()
        ]

    def forward(
        self,
        pred_cond: torch.Tensor,
        pred_uncond: torch.Tensor | None = None,
        pred_ref: torch.Tensor | None = None,
    ) -> GuiderOutput:
        if self._is_reference_guidance_enabled():
            pred = (
                pred_uncond
                + self.reference_guidance_scale * (pred_ref - pred_uncond)
                + self.guidance_scale * (pred_cond - pred_ref)
            )
        elif self._is_cfg_enabled():
            pred = pred_ref + self.guidance_scale * (pred_cond - pred_ref)
        else:
            return GuiderOutput(pred=pred_cond, pred_cond=pred_cond, pred_uncond=pred_uncond)

        if self.guidance_rescale > 0.0 and math.prod(pred.shape[1:]) > 1:
            rescaled = rescale_noise_cfg(pred, pred_cond, self.guidance_rescale)
            pred = torch.where(torch.isfinite(rescaled), rescaled, pred)

        return GuiderOutput(pred=pred, pred_cond=pred_cond, pred_uncond=pred_uncond)

    @property
    def is_conditional(self) -> bool:
        return self._count_prepared == 1

    @property
    def num_conditions(self) -> int:
        return len(self.active_predictions())
