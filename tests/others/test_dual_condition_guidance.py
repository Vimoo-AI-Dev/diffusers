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

from diffusers import DualConditionClassifierFreeGuidance
from diffusers.modular_pipelines import BlockState


@pytest.mark.parametrize(
    "prompt_scale,ref_scale,slots,expected",
    [
        (5.0, 3.0, (0, 1, 2), [13.0, -7.0]),
        (5.0, 1.0, (0, 2), [9.0, -11.0]),
        (1.0, 1.0, (0,), [5.0, 1.0]),
        (1.0, 3.0, (0, 1, 2), [9.0, 5.0]),
    ],
)
def test_predictions(prompt_scale, ref_scale, slots, expected):
    guider = DualConditionClassifierFreeGuidance(prompt_scale, ref_scale, guidance_rescale=0)
    cond = torch.tensor([[5.0, 1.0]])
    uncond = torch.tensor([[2.0, 2.0]])
    ref = torch.tensor([[4.0, 4.0]])
    values = (cond, uncond, ref)
    identifiers = ("pred_cond", "pred_uncond", "pred_ref")
    guider.set_state(0, 1, torch.tensor(1000))
    fields = {"noise_pred": identifiers, "image": ("pred_ref", None, "pred_ref")}
    block = BlockState(**dict(zip(identifiers, values)))
    for batches in (
        guider.prepare_inputs({"noise_pred": values, "image": (ref, None, ref)}),
        guider.prepare_inputs_from_block_state(block, fields),
    ):
        assert len(batches) == guider.num_conditions == len(slots)
        for batch, slot in zip(batches, slots):
            assert getattr(batch, guider._identifier_key) == identifiers[slot]
            assert batch.noise_pred is values[slot]
            assert batch.image is (None if slot == 1 else ref)
        output = guider(batches)
        assert output.pred_cond is cond
        assert output.pred_uncond is (uncond if 1 in slots else None)
        torch.testing.assert_close(output.pred, torch.tensor([expected]), rtol=0, atol=0)


def test_window_and_disabled_guidance():
    guider = DualConditionClassifierFreeGuidance(start=0.25, stop=0.75)
    constant = torch.ones(1, 2)
    for step, count in enumerate((1, 3, 3, 1)):
        guider.set_state(step, 4, torch.tensor(3 - step))
        assert guider.num_conditions == count
        if count == 1:
            assert torch.equal(guider.forward(constant).pred, constant)
    guider.set_state(1, 4, torch.tensor(2))
    guider.disable()
    assert guider.num_conditions == 1
    assert torch.equal(guider.forward(constant).pred, constant)
    guider.enable()
    assert guider.num_conditions == 3


@pytest.mark.parametrize("ref_scale", [1.0, 3.0])
def test_guidance_rescale(ref_scale):
    guider = DualConditionClassifierFreeGuidance(5.0, ref_scale, guidance_rescale=0.75)
    cond = torch.tensor([[1.0, 3.0, -1.0], [5.0, 2.0, 3.0]])
    ref = torch.tensor([[2.0, 1.0, 4.0], [-4.0, 0.0, 2.0]])
    uncond = torch.zeros_like(ref)
    guided = ref_scale * ref + 5.0 * (cond - ref)
    expected = guided * (0.25 + 0.75 * cond.std(dim=1, keepdim=True) / guided.std(dim=1, keepdim=True))
    torch.testing.assert_close(guider.forward(cond, uncond, ref).pred, expected)


@pytest.mark.parametrize("width", [1, 3])
def test_rescale_constant_predictions(width):
    guider = DualConditionClassifierFreeGuidance()
    prediction = torch.ones(2, width)
    result = guider.forward(prediction, torch.zeros_like(prediction), prediction)
    torch.testing.assert_close(result.pred, 3 * prediction, atol=0, rtol=0)


def test_config_round_trip(tmp_path):
    guider = DualConditionClassifierFreeGuidance(4.5, 2.0, 0.25, start=0.2, stop=0.8, enabled=False)
    guider.save_config(tmp_path)
    loaded = DualConditionClassifierFreeGuidance.from_config(guider.load_config(tmp_path))
    for key in ("guidance_scale", "reference_guidance_scale", "guidance_rescale", "start", "stop", "enabled"):
        assert loaded.config[key] == guider.config[key]
    assert loaded.num_conditions == 1
