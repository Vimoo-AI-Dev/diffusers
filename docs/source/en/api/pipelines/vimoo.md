<!-- Copyright 2026 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License. -->

# Vimoo

Vimoo 1.0 is a video generation model for text-to-video and image-to-video. Its dual-stream diffusion transformer is conditioned on Qwen2.5-VL text embeddings, optionally on ByT5 glyph embeddings for rendering quoted text in the video, and—for image-to-video—on SigLIP embeddings of the first frame.

Vimoo is integrated as [Modular Diffusers](../../modular_diffusers/overview) blocks only. [`VimooBlocks`] supports two workflows, each with its own transformer checkpoint:

| Workflow | Inputs | Transformer |
|---|---|---|
| `t2v` | `prompt` | `transformer` |
| `i2v` | `prompt`, `image` | `transformer_i2v` |

Pass `workflow` to load only the components of one workflow.

## Text-to-video

```py
import torch
from diffusers import ModularPipeline
from diffusers.utils import export_to_video

pipe = ModularPipeline.from_pretrained("Vimoo-AI/Vimoo-1.0-Diffusers", workflow="t2v")
pipe.load_components(dtype=torch.bfloat16)
pipe.to("cuda")

prompt = "A young woman in a red coat walks through a snowy city street at dusk."
video = pipe(prompt=prompt, generator=torch.Generator().manual_seed(0), output="videos")[0]
export_to_video(video, "vimoo_t2v.mp4", fps=24)
```

## Image-to-video

```py
import torch
from diffusers import ModularPipeline
from diffusers.utils import export_to_video, load_image

pipe = ModularPipeline.from_pretrained("Vimoo-AI/Vimoo-1.0-Diffusers", workflow="i2v")
pipe.load_components(dtype=torch.bfloat16)
pipe.to("cuda")

image = load_image("path/to/first_frame.png")
prompt = "The camera slowly pushes in while the leaves sway in the wind."
video = pipe(prompt=prompt, image=image, generator=torch.Generator().manual_seed(0), output="videos")[0]
export_to_video(video, "vimoo_i2v.mp4", fps=24)
```

## Optional ByT5 glyph rendering

`text_encoder_2` (ByT5) and `tokenizer_2` are optional—both workflows run out of the box without them. To render quoted text in the video (e.g. `'A neon sign that reads "OPEN"'`), load a compatible ByT5 encoder and tokenizer and attach them to the pipeline:

```py
from transformers import ByT5Tokenizer, T5EncoderModel

text_encoder_2 = T5EncoderModel.from_pretrained("path/or/repo", subfolder="text_encoder_2", dtype=torch.float32)
tokenizer_2 = ByT5Tokenizer.from_pretrained("path/or/repo", subfolder="tokenizer_2")
pipe.update_components(text_encoder_2=text_encoder_2.to("cuda"), tokenizer_2=tokenizer_2)

video = pipe(prompt='A neon sign that reads "OPEN" flickers above a rainy street.', output="videos")[0]
```

Classifier-free guidance is configured on the guider of each workflow: `guider` for text-to-video (`guidance_scale=4.5`, `guidance_rescale=1.2` by default) and `guider_i2v` for image-to-video (`guidance_scale=3.0`, `guidance_rescale=0.5` by default).

```py
# For text-to-video (use `guider_i2v` for image-to-video)
pipe.update_components(guider=pipe.guider.new(guidance_scale=6.0))
```

By default, both workflows generate `720x1280` videos with `121` frames at `fps=24` and `50` denoising steps (using built-in default negative prompts when `negative_prompt` is omitted). `fps` scales the temporal rotary embeddings relative to the checkpoint's `16` fps reference, so pass the same frame rate to `export_to_video`.

Every call takes a single prompt, which is encoded without padding. For lower VRAM usage or higher fidelity with ByT5 and the VAE, enable VAE tiling (`pipe.vae.enable_tiling()`), use CPU offloading, and keep `text_encoder_2` and `vae` in `torch.float32` via `pipe.load_components(dtype={"transformer": torch.bfloat16, "text_encoder": torch.bfloat16, "text_encoder_2": torch.float32, "vae": torch.float32, "default": torch.float32})`.

## Vimoo 1.0 Lite

Vimoo 1.0 Lite is a smaller variant with its own blocks, [`VimooLiteBlocks`]. It has the same `t2v` and `i2v` workflows, but both share a single `transformer` and `scheduler`.

```py
import torch
from diffusers import ModularPipeline
from diffusers.utils import export_to_video, load_image

pipe = ModularPipeline.from_pretrained("Vimoo-AI/Vimoo-1.0-Lite-Diffusers")
pipe.load_components(dtype=torch.bfloat16)
pipe.to("cuda")

# Text-to-video
prompt = "A young woman in a red coat walks through a snowy city street at dusk."
video = pipe(prompt=prompt, generator=torch.Generator().manual_seed(0), output="videos")[0]
export_to_video(video, "vimoo_lite_t2v.mp4", fps=24)

# Image-to-video
image = load_image("path/to/first_frame.png")
prompt = "The camera slowly pushes in while the leaves sway in the wind."
video = pipe(prompt=prompt, image=image, generator=torch.Generator().manual_seed(0), output="videos")[0]
export_to_video(video, "vimoo_lite_i2v.mp4", fps=24)
```

Text-to-video uses `guider` ([`ClassifierFreeGuidance`], `guidance_scale=4.0`, `guidance_rescale=0.85` by default). Image-to-video uses `guider_i2v`, a [`DualConditionClassifierFreeGuidance`] that runs three passes per step to guide on the prompt (`guidance_scale=5.0`) and on the first frame (`reference_guidance_scale=3.0`) separately. Set `reference_guidance_scale=1.0` to run two passes instead.

```py
pipe.update_components(guider_i2v=pipe.guider_i2v.new(guidance_scale=6.0, reference_guidance_scale=2.0))
```

In image-to-video, the first latent frame is kept at a small noise level (`i2v_anchor_tau=0.001`) while denoising and is replaced by the clean first frame after the last step.

## VimooModularPipeline

[[autodoc]] VimooModularPipeline

## VimooBlocks

[[autodoc]] VimooBlocks

## VimooLiteModularPipeline

[[autodoc]] VimooLiteModularPipeline

## VimooLiteBlocks

[[autodoc]] VimooLiteBlocks
