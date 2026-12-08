<!-- Copyright 2026 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License. -->

# VimooTransformer3DModel

The diffusion transformer of Vimoo 1.0. It runs joint attention over the video tokens and the condition tokens (text, optional glyph and optional first-frame image tokens), with separate projections and feed-forward networks for each stream. All blocks share one low-rank projection of the timestep embedding for their modulation.

The video input stacks the noisy latents, the conditioning latents and a one-channel conditioning mask. Vimoo 1.0 ships one checkpoint for text-to-video (`transformer`) and one for image-to-video (`transformer_i2v`). Vimoo 1.0 Lite uses a single checkpoint for both, with `patch_architecture="hidden_merge_split"`.

```python
import torch
from diffusers import VimooTransformer3DModel

transformer = VimooTransformer3DModel.from_pretrained(
    "Vimoo-AI/Vimoo-1.0-Diffusers", subfolder="transformer", dtype=torch.bfloat16
)
```

## VimooTransformer3DModel

[[autodoc]] VimooTransformer3DModel
