# ComfyUI-WanClipBridge

ComfyUI custom node that converts `WANVIDIMAGE_CLIPEMBEDS` into the core
`CLIP_VISION_OUTPUT` consumed by `WanImageToVideo`.

## Conversion

`WanVideoClipVisionEncode` (WanVideoWrapper) blends two CLIP-vision embeddings
through `strength_1`, `strength_2` and `combine_embeds` (`average`, `sum`,
`concat`, `batch`). Its output is a `WANVIDIMAGE_CLIPEMBEDS` dict, a type owned
by the wrapper, so the core Wan sampler rejects it.

`WanClipEmbedsToCore` reads the `clip_embeds` tensor of that dict and assigns it
to `penultimate_hidden_states` on a new `comfy.clip_vision.Output`.
`penultimate_hidden_states` is the only field `WanImageToVideo` reads, so
`image_embeds` and `image_sizes` are left unset.

## Installation

Symlink or copy this directory into ComfyUI's custom nodes directory and
restart ComfyUI:

```bash
ln -s /path/to/ComfyUI-WanClipBridge \
      /path/to/ComfyUI/custom_nodes/wan_clip_bridge
```

The node is registered as **Wan Clip Embeds → Core CLIP Vision** in the
category `wan/bridge`.

## Node interface

| | |
| --- | --- |
| Input | `image_embeds` (`WANVIDIMAGE_CLIPEMBEDS`) |
| Output | `clip_vision_output` (`CLIP_VISION_OUTPUT`) |

## Implementation notes

- No models are loaded. The only memory operation is moving the embedding
  tensor to `comfy.model_management.intermediate_device()`.
- The input type is produced by `WanVideoClipVisionEncode`, so WanVideoWrapper
  must be installed.
- The conversion assumes `penultimate_hidden_states` is the field
  `CLIP_VISION_OUTPUT` exposes for Wan I2V. A core model that reads a different
  field requires updating the node.
