# Wan Clip Embeds Bridge

A tiny ComfyUI custom node that converts `WANVIDIMAGE_CLIPEMBEDS` (from
`WanVideoClipVisionEncode`) into the core `CLIP_VISION_OUTPUT` type expected by
`WanImageToVideo`.

## Why

WanVideoWrapper's `WanVideoClipVisionEncode` can blend two CLIP-vision
embeddings with `strength_1` / `strength_2` and `combine_embeds` (`average`,
`sum`, `concat`, `batch`). Its output type is wrapper-only, so it cannot feed
the core Wan sampler. This bridge exposes the blended tensor as a core CLIP
vision output.

Core Wan I2V consumes `clip_vision_output.penultimate_hidden_states`, so that
is the only field this node fills. It does not set `image_embeds` or
`image_sizes`, which Wan I2V does not use.

## Install

Copy or symlink this folder into ComfyUI's custom nodes directory and restart
ComfyUI:

```bash
ln -s /path/to/custom_nodes/wan_clip_bridge \
      /path/to/ComfyUI/custom_nodes/wan_clip_bridge
```

The node appears as **Wan Clip Embeds → Core CLIP Vision** in category
`wan/bridge`.

## Inputs / outputs

- Input: `image_embeds` (`WANVIDIMAGE_CLIPEMBEDS`)
- Output: `clip_vision_output` (`CLIP_VISION_OUTPUT`)

## Notes

- The node does not load models or allocate VRAM beyond moving the embedding
  tensor to ComfyUI's intermediate device.
- It only works if `WanVideoClipVisionEncode` is installed (WanVideoWrapper).
- If a future core model uses a different field from `CLIP_VISION_OUTPUT`,
  this node may need updating.
