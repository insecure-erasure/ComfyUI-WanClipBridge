# ComfyUI-WanClipBridge

ComfyUI custom node that converts `WANVIDIMAGE_CLIPEMBEDS` into the core
`CLIP_VISION_OUTPUT` consumed by `WanImageToVideo`.

## When it is needed

`WanImageToVideo` (core) takes its CLIP-vision conditioning as a
`CLIP_VISION_OUTPUT`. The only node that blends two CLIP-vision embeddings is
`WanVideoClipVisionEncode` (WanVideoWrapper), through `strength_1`,
`strength_2` and `combine_embeds` (`average`, `sum`, `concat`, `batch`), and it
returns a `WANVIDIMAGE_CLIPEMBEDS` dict instead. The two types are not
interchangeable and ComfyUI cannot connect them, so a graph that needs both
fails before it runs.

The typical case is Wan 2.1 image-to-video split into chained segments, where
every segment must keep the identity of the original image while the previous
segment's last frame provides motion continuity. Blending that anchor frame
with the original image yields the required conditioning, and this node makes
it acceptable to the core sampler.

The node is not needed when the conditioning comes from a single plain CLIP
vision encode; the core `CLIPVisionEncode` output can be wired to
`WanImageToVideo` directly.

## Installation

Clone the repository into ComfyUI's custom nodes directory and restart
ComfyUI:

```bash
git clone https://github.com/insecure-erasure/ComfyUI-WanClipBridge.git \
      /path/to/ComfyUI/custom_nodes/wan_clip_bridge
```

The folder name does not have to match the repository name; ComfyUI only
requires `__init__.py` in the directory. Installing from the Git URL through
ComfyUI-Manager is equivalent.

Avoid symlinking the checkout into `custom_nodes`: ComfyUI would import the
working tree as it is, including uncommitted changes and whichever branch is
checked out. A clone kept in place always corresponds to a published commit.

The node is registered as **Wan Clip Embeds → Core CLIP Vision** in the
category `wan/bridge`.

## Conversion

`WanClipEmbedsToCore` reads the `clip_embeds` tensor of the
`WANVIDIMAGE_CLIPEMBEDS` dict and assigns it to `penultimate_hidden_states` on
a new `comfy.clip_vision.Output`. `penultimate_hidden_states` is the only field
`WanImageToVideo` reads, so `image_embeds` and `image_sizes` are left unset.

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
