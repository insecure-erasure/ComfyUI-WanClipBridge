"""Bridge WanVideoWrapper CLIP embeds to a core CLIP_VISION_OUTPUT.

`WanVideoClipVisionEncode` can blend two CLIP vision embeddings and returns a
`WANVIDIMAGE_CLIPEMBEDS` dict. The core `WanImageToVideo` node expects a
`CLIP_VISION_OUTPUT` instead. This bridge copies the `penultimate_hidden_states`
tensor (the one Wan I2V consumes) into a core `comfy.clip_vision.Output`.

Install this folder as a ComfyUI custom node and restart ComfyUI.
"""

from __future__ import annotations

import comfy.clip_vision
import comfy.model_management as mm


class WanClipEmbedsToCore:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_embeds": ("WANVIDIMAGE_CLIPEMBEDS",),
            }
        }

    RETURN_TYPES = ("CLIP_VISION_OUTPUT",)
    RETURN_NAMES = ("clip_vision_output",)
    FUNCTION = "convert"
    CATEGORY = "wan/bridge"
    DESCRIPTION = (
        "Converts WanVideoWrapper WANVIDIMAGE_CLIPEMBEDS into a core "
        "CLIP_VISION_OUTPUT using its penultimate_hidden_states."
    )

    def convert(self, image_embeds):
        if not isinstance(image_embeds, dict) or "clip_embeds" not in image_embeds:
            raise ValueError(
                "Expected WANVIDIMAGE_CLIPEMBEDS with a 'clip_embeds' tensor"
            )
        output = comfy.clip_vision.Output()
        output.penultimate_hidden_states = image_embeds["clip_embeds"].to(
            mm.intermediate_device()
        )
        return (output,)


NODE_CLASS_MAPPINGS = {"WanClipEmbedsToCore": WanClipEmbedsToCore}
NODE_DISPLAY_NAME_MAPPINGS = {
    "WanClipEmbedsToCore": "Wan Clip Embeds → Core CLIP Vision"
}
