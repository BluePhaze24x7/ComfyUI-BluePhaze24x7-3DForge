from ._utils import normalize_image, normalize_mask, rgb_to_hsv, smoothstep

_SOFT_EDGE = 0.05


class BP3D_EmissionExtractor:
    """Isolate bright, saturated glowing accents into a black-background emission map."""

    CATEGORY = "BluePhaze24x7 3D/PBR"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("emission_map", "emission_mask")
    FUNCTION = "extract"
    DESCRIPTION = (
        "Keeps pixels inside the mask whose brightness (HSV value, so saturated reds/blues still qualify) "
        "is above luminance_threshold AND whose saturation is above saturation_threshold. Neutral specular "
        "highlights and the studio background are rejected. Output is RGB on black, scaled by intensity."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "luminance_threshold": ("FLOAT", {"default": 0.72, "min": 0.0, "max": 1.0, "step": 0.01}),
                "saturation_threshold": ("FLOAT", {"default": 0.45, "min": 0.0, "max": 1.0, "step": 0.01}),
                "intensity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 5.0, "step": 0.05}),
            }
        }

    def extract(self, image, mask, luminance_threshold=0.72, saturation_threshold=0.45, intensity=1.0):
        image = normalize_image(image)
        mask = normalize_mask(mask, image)
        _, sat, val = rgb_to_hsv(image)
        lt, st = float(luminance_threshold), float(saturation_threshold)
        weight = smoothstep(lt, lt + _SOFT_EDGE, val) * smoothstep(st, st + _SOFT_EDGE, sat) * mask
        emission = (image * weight.unsqueeze(-1) * float(intensity)).clamp(0.0, 1.0)
        return (emission, weight.clamp(0.0, 1.0))
