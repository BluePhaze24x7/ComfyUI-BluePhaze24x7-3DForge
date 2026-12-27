import torch

from ._utils import border_connected, erode_mask, normalize_image, normalize_mask, rgb_to_hsv

# Per-channel colour tolerance around the measured studio backdrop: base slack plus the backdrop's own
# spread (gradients/noise), capped so subject whites are not swallowed.
_BG_TOLERANCE_MIN = 0.02
_BG_TOLERANCE_MAX = 0.08
# Neutral-white test: studio white is nearly unsaturated.
_WHITE_MAX_SATURATION = 0.15
# If stripping would remove more than this fraction of the silhouette, assume a white subject and skip.
_MAX_STRIP_FRACTION = 0.6
# Cap on backdrop samples used for the robust median/quantile estimate (torch.quantile size limit).
_MAX_REF_SAMPLES = 1 << 20


class BP3D_MaskCleanup:
    """Strip enclosed white studio pockets from a silhouette mask and erode away white edge halos."""

    CATEGORY = "BluePhaze24x7 3D/Masking"
    RETURN_TYPES = ("MASK", "IMAGE")
    RETURN_NAMES = ("cleaned_mask", "masked_image")
    FUNCTION = "cleanup"
    DESCRIPTION = (
        "Removes white studio-background pockets trapped inside the silhouette (e.g. gaps between legs "
        "or capes that a border flood fill misses) and erodes the mask to kill white edge halos before "
        "texture projection."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "strip_enclosed_white": ("BOOLEAN", {"default": True, "tooltip": "Remove white studio-background pockets trapped inside silhouettes (auto-skipped on mostly white subjects)."}),
                "white_threshold": ("FLOAT", {"default": 0.92, "min": 0.50, "max": 1.00, "step": 0.01, "tooltip": "Minimum RGB brightness to treat as studio white; lower if off-white pockets remain, raise if light armor is clipped."}),
                "erode_px": ("INT", {"default": 2, "min": 0, "max": 16, "step": 1, "tooltip": "Mask erosion in pixels: 2 kills white edge halos cleanly; higher values thin out fine straps or hair."}),
            }
        }

    def cleanup(self, image, mask, strip_enclosed_white=True, white_threshold=0.92, erode_px=2):
        image = normalize_image(image)
        mask = normalize_mask(mask, image)

        if strip_enclosed_white:
            mask = self._strip_white(image, mask, float(white_threshold))
        cleaned = erode_mask(mask, int(erode_px)).clamp(0.0, 1.0)
        masked_image = image * cleaned.unsqueeze(-1)
        return (cleaned, masked_image)

    @staticmethod
    def _backdrop_match(image, ref_pixels):
        """Boolean [H, W]: pixels whose colour matches the studio backdrop sampled in ``ref_pixels``."""
        if ref_pixels.shape[0] > _MAX_REF_SAMPLES:
            step = -(-ref_pixels.shape[0] // _MAX_REF_SAMPLES)
            ref_pixels = ref_pixels[::step]
        ref = ref_pixels.median(dim=0).values
        spread = torch.quantile((ref_pixels - ref).abs().amax(dim=-1), 0.95)
        tol = float((spread + _BG_TOLERANCE_MIN).clamp(max=_BG_TOLERANCE_MAX))
        return (image - ref).abs().amax(dim=-1) <= tol

    @classmethod
    def _strip_white(cls, image, mask, white_threshold):
        minc, _ = image.min(dim=-1)
        _, sat, _ = rgb_to_hsv(image)
        white = (minc >= white_threshold) & (sat <= _WHITE_MAX_SATURATION)
        # The border-connected white is the visible studio backdrop; it only serves as the colour
        # reference. Every white pixel (enclosed pockets of any width, or border-connected white the
        # segmenter kept) is stripped iff it matches that backdrop colour, so subject whites that differ
        # from it (e.g. clipped speculars brighter than the backdrop) survive regardless of size.
        outside_white = border_connected(white)

        out = mask.clone()
        for i in range(image.shape[0]):
            m = mask[i]
            area = float(m.sum())
            if area <= 0.0:
                continue

            ref_pixels = image[i][outside_white[i]]
            if ref_pixels.shape[0] == 0:
                ref_pixels = image[i][(m < 0.5) & white[i]]
            strip = white[i]
            if ref_pixels.shape[0] > 0:
                strip = strip & cls._backdrop_match(image[i], ref_pixels)

            strip = strip.float()
            removed = float((m * strip).sum())
            if removed > _MAX_STRIP_FRACTION * area:
                continue
            out[i] = m * (1.0 - strip)
        return out
