from ._utils import border_connected, erode_mask, normalize_image, normalize_mask, open_mask, rgb_to_hsv

# Max per-channel deviation for an enclosed white pocket to count as studio background.
_BG_COLOR_TOLERANCE = 0.08
# Neutral-white test: studio white is nearly unsaturated.
_WHITE_MAX_SATURATION = 0.15
# Pockets narrower than ~2*radius+1 px are treated as speculars/noise and kept.
_POCKET_OPEN_RADIUS = 2
# If stripping would remove more than this fraction of the silhouette, assume a white subject and skip.
_MAX_STRIP_FRACTION = 0.6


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
                "strip_enclosed_white": ("BOOLEAN", {"default": True}),
                "white_threshold": ("FLOAT", {"default": 0.92, "min": 0.50, "max": 1.00, "step": 0.01}),
                "erode_px": ("INT", {"default": 2, "min": 0, "max": 16, "step": 1}),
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
    def _strip_white(image, mask, white_threshold):
        minc, _ = image.min(dim=-1)
        _, sat, _ = rgb_to_hsv(image)
        white = ((minc >= white_threshold) & (sat <= _WHITE_MAX_SATURATION)).float()
        white_core = open_mask(white, _POCKET_OPEN_RADIUS) > 0.5

        outside_white = border_connected(white_core)
        enclosed = white_core & ~outside_white

        out = mask.clone()
        for i in range(image.shape[0]):
            m = mask[i]
            area = float(m.sum())
            if area <= 0.0:
                continue

            ref_pixels = image[i][outside_white[i]]
            if ref_pixels.shape[0] == 0:
                ref_pixels = image[i][(m < 0.5) & white_core[i]]
            pockets = enclosed[i]
            if ref_pixels.shape[0] > 0:
                ref = ref_pixels.mean(dim=0)
                close = (image[i] - ref).abs().amax(dim=-1) <= _BG_COLOR_TOLERANCE
                pockets = pockets & close

            strip = (pockets | outside_white[i]).float()
            removed = float((m * strip).sum())
            if removed > _MAX_STRIP_FRACTION * area:
                continue
            out[i] = m * (1.0 - strip)
        return out
