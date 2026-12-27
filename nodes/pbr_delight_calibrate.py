import torch

from ._utils import gaussian_blur, normalize_image, normalize_mask, rgb_to_hsv, smoothstep

# Gold/brass hue window in degrees (orange-yellow), with soft edges.
_GOLD_HUE_DEG = (30.0, 60.0)
_GOLD_HUE_SOFT_DEG = 8.0
_GOLD_MIN_VALUE = 0.25
_DIELECTRIC_SAT_RAMP = 0.15
_DEFAULT_BG_FLOOR = 0.33


class BP3D_FrequencyDelight:
    """Frequency-separated delighting: Marigold low-frequency shadow lift + raw high-frequency detail."""

    CATEGORY = "BluePhaze24x7 3D/PBR"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("delit_albedo",)
    FUNCTION = "delight"
    DESCRIPTION = (
        "Blends low_freq_blend of Marigold's blurred (low-frequency) albedo with the remaining share of the "
        "raw image's low frequencies, then adds back 100% of the raw image's high-frequency detail. "
        "blur_radius is the Gaussian sigma in pixels."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "raw_image": ("IMAGE",),
                "marigold_albedo": ("IMAGE",),
                "low_freq_blend": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Share of Marigold's delit low frequencies (0.35 balanced; higher lifts baked shadows more but can flatten contrast)."}),
                "blur_radius": ("FLOAT", {"default": 12.0, "min": 1.0, "max": 64.0, "step": 0.5, "tooltip": "Gaussian sigma separating low-frequency lighting from high-frequency surface detail."}),
            }
        }

    def delight(self, raw_image, marigold_albedo, low_freq_blend=0.35, blur_radius=12.0):
        raw = normalize_image(raw_image)
        mari = normalize_image(marigold_albedo, ref=raw)
        blend = float(low_freq_blend)
        sigma = float(blur_radius)

        raw_low = gaussian_blur(raw, sigma)
        mari_low = gaussian_blur(mari, sigma)
        high = raw - raw_low
        out = blend * mari_low + (1.0 - blend) * raw_low + high
        return (out.clamp(0.0, 1.0),)


class BP3D_PBRCalibrator:
    """Correct Marigold-IID-Appearance metallic bias and calibrate roughness into physical ranges."""

    CATEGORY = "BluePhaze24x7 3D/PBR"
    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("calibrated_metallic", "calibrated_roughness")
    FUNCTION = "calibrate"
    DESCRIPTION = (
        "Removes the background metallic floor (auto-estimated from outside the mask when "
        "bg_metallic_floor < 0), pushes saturated non-gold dielectrics (cloth, leather, wood) toward 0 "
        "metallic while keeping neutral and gold metals metallic, and maps roughness between the cloth "
        "and metal ranges according to the calibrated metalness."
    )

    @classmethod
    def INPUT_TYPES(cls):
        rng = {"min": 0.0, "max": 1.0, "step": 0.01}
        return {
            "required": {
                "albedo": ("IMAGE",),
                "raw_metallic": ("IMAGE",),
                "raw_roughness": ("IMAGE",),
                "mask": ("MASK",),
                "bg_metallic_floor": ("FLOAT", {"default": 0.33, "min": -1.0, "max": 0.9, "step": 0.01, "tooltip": "Bias subtracted from metallic: 0.33 for Marigold IID, -1.0 auto-estimates from background, 0.0 for TRELLIS.2 O-Voxel PBR."}),
                "dielectric_sat_threshold": ("FLOAT", {"default": 0.28, **rng, "tooltip": "Saturation above which non-gold pixels are suppressed toward 0 metallic (cloth/leather/wood)."}),
                "protect_gold_hue": ("BOOLEAN", {"default": True, "tooltip": "Preserve warm yellow/orange hues (gold, brass, copper) from dielectric metallic suppression."}),
                "cloth_roughness_min": ("FLOAT", {"default": 0.70, **rng}),
                "cloth_roughness_max": ("FLOAT", {"default": 0.92, **rng}),
                "metal_roughness_min": ("FLOAT", {"default": 0.26, **rng}),
                "metal_roughness_max": ("FLOAT", {"default": 0.56, **rng}),
            }
        }

    def calibrate(self, albedo, raw_metallic, raw_roughness, mask, bg_metallic_floor=0.33,
                  dielectric_sat_threshold=0.28, protect_gold_hue=True,
                  cloth_roughness_min=0.70, cloth_roughness_max=0.92,
                  metal_roughness_min=0.26, metal_roughness_max=0.56):
        albedo = normalize_image(albedo)
        metal = normalize_image(raw_metallic, ref=albedo).mean(dim=-1)
        rough = normalize_image(raw_roughness, ref=albedo).mean(dim=-1)
        mask = normalize_mask(mask, albedo)

        floor = self._floor(metal, mask, float(bg_metallic_floor))
        m = ((metal - floor) / (1.0 - floor).clamp_min(1e-3)).clamp(0.0, 1.0)

        hue, sat, val = rgb_to_hsv(albedo)
        thr = float(dielectric_sat_threshold)
        dielectric = smoothstep(thr, thr + _DIELECTRIC_SAT_RAMP, sat)
        if protect_gold_hue:
            deg = hue * 360.0
            lo, hi = _GOLD_HUE_DEG
            in_band = smoothstep(lo - _GOLD_HUE_SOFT_DEG, lo, deg) * (1.0 - smoothstep(hi, hi + _GOLD_HUE_SOFT_DEG, deg))
            gold = in_band * smoothstep(_GOLD_MIN_VALUE - 0.05, _GOLD_MIN_VALUE + 0.05, val)
            dielectric = dielectric * (1.0 - gold)
        m = m * (1.0 - dielectric)

        c_lo, c_hi = sorted((float(cloth_roughness_min), float(cloth_roughness_max)))
        k_lo, k_hi = sorted((float(metal_roughness_min), float(metal_roughness_max)))
        lo_t = c_lo + (k_lo - c_lo) * m
        hi_t = c_hi + (k_hi - c_hi) * m
        r = lo_t + rough.clamp(0.0, 1.0) * (hi_t - lo_t)

        m = m * mask
        r = r * mask + c_hi * (1.0 - mask)
        to_img = lambda t: t.clamp(0.0, 1.0).unsqueeze(-1).expand(*t.shape, 3).contiguous()
        return (to_img(m), to_img(r))

    @staticmethod
    def _floor(metal, mask, floor_value):
        """Per-batch [B, 1, 1] floor; negative input means auto-estimate from background pixels."""
        b = metal.shape[0]
        if floor_value >= 0.0:
            return torch.full((b, 1, 1), floor_value, dtype=metal.dtype, device=metal.device)
        floors = []
        for i in range(b):
            bg = metal[i][mask[i] < 0.5]
            if bg.numel() >= 16:
                floors.append(float(bg.median().clamp(0.0, 0.9)))
            else:
                floors.append(_DEFAULT_BG_FLOOR)
        return torch.tensor(floors, dtype=metal.dtype, device=metal.device).view(b, 1, 1)
