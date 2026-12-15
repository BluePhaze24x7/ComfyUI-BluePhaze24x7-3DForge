import torch

from ._utils import match_batch, normalize_image, normalize_mask, resize_bhwc

_BG_VALUES = {"gray": 0.5, "black": 0.0, "white": 1.0}


class BP3D_OrthoViewAlign:
    """Scale and center a subject to a fixed orthographic height fraction, keeping PBR maps pixel-locked."""

    CATEGORY = "BluePhaze24x7 3D/Alignment"
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("aligned_image", "aligned_mask", "aligned_pbr_1", "aligned_pbr_2", "aligned_pbr_3")
    FUNCTION = "align"
    DESCRIPTION = (
        "Crops to the mask's tight bounding box and rescales/centers the subject so its height fills "
        "target_height_fraction of a square canvas (matching CreateCameraInfo's ~83% ortho framing). "
        "The identical transform is applied to the mask and every connected PBR map; unconnected PBR "
        "outputs are black canvases."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "target_height_fraction": ("FLOAT", {"default": 0.83, "min": 0.50, "max": 0.98, "step": 0.01}),
                "output_size": ("INT", {"default": 2048, "min": 256, "max": 4096, "step": 64}),
                "bg_color": (["gray", "black", "white"], {"default": "gray"}),
            },
            "optional": {
                "pbr_map_1": ("IMAGE",),
                "pbr_map_2": ("IMAGE",),
                "pbr_map_3": ("IMAGE",),
            },
        }

    def align(self, image, mask, target_height_fraction=0.83, output_size=2048, bg_color="gray",
              pbr_map_1=None, pbr_map_2=None, pbr_map_3=None):
        image = normalize_image(image)
        mask = normalize_mask(mask, image)
        size = int(output_size)
        frac = float(target_height_fraction)
        bg = _BG_VALUES.get(bg_color, 0.5)
        pbrs = [normalize_image(p, ref=image) if p is not None else None for p in (pbr_map_1, pbr_map_2, pbr_map_3)]

        out_img, out_mask = [], []
        out_pbrs = [[] for _ in pbrs]
        for i in range(image.shape[0]):
            y0, y1, x0, x1 = self._bbox(mask[i])
            bh, bw = y1 - y0, x1 - x0
            scale = frac * size / bh
            if bw * scale > size:
                scale = size / bw
            nh = max(1, min(size, int(round(bh * scale))))
            nw = max(1, min(size, int(round(bw * scale))))
            top, left = (size - nh) // 2, (size - nw) // 2

            def place(t, fill):
                crop = t[i:i + 1, y0:y1, x0:x1, :]
                resized = resize_bhwc(crop, nh, nw).clamp(0.0, 1.0)
                canvas = torch.full((1, size, size, t.shape[-1]), fill, dtype=torch.float32, device=t.device)
                canvas[:, top:top + nh, left:left + nw, :] = resized
                return canvas

            out_img.append(place(image, bg))
            out_mask.append(place(mask.unsqueeze(-1), 0.0)[..., 0])
            for k, p in enumerate(pbrs):
                if p is not None:
                    out_pbrs[k].append(place(p, 0.0))

        aligned_image = torch.cat(out_img, dim=0)
        aligned_mask = torch.cat(out_mask, dim=0)
        black = torch.zeros_like(aligned_image)
        aligned_pbrs = [torch.cat(lst, dim=0) if lst else black.clone() for lst in out_pbrs]
        return (aligned_image, aligned_mask, *aligned_pbrs)

    @staticmethod
    def _bbox(m):
        """Tight foreground bbox (half-open); the whole frame if the mask is empty."""
        h, w = m.shape
        fg = m > 0.5
        if not bool(fg.any()):
            return 0, h, 0, w
        rows = torch.nonzero(fg.any(dim=1)).flatten()
        cols = torch.nonzero(fg.any(dim=0)).flatten()
        return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
