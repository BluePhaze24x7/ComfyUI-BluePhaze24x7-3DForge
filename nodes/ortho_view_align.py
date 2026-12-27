import math

import torch

from ._utils import match_batch, normalize_image, normalize_mask, resize_bhwc

_BG_VALUES = {"gray": 0.5, "black": 0.0, "white": 1.0}


def mesh_view_boxes(mesh, camera_info, size):
    """Per camera, the mesh's projected (y0, y1, x0, x1) pixel box on a size x size render, using the same
    camera model as ComfyUI's Render Mesh / Bake Texture From Views."""
    from comfy_extras.nodes_mesh_postprocess import _mesh_view_camera, _mesh_view_cameras, get_mesh_batch_item

    verts = get_mesh_batch_item(mesh, 0)[0].detach().float().cpu()
    if verts.numel() == 0:
        raise ValueError("BP3D_OrthoViewAlign: the mesh has no vertices.")
    boxes = []
    for cam in _mesh_view_cameras(camera_info, verts):
        eye, f, r, u, fov, ortho_half = _mesh_view_camera(cam, verts.device)
        rel = verts - eye.float()
        if ortho_half is None:
            z = (rel @ f.float()).clamp_min(1e-6)
            tn = math.tan(0.5 * fov)
            gx, gy = (rel @ r.float()) / (z * tn), (rel @ u.float()) / (z * tn)
        else:
            gx, gy = (rel @ r.float()) / ortho_half, (rel @ u.float()) / ortho_half
        px, py = (gx + 1.0) * (0.5 * size), (1.0 - gy) * (0.5 * size)
        boxes.append((float(py.min()), float(py.max()), float(px.min()), float(px.max())))
    return boxes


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
        "outputs are black canvases. Connect mesh + camera_info (the bake's cameras, one per view) to "
        "instead fit each view to the mesh's projected silhouette box, so the bake doesn't paint a "
        "smaller or offset copy of the subject inside the mesh outline; target_height_fraction is then ignored."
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
                "mesh": ("MESH", {"tooltip": "Optional: the mesh that will be baked. With camera_info, each view "
                                             "is fitted to the mesh's projected silhouette box."}),
                "camera_info": ("LOAD3D_CAMERA", {"tooltip": "Optional: the same cameras connected to Bake Texture "
                                                             "From Views, one per view, in view order."}),
            },
        }

    def align(self, image, mask, target_height_fraction=0.83, output_size=2048, bg_color="gray",
              pbr_map_1=None, pbr_map_2=None, pbr_map_3=None, mesh=None, camera_info=None):
        image = normalize_image(image)
        mask = normalize_mask(mask, image)
        size = int(output_size)
        frac = float(target_height_fraction)
        bg = _BG_VALUES.get(bg_color, 0.5)
        pbrs = [normalize_image(p, ref=image) if p is not None else None for p in (pbr_map_1, pbr_map_2, pbr_map_3)]
        boxes = None
        if mesh is not None and camera_info is not None:
            boxes = mesh_view_boxes(mesh, camera_info, size)
            if len(boxes) != image.shape[0]:
                raise ValueError(f"BP3D_OrthoViewAlign: {image.shape[0]} views for {len(boxes)} cameras; "
                                 "connect one image per camera, in camera order.")

        out_img, out_mask = [], []
        out_pbrs = [[] for _ in pbrs]
        for i in range(image.shape[0]):
            y0, y1, x0, x1 = self._bbox(mask[i])
            bh, bw = y1 - y0, x1 - x0
            if boxes is None:
                scale = frac * size / bh
                if bw * scale > size:
                    scale = size / bw
                nh = max(1, min(size, int(round(bh * scale))))
                nw = max(1, min(size, int(round(bw * scale))))
                top, left = (size - nh) // 2, (size - nw) // 2
            else:
                # Height-driven uniform scale keeps the subject's aspect; centre on the projected mesh box.
                my0, my1, mx0, mx1 = boxes[i]
                scale = (my1 - my0) / bh
                nh = max(1, int(round(bh * scale)))
                nw = max(1, int(round(bw * scale)))
                top = int(round((my0 + my1) * 0.5 - nh * 0.5))
                left = int(round((mx0 + mx1) * 0.5 - nw * 0.5))

            def place(t, fill):
                crop = t[i:i + 1, y0:y1, x0:x1, :]
                resized = resize_bhwc(crop, nh, nw).clamp(0.0, 1.0)
                canvas = torch.full((1, size, size, t.shape[-1]), fill, dtype=torch.float32, device=t.device)
                cy0, cx0 = max(0, top), max(0, left)
                cy1, cx1 = min(size, top + nh), min(size, left + nw)
                if cy1 > cy0 and cx1 > cx0:
                    canvas[:, cy0:cy1, cx0:cx1, :] = resized[:, cy0 - top:cy1 - top, cx0 - left:cx1 - left, :]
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
