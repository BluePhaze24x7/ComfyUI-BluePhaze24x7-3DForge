"""Shared tensor helpers. Pure torch; images are [B, H, W, C] float 0..1, masks [B, H, W]."""

import math

import torch
import torch.nn.functional as F

EPS = 1e-6


def to_bchw(image):
    return image.permute(0, 3, 1, 2)


def to_bhwc(x):
    return x.permute(0, 2, 3, 1)


def match_batch(t, batch):
    """Repeat/cycle the leading dim of ``t`` so it has ``batch`` items."""
    n = t.shape[0]
    if n == batch:
        return t
    if n == 1:
        return t.expand(batch, *t.shape[1:]).contiguous()
    idx = torch.arange(batch, device=t.device) % n
    return t[idx]


def resize_bhwc(image, height, width, mode="bilinear"):
    if image.shape[1] == height and image.shape[2] == width:
        return image
    x = to_bchw(image)
    if mode == "nearest":
        x = F.interpolate(x, size=(height, width), mode="nearest")
    else:
        down = height < x.shape[2] or width < x.shape[3]
        x = F.interpolate(x, size=(height, width), mode=mode, align_corners=False, antialias=down)
    return to_bhwc(x)


def normalize_image(image, ref=None):
    """Ensure [B, H, W, 3] float32; optionally match device, batch and size of ``ref``."""
    if image.dim() == 3:
        image = image.unsqueeze(0)
    image = image.float()
    if image.shape[-1] == 1:
        image = image.expand(*image.shape[:-1], 3)
    elif image.shape[-1] > 3:
        image = image[..., :3]
    if ref is not None:
        image = image.to(ref.device)
        image = resize_bhwc(image, ref.shape[1], ref.shape[2])
        image = match_batch(image, ref.shape[0])
    return image.contiguous()


def normalize_mask(mask, image):
    """Accept [H, W], [B, H, W] or [B, H, W, 1] masks; return [B, H, W] matching ``image``."""
    if mask is None:
        return torch.ones(image.shape[:3], dtype=torch.float32, device=image.device)
    mask = mask.float().to(image.device)
    if mask.dim() == 2:
        mask = mask.unsqueeze(0)
    elif mask.dim() == 4:
        mask = mask[..., 0]
    h, w = image.shape[1], image.shape[2]
    if mask.shape[1] != h or mask.shape[2] != w:
        mask = F.interpolate(mask.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False).squeeze(1)
    return match_batch(mask, image.shape[0]).clamp(0.0, 1.0).contiguous()


def smoothstep(edge0, edge1, x):
    t = ((x - edge0) / max(edge1 - edge0, EPS)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def rgb_to_hsv(image):
    """Return hue (0..1), saturation, value tensors of shape [B, H, W]."""
    r, g, b = image[..., 0], image[..., 1], image[..., 2]
    maxc, _ = image[..., :3].max(dim=-1)
    minc, _ = image[..., :3].min(dim=-1)
    delta = maxc - minc
    sat = torch.where(maxc > EPS, delta / maxc.clamp_min(EPS), torch.zeros_like(maxc))
    safe = delta.clamp_min(EPS)
    hr = ((g - b) / safe) % 6.0
    hg = (b - r) / safe + 2.0
    hb = (r - g) / safe + 4.0
    hue = torch.where(maxc == r, hr, torch.where(maxc == g, hg, hb)) / 6.0
    hue = torch.where(delta > EPS, hue, torch.zeros_like(hue)) % 1.0
    return hue, sat, maxc


def gaussian_blur(image, sigma):
    """Separable Gaussian blur on a [B, H, W, C] tensor."""
    if sigma <= 0:
        return image
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, dtype=torch.float32, device=image.device)
    kernel = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    kernel = kernel / kernel.sum()
    x = to_bchw(image)
    c = x.shape[1]
    h, w = x.shape[2], x.shape[3]
    pad_mode = "reflect" if radius < h and radius < w else "replicate"
    kx = kernel.view(1, 1, 1, -1).repeat(c, 1, 1, 1)
    ky = kernel.view(1, 1, -1, 1).repeat(c, 1, 1, 1)
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode=pad_mode), kx, groups=c)
    x = F.conv2d(F.pad(x, (0, 0, radius, radius), mode=pad_mode), ky, groups=c)
    return to_bhwc(x)


def _dilate3(x):
    return F.max_pool2d(x, kernel_size=3, stride=1, padding=1)


def _cross_dilate(x):
    p = F.pad(x, (1, 1, 1, 1), mode="constant", value=0.0)
    return torch.maximum(
        torch.maximum(x, torch.maximum(p[..., :-2, 1:-1], p[..., 2:, 1:-1])),
        torch.maximum(p[..., 1:-1, :-2], p[..., 1:-1, 2:]),
    )


def dilate_mask(mask, px):
    """Grayscale dilation of a [B, H, W] mask by ``px`` pixels (octagonal, near-disk footprint)."""
    if px <= 0:
        return mask
    x = mask.unsqueeze(1)
    for i in range(int(px)):
        x = _dilate3(x) if i % 2 == 0 else _cross_dilate(x)
    return x.squeeze(1)


def erode_mask(mask, px):
    """Grayscale erosion of a [B, H, W] mask by ``px`` pixels; image borders count as foreground."""
    if px <= 0:
        return mask
    return 1.0 - dilate_mask(1.0 - mask, px)


def open_mask(mask, px):
    return dilate_mask(erode_mask(mask, px), px)


def _propagate(seed, region, max_iters, check_every=8):
    """Grow ``seed`` inside ``region`` (both [B,1,H,W] bool->float) until converged."""
    reached = seed * region
    for i in range(max_iters):
        nxt = _dilate3(reached) * region
        if i % check_every == check_every - 1:
            if torch.equal(nxt, reached):
                return nxt
        reached = nxt
    return reached


def border_connected(region, coarse_side=512):
    """Vectorized flood fill: pixels of boolean ``region`` [B, H, W] 8-connected to the image border.

    A conservative coarse pass (min-pooled so it never bridges non-region pixels) converges quickly,
    then a full-resolution pass refines thin channels and boundaries.
    """
    if region.numel() == 0:
        return region.clone()
    r = region.float().unsqueeze(1)
    b, _, h, w = r.shape
    border = torch.zeros_like(r)
    border[..., 0, :] = 1.0
    border[..., -1, :] = 1.0
    border[..., :, 0] = 1.0
    border[..., :, -1] = 1.0

    factor = max(1, int(math.ceil(max(h, w) / coarse_side)))
    seed = border
    if factor > 1:
        ph, pw = (-h) % factor, (-w) % factor
        rp = F.pad(r, (0, pw, 0, ph), mode="replicate")
        coarse_region = -F.max_pool2d(-rp, kernel_size=factor, stride=factor)
        ch, cw = coarse_region.shape[-2:]
        cborder = torch.zeros_like(coarse_region)
        cborder[..., 0, :] = 1.0
        cborder[..., -1, :] = 1.0
        cborder[..., :, 0] = 1.0
        cborder[..., :, -1] = 1.0
        coarse = _propagate(cborder, coarse_region, max_iters=4 * (ch + cw))
        up = F.interpolate(coarse, scale_factor=factor, mode="nearest")[..., :h, :w]
        seed = torch.maximum(border, up)
    full_iters = 4 * (h + w) if factor == 1 else 8 * factor + 256
    out = _propagate(seed, r, max_iters=full_iters)
    return out.squeeze(1) > 0.5
