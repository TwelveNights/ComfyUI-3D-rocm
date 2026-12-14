"""Conversions shared by the nodes, independent of the ComfyUI runtime."""

import numpy as np
import torch
from PIL import Image


def foreground(image, mask=None):
    """Infer mask polarity from the border, independent of the object's area."""
    img = image[..., :3].float().clamp(0, 1)
    if mask is not None:
        alpha = mask.to(img).clamp(0, 1)
        if alpha.shape != img.shape[:2]:
            alpha = torch.nn.functional.interpolate(alpha[None, None], size=img.shape[:2], mode="bilinear")[0, 0]
        low, high = torch.aminmax(alpha)
        if not torch.isfinite(low + high):
            raise ValueError("Non-finite foreground mask")
        if high > low:
            border = torch.cat([alpha[0], alpha[-1], alpha[1:-1, 0], alpha[1:-1, -1]])
            if border.median() > (low + high) / 2:
                alpha = 1 - alpha
            return img, alpha
        # LoadImage returns a constant zero mask when no alpha channel exists.
    corners = torch.stack([img[0, 0], img[0, -1], img[-1, 0], img[-1, -1]]).median(0).values
    alpha = ((img - corners).abs().amax(-1) > 0.06).float()
    if not alpha.any():
        raise ValueError("No foreground found. Connect a nonempty mask or use a contrasting background.")
    return img, alpha


def crop_on_white(img, alpha, padding_ratio=0.1, *, symmetric=False):
    """TripoSG's preprocessing: composite on white, crop to the object and pad to a square."""
    rgb = img * alpha[..., None] + (1 - alpha[..., None])
    ys, xs = torch.nonzero(alpha > alpha.amax() * 0.5, as_tuple=True)
    if not len(ys):
        raise ValueError("Empty foreground mask")
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    crop = rgb[y0:y1, x0:x1].permute(2, 0, 1)
    h, w = crop.shape[1:]
    size = max(h, w)
    size += 2 * int(size * padding_ratio)
    pw, ph = (size - w) // 2, (size - h) // 2
    # TripoSG 1.0.5 used symmetric padding, leaving a one-pixel difference for odd crops.
    padding = (pw, pw, ph, ph) if symmetric else (pw, size - w - pw, ph, size - h - ph)
    crop = torch.nn.functional.pad(crop, padding, value=1.0)
    return Image.fromarray((crop.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8))


def pbr_tensors(mesh, color, material, downsample=False):
    """xatlas UVs use a bottom-left origin. Hunyuan packs metal in R and roughness in G."""
    uv = np.array(mesh.visual.uv, dtype=np.float32, copy=True)
    uv[:, 1] = 1 - uv[:, 1]

    def texture(pixels):
        data = torch.from_numpy(np.ascontiguousarray(pixels))[None].float().div_(255)
        if downsample:
            data = torch.nn.functional.avg_pool2d(data.movedim(-1, 1), 2).movedim(1, -1)
        return data

    mr = np.zeros_like(material)
    mr[..., 1] = material[..., 1]
    mr[..., 2] = material[..., 0]
    return dict(
        vertices=torch.from_numpy(np.array(mesh.vertices, np.float32))[None],
        faces=torch.from_numpy(np.array(mesh.faces, np.int64))[None],
        uvs=torch.from_numpy(uv)[None],
        texture=texture(color),
        metallic_roughness=texture(mr),
    )
