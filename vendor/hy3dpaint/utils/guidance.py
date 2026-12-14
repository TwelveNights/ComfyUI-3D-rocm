"""Camera-dependent guidance for HunyuanPaint's paired PBR predictions."""


def branch_count(rescale):
    # Rescaling measures the standard deviation of the reference-only prediction.
    return 3 if rescale > 0 else 2


def view_scales(latents, azimuths, materials, guidance):
    def factor(azimuth):
        if 0 <= azimuth < 90:
            return azimuth / 90 + 1
        if 90 <= azimuth < 330:
            return 2.0
        return 5 - azimuth / 90

    return latents.new_tensor([factor(a) for a in azimuths] * materials)[:, None, None, None] * guidance


def guide(prediction, scale, rescale, rescale_fn):
    if rescale > 0:
        uncond, ref, full = prediction.chunk(3)
        guided = uncond + scale * (ref - uncond) + scale * (full - ref)
        return rescale_fn(guided, ref, guidance_rescale=rescale)
    # Both residuals have the same per-camera multiplier, so ref cancels.
    uncond, full = prediction.chunk(2)
    return uncond + scale * (full - uncond)
