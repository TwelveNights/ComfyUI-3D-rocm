"""Bound the paint UNet's SDPA score matrix when fused kernels aren't available."""

import math

import torch
import torch.nn.functional as F

# 128 MiB for one fp32 score tensor. The math backend needs several temporaries.
_MAX_SCORES = 32 * 1024**2


def _fused(q, k, v, mask, kwargs):
    if not q.is_cuda:
        return False
    eligible = getattr(F.scaled_dot_product_attention, "_sage_eligible", None)
    if eligible and eligible(q, k, v, mask, 0.0, False, kwargs):
        return True
    cuda = torch.backends.cuda
    try:
        params = cuda.SDPAParams(q, k, v, mask, 0.0, False, kwargs.get("enable_gqa", False))
        return cuda.can_use_flash_attention(params) or cuda.can_use_efficient_attention(params)
    except (AttributeError, TypeError, RuntimeError):
        # Older torch builds lack one or both kernel probes.
        return False


def split_value_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
    """Share all keys across query chunks. Never split causal or stochastic calls."""
    sdpa = F.scaled_dot_product_attention
    if dropout_p or is_causal:
        return sdpa(query, key, value, attn_mask, dropout_p, is_causal, **kwargs)

    d = query.shape[-1]
    if value.shape[-1] != d and value.shape[-1] % d == 0:
        # The two materials share attention weights. Fused kernels need equal head dimensions.
        return torch.cat([split_value_sdpa(query, key, v, attn_mask, **kwargs) for v in value.split(d, dim=-1)], dim=-1)
    row = math.prod(query.shape[:-2]) * key.shape[-2]
    chunk = max(1, _MAX_SCORES // max(1, row))
    if query.shape[-2] <= chunk or _fused(query, key, value, attn_mask, kwargs):
        return sdpa(query, key, value, attn_mask, **kwargs)

    outputs = []
    for start in range(0, query.shape[-2], chunk):
        mask = attn_mask
        if mask is not None and mask.ndim >= 2 and mask.shape[-2] > 1:
            mask = mask[..., start : start + chunk, :]
        outputs.append(sdpa(query[..., start : start + chunk, :], key, value, mask, **kwargs))
    return torch.cat(outputs, dim=-2)
