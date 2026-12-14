"""Inference adapter for stabilityai/TripoSR, based on VAST-AI-Research/TripoSR (107cefd).

Copyright (c) 2024 Tripo AI & Stability AI. See LICENSE. Only the released
architecture is supported. No dynamic imports from downloaded configuration.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def prepare_image(rgb, alpha):
    # Frame the foreground at 85% on middle gray, as in upstream run.py.
    y, x = torch.where(alpha > alpha.max() * 0.01)
    if not len(y):
        raise ValueError("Empty TripoSR foreground")
    data = ((rgb - 0.5) * alpha[..., None]).movedim(-1, 0)
    crop = data[:, y.min() : y.max() + 1, x.min() : x.max() + 1]
    h, w = crop.shape[-2:]
    side = int(max(h, w) / 0.85)
    dy, dx = (side - h) // 2, (side - w) // 2
    data = F.pad(crop, (dx, side - w - dx, dy, side - h - dy)) + 0.5
    return F.interpolate(data[None], (512, 512), mode="bilinear", align_corners=False, antialias=True)


def surface(density, threshold):
    from skimage.measure import marching_cubes

    if not density.min() < threshold < density.max():
        raise ValueError("TripoSR density did not cross the threshold. Try a different threshold or mask.")
    # skimage returns XYZ in our grid order. Map the reference camera (+X) to glTF front (+Z), with +Z up mapped to +Y.
    v, f, _, _ = marching_cubes(density, threshold, gradient_direction="ascent", allow_degenerate=False)
    v = (v / (len(density) - 1) * 2 - 1) * 0.87
    v = np.stack((v[:, 1], v[:, 2], v[:, 0]), axis=1)
    return torch.from_numpy(v), torch.from_numpy(np.ascontiguousarray(f, dtype=np.int64))


class TripoSR(nn.Module):
    def __init__(self):
        super().__init__()
        from diffusers.models.attention import BasicTransformerBlock
        from transformers import ViTConfig, ViTModel

        self.image_tokenizer = nn.Module()
        self.image_tokenizer.model = ViTModel(ViTConfig(layer_norm_eps=1e-12))
        self.tokenizer = nn.Module()
        self.tokenizer.embeddings = nn.Parameter(torch.empty(3, 1024, 32, 32))
        self.backbone = nn.Module()
        self.backbone.norm = nn.GroupNorm(32, 1024, eps=1e-6)
        self.backbone.proj_in = nn.Linear(1024, 1024)
        self.backbone.transformer_blocks = nn.ModuleList(
            BasicTransformerBlock(1024, 16, 64, cross_attention_dim=768) for _ in range(16)
        )
        self.backbone.proj_out = nn.Linear(1024, 1024)
        self.post_processor = nn.Module()
        self.post_processor.upsample = nn.ConvTranspose2d(1024, 40, kernel_size=2, stride=2)
        self.decoder = nn.Module()
        layers = []
        for c in [120] + [64] * 8:
            layers.extend([nn.Linear(c, 64), nn.SiLU()])
        self.decoder.layers = nn.Sequential(*layers, nn.Linear(64, 4))

    @classmethod
    def load(cls, path):
        # Safe tensor-only deserialization. No rembg, torchmcubes or second DINO download.
        weights = torch.load(Path(path) / "model.ckpt", map_location="cpu", weights_only=True)
        with torch.random.fork_rng(devices=[]):
            model = cls()
        if hasattr(model.image_tokenizer.model, "layers"):  # transformers 5
            updates = {
                "encoder.layer.": "layers.",
                "attention.attention.query.": "attention.q_proj.",
                "attention.attention.key.": "attention.k_proj.",
                "attention.attention.value.": "attention.v_proj.",
                "attention.output.dense.": "attention.o_proj.",
                "intermediate.dense.": "mlp.fc1.",
                "output.dense.": "mlp.fc2.",
            }
            for key in list(weights):
                if key.startswith("image_tokenizer."):
                    dest = key
                    for old, new in updates.items():
                        dest = dest.replace(old, new)
                    weights[dest] = weights.pop(key)
        model.load_state_dict(weights, strict=True)
        return model.eval().requires_grad_(False)

    def planes(self, image, check):
        mean = image.new_tensor([0.485, 0.456, 0.406])[:, None, None]
        std = image.new_tensor([0.229, 0.224, 0.225])[:, None, None]
        context = self.image_tokenizer.model((image - mean) / std, interpolate_pos_encoding=True).last_hidden_state
        tokens = self.tokenizer.embeddings.permute(1, 0, 2, 3).reshape(1, 1024, -1)
        h = self.backbone.proj_in(self.backbone.norm(tokens).transpose(1, 2))
        for block in self.backbone.transformer_blocks:
            check()
            h = block(h, encoder_hidden_states=context)
        h = tokens + self.backbone.proj_out(h).transpose(1, 2)
        return self.post_processor.upsample(h.reshape(1024, 3, 32, 32).transpose(0, 1))

    @torch.inference_mode()
    def reconstruct(self, image, resolution, threshold, progress):
        planes = self.planes(image, progress)
        # Allocate one scalar volume and query bounded chunks of XY/XZ/YZ plane features.
        axis = torch.linspace(-1, 1, resolution, device=image.device)
        density = axis.new_empty(resolution**3)
        for start in range(0, density.numel(), 65536):
            progress()
            i = torch.arange(start, min(start + 65536, density.numel()), device=image.device)
            x, y, z = axis[i // (resolution**2)], axis[i // resolution % resolution], axis[i % resolution]
            grid = torch.stack((x, y, x, z, y, z), 0).reshape(3, 2, -1).transpose(1, 2)
            features = F.grid_sample(planes, grid[:, None], align_corners=False).reshape(120, -1).T
            values = self.decoder.layers(features)[:, 0]
            density[start : start + len(i)] = (values - 1).exp()
        return surface(density.view(resolution, resolution, resolution).cpu().numpy(), threshold)
