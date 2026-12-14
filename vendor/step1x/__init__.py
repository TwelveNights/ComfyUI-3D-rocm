"""Inference-only Step1X-3D-Geometry-1300m adapter.

Based on stepfun-ai/Step1X-3D (cb5ac94), Apache 2.0. The shape-only path
uses native Diffusers FLUX blocks without RoPE and a dense PyTorch decoder.
"""

import inspect
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        from diffusers.models.embeddings import Timesteps, TimestepEmbedding
        from diffusers.models.normalization import AdaLayerNormContinuous
        from diffusers.models.transformers.transformer_flux import FluxTransformerBlock, FluxSingleTransformerBlock

        self.time_embed = Timesteps(1280, False, 0)
        self.time_proj = TimestepEmbedding(1280, 5120, act_fn="gelu", out_dim=1280)
        self.proj_in = nn.Linear(64, 1280)
        self.proj_cross_attention = nn.Linear(1024, 1280)
        self.transformer_blocks = nn.ModuleList(FluxTransformerBlock(1280, 20, 64) for _ in range(12))
        self.single_transformer_blocks = nn.ModuleList(FluxSingleTransformerBlock(1280, 20, 64) for _ in range(24))
        self.norm_out = AdaLayerNormContinuous(1280, 1280, elementwise_affine=False, eps=1e-6)
        self.proj_out = nn.Linear(1280, 64)
        self.separate = "encoder_hidden_states" in inspect.signature(FluxSingleTransformerBlock.forward).parameters

    def forward(self, latent, timestep, context):
        t = self.time_proj(self.time_embed(timestep.expand(len(latent))).to(latent))
        x, c = self.proj_in(latent), self.proj_cross_attention(context)
        for block in self.transformer_blocks:
            c, x = block(hidden_states=x, encoder_hidden_states=c, temb=t)
        if self.separate:
            for block in self.single_transformer_blocks:
                c, x = block(hidden_states=x, encoder_hidden_states=c, temb=t)
        else:  # Diffusers 0.32
            x = torch.cat((c, x), 1)
            for block in self.single_transformer_blocks:
                x = block(hidden_states=x, temb=t)
            x = x[:, c.shape[1] :]
        return self.proj_out(self.norm_out(x, t))


class Residual(nn.Module):
    """The Michelangelo decoder packs QKV per head, not as three contiguous matrices."""

    def __init__(self, cross=False):
        super().__init__()
        self.ln_1 = nn.LayerNorm(768)
        self.ln_2 = nn.LayerNorm(768)
        self.attn = nn.Module()
        if cross:
            self.ln_3 = nn.LayerNorm(768)
            self.attn.c_q = nn.Linear(768, 768, bias=False)
            self.attn.c_kv = nn.Linear(768, 1536, bias=False)
        else:
            self.attn.c_qkv = nn.Linear(768, 2304, bias=False)
        self.attn.c_proj = nn.Linear(768, 768)
        self.mlp = nn.Module()
        self.mlp.c_fc = nn.Linear(768, 3072)
        self.mlp.c_proj = nn.Linear(3072, 768)

    def forward(self, x, kv=None):
        h = self.ln_1(x)
        if kv is None:
            q, k, v = self.attn.c_qkv(h).unflatten(-1, (12, 192)).transpose(1, 2).chunk(3, -1)
            norm = self.ln_2
        else:
            q = self.attn.c_q(h).unflatten(-1, (12, 64)).transpose(1, 2)
            k, v = kv
            norm = self.ln_3
        residual = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
        x = x + self.attn.c_proj(residual)
        return x + self.mlp.c_proj(F.gelu(self.mlp.c_fc(norm(x))))


class ShapeDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.post_kl = nn.Linear(64, 768)
        self.transformer = nn.Module()
        self.transformer.resblocks = nn.Sequential(*(Residual() for _ in range(16)))
        self.decoder = nn.Module()
        self.decoder.query_proj = nn.Linear(51, 768)
        self.decoder.cross_attn_decoder = Residual(cross=True)
        self.decoder.ln_post = nn.LayerNorm(768)
        self.decoder.output_proj = nn.Linear(768, 1)

    def forward(self, latent, resolution, check):
        from skimage.measure import marching_cubes

        z = self.transformer.resblocks(self.post_kl(latent))
        cross = self.decoder.cross_attn_decoder
        kv = cross.attn.c_kv(cross.ln_2(z)).unflatten(-1, (12, 128)).transpose(1, 2).chunk(2, -1)
        n = resolution + 1
        axis = torch.linspace(-1.05, 1.05, n, device=z.device, dtype=z.dtype)
        frequencies = 2 ** torch.arange(8, device=z.device, dtype=z.dtype)
        logits = z.new_empty(n**3)
        for start in range(0, n**3, 16384):
            check()
            i = torch.arange(start, min(start + 16384, n**3), device=z.device)
            points = axis[torch.stack((i // (n * n), i // n % n, i % n), -1)]
            angles = (points[..., None] * frequencies).flatten(1)
            query = self.decoder.query_proj(torch.cat((points, angles.sin(), angles.cos()), 1))
            x = cross(query[None], kv)
            logits[start : start + len(i)] = self.decoder.output_proj(self.decoder.ln_post(x)).flatten()
        field = logits.view(n, n, n).float().cpu().numpy()
        if not field.min() < 0 < field.max():
            raise ValueError("Step1X produced no surface. Check the reference mask.")
        v, f, _, _ = marching_cubes(field, 0, gradient_direction="ascent", allow_degenerate=False)
        return torch.from_numpy(v * (2.1 / resolution) - 1.05), torch.from_numpy(
            np.ascontiguousarray(f, dtype=np.int64)
        )


class Step1X(nn.Module):
    def __init__(self, root):
        super().__init__()
        from safetensors.torch import load_file
        from transformers import Dinov2WithRegistersConfig, Dinov2WithRegistersModel

        self.root = Path(root) / "Step1X-3D-Geometry-1300m"
        cfg = Dinov2WithRegistersConfig(
            hidden_size=1024,
            image_size=518,
            patch_size=14,
            num_register_tokens=4,
            num_attention_heads=16,
            num_hidden_layers=24,
            layer_norm_eps=1e-6,
        )
        with torch.device("meta"):
            self.visual_encoder = Dinov2WithRegistersModel(cfg)
            self.transformer = Denoiser()
            self.vae = ShapeDecoder()
        for name, prefix in [("visual_encoder", "dino_model."), ("transformer", "dit_model."), ("vae", "")]:
            mod = getattr(self, name)
            raw = load_file(str(self.root / name / "diffusion_pytorch_model.safetensors"))
            state = {k.removeprefix(prefix): v for k, v in raw.items() if k.startswith(prefix)}
            if name == "visual_encoder" and hasattr(mod.encoder.layer[0].attention, "q_proj"):
                for key in list(state):
                    dest = key.replace("attention.output.dense", "attention.o_proj")
                    for proj in ("query", "key", "value"):
                        dest = dest.replace("attention.attention." + proj, "attention." + proj[0] + "_proj")
                    state[dest] = state.pop(key)
            if name == "vae":
                state = {k: v for k, v in state.items() if not k.startswith(("encoder.", "pre_kl."))}
            mod.load_state_dict(state, strict=True, assign=True)
            mod.half()
            del state, raw
        self.eval().requires_grad_(False)

    @torch.inference_mode()
    def generate(self, image, device, seed, steps, guidance, resolution, advance, check):
        from diffusers import FlowMatchEulerDiscreteScheduler
        from PIL import Image

        pixels = torch.from_numpy(np.array(image.resize((518, 518), Image.Resampling.BICUBIC))).to(device).float() / 255
        norm = (pixels - pixels.new_tensor([0.485, 0.456, 0.406])) / pixels.new_tensor([0.229, 0.224, 0.225])
        tokens = self.visual_encoder.to(device)(norm.permute(2, 0, 1)[None].half()).last_hidden_state
        self.visual_encoder.cpu()
        cond = torch.cat([tokens[:, :1], tokens[:, 5:]], dim=1)
        cond = torch.cat([torch.zeros_like(cond), cond])
        self.transformer.to(device)
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(str(self.root / "scheduler"), local_files_only=True)
        scheduler.set_timesteps(steps, device=device)
        z = torch.randn(
            (1, 2048, 64),
            device=device,
            dtype=torch.float16,
            generator=torch.Generator(device=device).manual_seed(seed),
        )
        for i, t in enumerate(scheduler.timesteps):
            check()
            # Upstream defaults to use_zero_init=True, zero_steps=0.
            if i == 0:
                prediction = torch.zeros_like(z)
            else:
                u, c = self.transformer(z.repeat(2, 1, 1), t, cond).chunk(2)
                prediction = u + guidance * (c - u)
            z = scheduler.step(prediction, t, z).prev_sample
            advance()
        self.transformer.cpu()
        return self.vae.to(device)(z, resolution, check)
