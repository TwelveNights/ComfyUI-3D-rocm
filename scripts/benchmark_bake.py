"""Compare deterministic, pre-inpaint PBR projection against a separate release checkout."""

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import trimesh
from PIL import Image


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    from vendor.hy3dpaint.DifferentiableRenderer.MeshRender import MeshRender
    from vendor.hy3dpaint.utils.pipeline_utils import ViewProcessor

    device = torch.device(args.device)

    def clock():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    # Fixed UV layout, camera order and independent maps. No diffusion, ESRGAN, atlas packing or codecs.
    size = args.size
    mesh = trimesh.creation.icosphere(subdivisions=2)
    v = mesh.vertices[mesh.faces].reshape(-1, 3).astype(np.float32)
    f = np.arange(len(v), dtype=np.int32).reshape(-1, 3)
    x, y = np.divmod(np.arange(len(f)), 18)
    uv = (np.stack([x, y], 1)[:, None] + [[0, 0], [0.9, 0], [0, 0.9]]) / 18
    renderer = MeshRender(device=device, default_resolution=size, texture_size=size)
    renderer.set_mesh(v.copy(), f, uv.reshape(-1, 2).astype(np.float32), f)
    processor = ViewProcessor(SimpleNamespace(bake_exp=4), renderer)
    elevs = [0] * 4 + [90, -90] + [20, -20] * 12
    azims = [0, 90, 180, 270, 0, 180] + [i for i in range(0, 360, 30) for _ in range(2)]
    weights = [1, 0.1, 0.5, 0.1, 0.05, 0.05] + [0.01] * 24
    rng = np.random.default_rng(123)
    images = [Image.fromarray(rng.integers(256, size=(size, size, 3), dtype=np.uint8)) for _ in range(12)]
    for run in range(args.repeats):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = clock()
        selected = processor.bake_view_selection(elevs, azims, weights, 6)
        middle = clock()
        if hasattr(processor, "bake_pbr"):
            texture, mask = processor.bake_pbr(images[:6], images[6:], *selected)
        else:
            color, mask = processor.bake_from_multiview(images[:6], *selected)
            material, _ = processor.bake_from_multiview(images[6:], *selected)
            texture = torch.cat([color, material], -1)
            del color, material
        end = clock()
        print(
            json.dumps(
                dict(
                    run=run,
                    select_s=middle - start,
                    bake_s=end - middle,
                    peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                )
            )
        )
        if run == args.repeats - 1:
            result = dict(texture=texture.cpu().numpy(), mask=mask.cpu().numpy())
            if args.save:
                np.savez(args.save, **result)
            if args.compare:
                with np.load(args.compare) as reference:
                    np.testing.assert_array_equal(result["mask"], reference["mask"])
                    np.testing.assert_allclose(result["texture"], reference["texture"], atol=1e-6, rtol=1e-5)
                    print("max abs difference", np.max(np.abs(result["texture"] - reference["texture"])))
        del texture, mask


if __name__ == "__main__":
    main()
