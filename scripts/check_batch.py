"""Exercise actual TripoSR, batch painting, cleanup and native GLB export on a GPU."""

import argparse
import json
import sys
from pathlib import Path

# Portable Python's ._pth can exclude the executing script directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import limit_allocator, load_pack  # noqa: E402
import numpy as np
import torch
import trimesh
from PIL import Image


@torch.inference_mode()
def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy", required=True, type=Path)
    parser.add_argument("--models", type=Path, help="Additional ComfyUI models root")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--size", type=int, choices=(1024, 2048, 4096), default=1024)
    parser.add_argument("--resolution", type=int, choices=(512, 768), default=512)
    parser.add_argument("--target-faces", type=int, default=20000)
    parser.add_argument("--downsample", action="store_true")
    parser.add_argument("--allocator-gib", type=float, help="Standalone PyTorch allocator cap in GiB")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--attention", choices=("auto", "pytorch", "sage"), default="pytorch")
    parser.add_argument("images", nargs="+", type=Path)
    args = parser.parse_args()
    n = load_pack(Path(__file__).resolve().parents[1], args.comfy, False)
    from comfy_extras.nodes_save_3d import mesh_item_to_glb_bytes
    import folder_paths

    if args.models:
        for key in ("triposr", "hunyuan3d", "upscale_models"):
            folder_paths.add_model_folder_path(key, str(args.models.resolve() / key), is_default=True)
    args.out.mkdir(parents=True, exist_ok=True)
    pixels = []
    for path in args.images:
        image = Image.open(path).convert("RGBA")
        image.thumbnail((512, 512))
        square = Image.new("RGBA", (512, 512))
        square.paste(image, ((512 - image.width) // 2, (512 - image.height) // 2))
        pixels.append(torch.from_numpy(np.array(square)))
    rgba = torch.stack(pixels).float() / 255
    image, mask = rgba[..., :3], 1 - rgba[..., 3]
    device = n.mm.get_torch_device()
    limit_allocator(device, args.allocator_gib)
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    rng = torch.cuda.get_rng_state(device)
    sr = n.TripoSRLoader.execute().result[0]
    mesh = n.TripoSRImageToMesh.execute(sr, image, mask=mask).result[0]
    config = n.Hunyuan3DPaintLoader.execute(
        6, str(args.resolution), str(args.size), args.downsample, args.target_faces
    ).result[0]
    painted = n.Hunyuan3DPaint.execute(
        config, mesh, image, attention=args.attention, mask=mask, seed=args.seed, staged=True, tile_size=256
    ).result[0]
    torch.cuda.synchronize(device)
    models = n._paint_pipeline(config).models
    mv = models["multiview_model"]
    for module in (sr, models["super_model"].model, mv.dino_v2, mv.pipeline.vae, mv.pipeline.unet):
        assert all(t.device.type == "cpu" for t in module.parameters()), type(module)
        assert all(t.device.type == "cpu" for t in module.buffers()), type(module)
    assert torch.equal(rng, torch.cuda.get_rng_state(device)), "Unexpected change to device RNG"
    print(
        json.dumps(
            dict(
                peak=torch.cuda.max_memory_allocated(device),
                live_delta=torch.cuda.memory_allocated(device) - before,
                rng_restored=bool(torch.equal(rng, torch.cuda.get_rng_state(device))),
            )
        )
    )
    assert len(painted.vertices) == len(args.images)
    size = args.size // (2 if args.downsample else 1)
    for i, path in enumerate(args.images):
        dest = args.out / f"{i}-{path.stem}.glb"
        dest.write_bytes(mesh_item_to_glb_bytes(painted, i))
        saved = trimesh.load(dest, force="mesh", process=False)
        mat = saved.visual.material
        assert len(saved.faces) > 0 and np.isfinite(saved.vertices).all()
        assert mat.baseColorTexture.size == mat.metallicRoughnessTexture.size == (size, size)
        print(dest, len(saved.faces), mat.baseColorTexture.size)


if __name__ == "__main__":
    run()
