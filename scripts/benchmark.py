"""Run the same ComfyUI node calls on a checkout of 1.0.5 or the current pack."""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

# Match ComfyUI main.py startup before HIP initializes in this standalone process.
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
if os.name == "nt":
    os.environ.setdefault("GPU_RESOURCE_CACHE_SIZE", "0")

import numpy as np
import torch
from PIL import Image


def load_pack(repo, comfy, cpu):
    sys.path.insert(0, str(comfy.resolve()))
    import comfy.cli_args as cli

    cli.args.cpu = cpu
    import nodes  # noqa: F401  ComfyUI must own the top-level nodes module

    spec = importlib.util.spec_from_file_location("rocm3d", repo.resolve() / "__init__.py")
    pack = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pack
    spec.loader.exec_module(pack)
    return pack.nodes


def limit_allocator(device, gib):
    """Limit only this standalone process. Device and driver allocations remain outside the cap."""
    if gib is None:
        return
    if device.type != "cuda":
        raise ValueError("--allocator-gib requires a GPU")
    fraction = gib * 1024**3 / torch.cuda.get_device_properties(device).total_memory
    if not 0 < fraction <= 1:
        raise ValueError("Requested allocator limit is outside the device capacity")
    torch.cuda.set_per_process_memory_fraction(fraction, device)


def instrument(clock):
    """For isolated benchmark processes only. Synchronize once per measured stage."""
    from rocm3d.vendor.hy3dpaint import textureGenPipeline as pipeline
    from rocm3d.vendor.hy3dpaint.utils.multiview_utils import multiviewDiffusionNet
    from rocm3d.vendor.hy3dpaint.utils.image_super_utils import imageSuperNet

    totals = {}

    def wrap(owner, name, stage):
        original = getattr(owner, name)

        def timed(*args, **kwargs):
            start = clock()
            result = original(*args, **kwargs)
            totals[stage] = totals.get(stage, 0.0) + clock() - start
            return result

        setattr(owner, name, timed)

    for method in (
        "bake_view_selection",
        "render_normal_multiview",
        "render_position_multiview",
        "bake_from_multiview",
    ):
        wrap(pipeline.ViewProcessor, method, method)
    wrap(pipeline, "mesh_uv_wrap", "xatlas")
    wrap(pipeline.MeshRender, "load_mesh", "rasterize_uv")
    wrap(pipeline.MeshRender, "uv_inpaint", "inpaint")
    wrap(multiviewDiffusionNet, "__call__", "multiview_diffusion")
    wrap(imageSuperNet, "__call__", "esrgan")
    return totals


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--comfy", required=True, type=Path)
    parser.add_argument("--models", type=Path, help="Additional ComfyUI model root")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", default=3, type=int)
    parser.add_argument("--attention", choices=["auto", "sage", "pytorch"], default="auto")
    parser.add_argument("--precision", default="fp16", choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--size", default=2048, type=int, choices=[1024, 2048, 4096])
    parser.add_argument("--resolution", default=512, type=int, choices=[512, 768])
    parser.add_argument("--views", default=6, type=int, choices=range(6, 10))
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--shape", choices=["triposg", "scribble", "triposr", "step1x"], default="triposg")
    parser.add_argument("--prompt", default="a chair")
    parser.add_argument("--shape-only", action="store_true")
    parser.add_argument("--staged", action="store_true")
    parser.add_argument("--profile", action="store_true", help="Synchronize stages separately. Adds timing overhead.")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--allocator-gib", type=float, help="Standalone PyTorch allocator cap in GiB")
    parser.add_argument("images", nargs="+", type=Path)
    args = parser.parse_args()
    if args.profile and args.shape_only:
        parser.error("--profile measures painting stages, omit --shape-only")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if len({path.stem for path in args.images}) != len(args.images):
        parser.error("Use unique input stems so GLBs do not overwrite one another")
    n = load_pack(args.repo, args.comfy, args.cpu)
    if args.models:
        import folder_paths

        for key in ("triposg", "triposr", "step1x", "hunyuan3d", "upscale_models"):
            folder_paths.add_model_folder_path(key, str(args.models.resolve() / key), is_default=True)
        # Release 1.0.5 held the two paths in module globals.
        if hasattr(n, "TRIPOSG_DIR"):
            for key, subpath in (("TRIPOSG_DIR", "triposg/TripoSG"), ("HY3D_DIR", "hunyuan3d")):
                root = args.models.resolve() / subpath
                if root.is_dir():
                    setattr(n, key, str(root))
    from comfy_extras.nodes_save_3d import mesh_item_to_glb_bytes
    import comfyui_version

    args.out.mkdir(parents=True, exist_ok=True)
    device = n.mm.get_torch_device()
    limit_allocator(device, args.allocator_gib)

    def clock():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    def peak():
        return torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None

    def reset():
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

    stages = instrument(clock) if args.profile else {}
    env = dict(
        torch=torch.__version__,
        hip=torch.version.hip,
        comfy=comfyui_version.__version__,
        device=str(torch.cuda.get_device_properties(device)) if device.type == "cuda" else str(device),
    )
    print(env, flush=True)
    with (args.out / "results.jsonl").open("w", encoding="utf8") as report, torch.inference_mode():
        for i in range(args.repeats):
            for file in args.images:
                src = Image.open(file).convert("RGBA")
                rgba = torch.from_numpy(np.array(src)).float()[None] / 255
                image, mask = rgba[..., :3], rgba[..., 3]
                reset()
                stages.clear()
                t0 = clock()
                if args.shape == "triposg":
                    model = n.TripoSGLoader.execute(args.precision).result[0]
                    mesh = n.TripoSGImageToMesh.execute(
                        model, image, 25, 7.0, args.seed, 8, attention=args.attention, mask=mask
                    ).result[0]
                elif args.shape == "scribble":
                    model = n.TripoSGScribbleLoader.execute(args.precision).result[0]
                    mesh = n.TripoSGScribbleToMesh.execute(
                        model, image, args.prompt, seed=args.seed, attention=args.attention
                    ).result[0]
                elif args.shape == "step1x":
                    model = n.Step1XLoader.execute().result[0]
                    mesh = n.Step1XImageToMesh.execute(model, image, seed=args.seed, mask=mask).result[0]
                else:
                    model = n.TripoSRLoader.execute().result[0]
                    mesh = n.TripoSRImageToMesh.execute(model, image, mask=mask).result[0]
                t1 = clock()
                shape_peak = peak()
                reset()
                if not args.shape_only:
                    paint = n.Hunyuan3DPaintLoader.execute(args.views, str(args.resolution), str(args.size)).result[0]
                    extra = {"staged": True, "tile_size": 256} if args.staged else {}
                    mesh = n.Hunyuan3DPaint.execute(
                        paint, mesh, image, mask=mask, attention=args.attention, **extra
                    ).result[0]
                t2 = clock()
                paint_peak = peak()
                path = args.out / f"{file.stem}-{i}.glb"
                path.write_bytes(mesh_item_to_glb_bytes(mesh, 0))
                t3 = clock()
                row = dict(
                    env=env,
                    config=vars(args),
                    image=file.name,
                    sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                    run=i,
                    cold=(i == 0 and file == args.images[0]),
                    stages_s=stages,
                    shape_s=t1 - t0,
                    paint_s=0 if args.shape_only else t2 - t1,
                    export_s=t3 - t2,
                    shape_peak=shape_peak,
                    paint_peak=None if args.shape_only else paint_peak,
                    total_s=t3 - t0,
                    vertices=mesh.vertices.shape[1],
                    faces=mesh.faces.shape[1],
                    texture=list(mesh.texture.shape) if mesh.texture is not None else None,
                )
                line = json.dumps(row, default=str)
                print(line, flush=True)
                print(line, file=report, flush=True)
                del mesh


if __name__ == "__main__":
    run()
