"""
TripoSG (image -> mesh) and Hunyuan3D-2.1 Paint (mesh + image -> PBR-textured mesh) as ComfyUI nodes, without CUDA or
C++ extensions, so they run on AMD GPUs (ROCm, Linux and Windows) as well as NVIDIA. Meshes are ComfyUI MESH objects,
so ComfyUI's own nodes do background removal, Hunyuan3D-2.1 shape generation, decimation and GLB export.
"""

import contextlib
import logging
import os
import time

import comfy.model_management as mm
from comfy.utils import ProgressBar
import numpy as np
import torch
from comfy_api.latest import IO, Types
from PIL import Image

from .mesh_io import crop_on_white, foreground, pbr_tensors
from .model_store import model_directory, paint_models
from .rocm_attention import use_sage_attention

log = logging.getLogger(__name__)

_cache = {}

ATTENTION = ["auto", "sage", "pytorch"]
ATTENTION_TOOLTIP = "auto: SageAttention when installed (much faster on AMD), else PyTorch's attention"


@contextlib.contextmanager
def backends(mode):
    """While the node runs: SageAttention for torch's scaled_dot_product_attention, and on ROCm MIOpen convolutions,
    which ComfyUI turns off (the painter's convolutions are 2.5x slower without them on Windows). Restored after."""
    import torch.nn.functional as F

    set_fast = torch.version.hip and "MIOPEN_FIND_MODE" not in os.environ
    saved_sdpa, saved_cudnn = F.scaled_dot_product_attention, torch.backends.cudnn.enabled
    try:
        if mode != "pytorch" and not use_sage_attention() and mode == "sage":
            raise RuntimeError("attention=sage requires SageAttention. See the ComfyUI-3D-rocm README.")
        if set_fast:
            os.environ["MIOPEN_FIND_MODE"] = "FAST"
        if torch.version.hip:
            torch.backends.cudnn.enabled = True
        yield
    finally:
        if set_fast:
            os.environ.pop("MIOPEN_FIND_MODE", None)
        F.scaled_dot_product_attention = saved_sdpa
        torch.backends.cudnn.enabled = saved_cudnn


def check():
    mm.throw_exception_if_processing_interrupted()


def reserve(gib):
    check()
    device = mm.get_torch_device()
    if device.type != "cpu":
        mm.free_memory(int(gib * 1024**3), device)
    return device


def offload(pipe):
    pipe.to("cpu")
    scheduler = getattr(pipe, "scheduler", None)
    if scheduler is not None:
        # .to() does not move diffusers scheduler history after a run or interruption.
        for key, value in vars(scheduler).items():
            if torch.is_tensor(value):
                setattr(scheduler, key, value.cpu())
            elif isinstance(value, list) and any(torch.is_tensor(x) for x in value):
                setattr(scheduler, key, [x.cpu() if torch.is_tensor(x) else x for x in value])


def step_callback(progress):
    def on_step(pipe, step, timestep, kwargs):
        check()
        progress.update(1)
        return {}

    return on_step


def batch_mask(mask, index):
    if mask is None or mask.ndim == 2:
        return mask
    if not len(mask):
        raise ValueError("The mask batch is empty")
    return mask[min(index, len(mask) - 1)]


def mesh_items(mesh):
    for i in range(mesh.vertices.shape[0]):
        v, f = mesh.vertices[i], mesh.faces[i]
        if mesh.vertex_counts is not None:
            v, f = v[: int(mesh.vertex_counts[i])], f[: int(mesh.face_counts[i])]
        yield v.float().cpu().numpy(), f.long().cpu().numpy()


# --------------------------------------------------------------------------------------------------- TripoSG


class TripoSGLoader(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="TripoSGLoaderROCm",
            display_name="TripoSG Loader (ROCm)",
            category="3d/TripoSG",
            description="Loads TripoSG (downloaded to models/triposg on first use, 7.5 GB).",
            inputs=[IO.Combo.Input("precision", options=["fp16", "bf16", "fp32"], default="fp16")],
            outputs=[IO.Custom("TRIPOSG_MODEL").Output(display_name="model")],
        )

    @classmethod
    def execute(cls, precision):
        return _load_triposg("TripoSG", precision)


def _load_triposg(name, precision):
    path = model_directory("triposg", name)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[precision]
    key = (name, precision, path)
    if key not in _cache:
        if name == "TripoSG":
            from triposg.pipelines.pipeline_triposg import TripoSGPipeline as Pipeline
        else:
            from triposg.pipelines.pipeline_triposg_scribble import TripoSGScribblePipeline as Pipeline
        with torch.random.fork_rng(devices=[]):
            _cache[key] = Pipeline.from_pretrained(path, torch_dtype=dtype, local_files_only=True).to(dtype=dtype)
    return IO.NodeOutput({"pipe": _cache[key], "dtype": dtype})


def _generate(model, images, steps, seed, attention, keep_loaded, prepare, **kwargs):
    pipe = model["pipe"]
    device = reserve(11 if model["dtype"] == torch.float32 else 6)
    progress = ProgressBar((steps + 1) * len(images))
    meshes = []
    success = False
    hook = pipe.vae.decoder.register_forward_pre_hook(lambda *_: check())
    try:
        with backends(attention):
            pipe.to(device)
            for i, image in enumerate(images):
                check()
                output = pipe(
                    image=prepare(image, i),
                    num_inference_steps=steps,
                    generator=torch.Generator(device=device).manual_seed(seed + i),
                    callback_on_step_end=step_callback(progress),
                    **kwargs,
                )
                vertices, faces = output.samples[0]
                if vertices is None or not len(faces):
                    raise RuntimeError("TripoSG produced no surface for this input")
                meshes.append(
                    (
                        torch.from_numpy(np.ascontiguousarray(vertices, dtype=np.float32)),
                        torch.from_numpy(np.ascontiguousarray(faces, dtype=np.int64)),
                    )
                )
                progress.update(1)
        success = True
    finally:
        hook.remove()
        if not keep_loaded or not success:
            offload(pipe)
            mm.soft_empty_cache()
    return IO.NodeOutput(_pack(meshes))


class TripoSGImageToMesh(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="TripoSGImageToMeshROCm",
            display_name="TripoSG Image to Mesh (ROCm)",
            category="3d/TripoSG",
            description="Image of a single object -> untextured mesh. Connect the object's mask (e.g. from Remove "
            "Background) unless the background is plain.",
            inputs=[
                IO.Custom("TRIPOSG_MODEL").Input("model"),
                IO.Image.Input("image"),
                IO.Mask.Input("mask", optional=True),
                IO.Int.Input(
                    "steps", default=25, min=1, max=100, tooltip="50 = upstream default; 25 is as good for most objects"
                ),
                IO.Float.Input("guidance", default=7.0, min=0.0, max=20.0, step=0.1),
                IO.Int.Input("seed", default=42, min=0, max=0xFFFFFFFF, control_after_generate=True),
                IO.Int.Input(
                    "octree_depth",
                    default=8,
                    min=6,
                    max=9,
                    tooltip="Surface resolution: 8 = 256³ "
                    "(~300K faces, plenty for game assets), 9 = 512³ (~1.2M faces, upstream default)",
                ),
                IO.Combo.Input("attention", options=ATTENTION, default="auto", tooltip=ATTENTION_TOOLTIP),
                IO.Boolean.Input(
                    "keep_loaded",
                    default=False,
                    tooltip="Keep the model on the GPU between runs (otherwise it waits in CPU memory)",
                ),
            ],
            outputs=[IO.Mesh.Output()],
        )

    @classmethod
    def execute(cls, model, image, steps, guidance, seed, octree_depth, attention="auto", keep_loaded=False, mask=None):
        def prepare(img, i):
            return crop_on_white(*foreground(img, batch_mask(mask, i)), symmetric=True)

        return _generate(
            model,
            image,
            steps,
            seed,
            attention,
            keep_loaded,
            prepare,
            guidance_scale=guidance,
            flash_octree_depth=octree_depth,
        )


class TripoSGScribbleLoader(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="TripoSGScribbleLoaderROCm",
            display_name="TripoSG Scribble Loader (ROCm)",
            category="3d/TripoSG",
            inputs=[IO.Combo.Input("precision", options=["fp16", "bf16", "fp32"], default="fp16")],
            outputs=[IO.Custom("TRIPOSG_SCRIBBLE").Output(display_name="model")],
        )

    @classmethod
    def execute(cls, precision):
        return _load_triposg("TripoSG-scribble", precision)


class TripoSGScribbleToMesh(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="TripoSGScribbleToMeshROCm",
            display_name="TripoSG Scribble to Mesh (ROCm)",
            category="3d/TripoSG",
            inputs=[
                IO.Custom("TRIPOSG_SCRIBBLE").Input("model"),
                IO.Image.Input("sketch"),
                IO.String.Input("prompt", multiline=True, default="a wooden chair"),
                IO.Int.Input("seed", default=42, min=0, max=0xFFFFFFFF, control_after_generate=True),
                IO.Int.Input("steps", default=16, min=1, max=100),
                IO.Float.Input("prompt_confidence", default=1.0, min=0.0, max=5.0, step=0.05),
                IO.Float.Input("scribble_confidence", default=0.4, min=0.0, max=5.0, step=0.05),
                IO.Combo.Input("attention", options=ATTENTION, default="auto", tooltip=ATTENTION_TOOLTIP),
                IO.Boolean.Input("keep_loaded", default=False),
            ],
            outputs=[IO.Mesh.Output()],
        )

    @classmethod
    def execute(
        cls,
        model,
        sketch,
        prompt,
        seed=42,
        steps=16,
        prompt_confidence=1.0,
        scribble_confidence=0.4,
        attention="auto",
        keep_loaded=False,
    ):
        def prepare(img, i):
            return Image.fromarray(img[..., :3].clamp(0, 1).mul(255).round().byte().cpu().numpy())

        # Upstream's CFG-distilled model uses dense 256^3 extraction to avoid flash decoder boundaries.
        return _generate(
            model,
            sketch,
            steps,
            seed,
            attention,
            keep_loaded,
            prepare,
            prompt=prompt,
            guidance_scale=0,
            use_flash_decoder=False,
            dense_octree_depth=8,
            hierarchical_octree_depth=8,
            attention_kwargs={
                "cross_attention_scale": prompt_confidence,
                "cross_attention_2_scale": scribble_confidence,
            },
        )


def _pack(meshes):
    if len(meshes) == 1:
        v, f = meshes[0]
        return Types.MESH(vertices=v[None], faces=f[None])
    from comfy_extras.nodes_save_3d import pack_variable_mesh_batch

    return pack_variable_mesh_batch([m[0] for m in meshes], [m[1] for m in meshes])


# ------------------------------------------------------------------------------------------- Hunyuan3D-2.1 Paint


class Hunyuan3DPaintLoader(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Hunyuan3DPaintLoaderROCm",
            display_name="Hunyuan3D-2.1 Paint Loader (ROCm)",
            category="3d/Hunyuan3D",
            description="Settings for Hunyuan3D-2.1's PBR texture painter. Models are downloaded on first use to "
            "models/hunyuan3d (9 GB) and models/upscale_models.",
            inputs=[
                IO.Int.Input("views", default=6, min=6, max=9, tooltip="Generated views (6-9)"),
                IO.Combo.Input("view_resolution", options=["512", "768"], default="512"),
                IO.Combo.Input(
                    "texture_size",
                    options=["1024", "2048", "4096"],
                    default="2048",
                    tooltip="Size of the baked texture maps (upstream: 4096)",
                ),
                IO.Boolean.Input("downsample", optional=True, default=False, tooltip="Halve exported dimensions"),
                IO.Int.Input(
                    "target_faces",
                    optional=True,
                    default=40000,
                    min=0,
                    max=2000000,
                    tooltip="Decimate before UV unwrapping. Zero keeps the original faces.",
                ),
            ],
            outputs=[IO.Custom("HY3D_PAINT").Output(display_name="paint")],
        )

    @classmethod
    def execute(cls, views, view_resolution, texture_size, downsample=False, target_faces=40000):
        return IO.NodeOutput(
            {
                "views": views,
                "resolution": int(view_resolution),
                "texture_size": int(texture_size),
                "downsample": downsample,
                "target_faces": target_faces,
            }
        )


def _paint_pipeline(settings):
    key = ("hy3d_paint", settings["views"], settings["resolution"], settings["texture_size"])
    if key in _cache:
        return _cache[key]
    for k in [k for k in _cache if k[0] == "hy3d_paint"]:
        del _cache[k]
    paint_dir, dino_dir, esrgan = paint_models()
    from .vendor.hy3dpaint.textureGenPipeline import Hunyuan3DPaintConfig, Hunyuan3DPaintPipeline

    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor", "hy3dpaint")
    conf = Hunyuan3DPaintConfig(settings["views"], settings["resolution"])
    conf.device = str(mm.get_torch_device())
    conf.multiview_pretrained_path = paint_dir
    conf.dino_ckpt_path = dino_dir
    conf.realesrgan_ckpt_path = esrgan
    conf.multiview_cfg_path = os.path.join(here, "cfgs", "hunyuan-paint-pbr.yaml")
    conf.texture_size = settings["texture_size"]
    _cache[key] = Hunyuan3DPaintPipeline(conf)
    return _cache[key]


def _offload_painter(pipe):
    mv = pipe.models["multiview_model"]
    offload(mv.pipeline)
    if hasattr(mv, "dino_v2"):
        mv.dino_v2.to("cpu")
    pipe.models["super_model"].model.to("cpu")


def _pack_painted(items):
    if len(items) == 1:
        return Types.MESH(**items[0])
    from comfy_extras.nodes_save_3d import pack_variable_mesh_batch

    return pack_variable_mesh_batch(
        [item["vertices"][0] for item in items],
        [item["faces"][0] for item in items],
        uvs=[item["uvs"][0] for item in items],
        texture=torch.cat([item["texture"] for item in items]),
        metallic_roughness=torch.cat([item["metallic_roughness"] for item in items]),
    )


class Hunyuan3DPaint(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Hunyuan3DPaintROCm",
            display_name="Hunyuan3D-2.1 Paint (ROCm)",
            category="3d/Hunyuan3D",
            description="Paints PBR textures (base color, metallic, roughness) onto any mesh from a reference image: "
            "meshes from Hunyuan3D-2.1, TripoSG, TRELLIS.2, ... The mesh is simplified by default and "
            "UV-unwrapped.",
            inputs=[
                IO.Custom("HY3D_PAINT").Input("paint"),
                IO.Mesh.Input("mesh"),
                IO.Image.Input("image", tooltip="Reference image of the object"),
                IO.Mask.Input("mask", optional=True),
                IO.Combo.Input("attention", options=ATTENTION, default="auto", tooltip=ATTENTION_TOOLTIP),
                IO.Boolean.Input(
                    "keep_loaded",
                    default=False,
                    tooltip="Keep the painter on the GPU between runs (otherwise it waits in CPU memory)",
                ),
                IO.Int.Input("seed", optional=True, default=0, min=0, max=0xFFFFFFFF),
                IO.Boolean.Input(
                    "staged",
                    optional=True,
                    default=False,
                    tooltip="Offload DINO before diffusion and diffusion before upscaling. Overrides keep_loaded.",
                ),
                IO.Int.Input(
                    "tile_size",
                    optional=True,
                    default=0,
                    min=0,
                    max=768,
                    step=64,
                    tooltip="RealESRGAN tile width. Zero runs the whole view. Try 256 on smaller cards.",
                ),
            ],
            outputs=[IO.Mesh.Output()],
        )

    @classmethod
    def execute(
        cls, paint, mesh, image, attention="auto", keep_loaded=False, mask=None, seed=0, staged=False, tile_size=0
    ):
        import trimesh

        count = mesh.vertices.shape[0]
        if not count or not len(image) or (count > 1 and len(image) not in (1, count)):
            raise ValueError("Supply one reference image or one per mesh")
        reserve(9 if staged else 11)
        progress = ProgressBar(19 * count)  # 15 UniPC steps plus render, enhance, bake and inpaint
        pipe = None
        items = []
        success = False
        try:
            with backends(attention), torch.random.fork_rng(devices=[]):
                t0 = time.perf_counter()
                pipe = _paint_pipeline(paint)
                if staged:
                    _offload_painter(pipe)
                for index, (vertices, faces) in enumerate(mesh_items(mesh)):
                    check()
                    img, alpha = foreground(image[min(index, len(image) - 1)], batch_mask(mask, index))
                    rgba = torch.cat([img, alpha[..., None]], -1)
                    ref = Image.fromarray(rgba.mul(255).round().byte().cpu().numpy())
                    out, color, material = pipe(
                        trimesh.Trimesh(vertices, faces),
                        ref,
                        target_faces=paint.get("target_faces", 40000),
                        check=check,
                        seed=seed + index,
                        staged=staged,
                        tile_size=tile_size,
                        callback=step_callback(progress),
                        advance=lambda: progress.update(1),
                    )
                    items.append(pbr_tensors(out, color, material, paint.get("downsample", False)))
                    del out, color, material
                    progress.update(1)
                log.info("Hunyuan3D-2.1 Paint: %d mesh(es) in %.1f s", count, time.perf_counter() - t0)
                success = True
        finally:
            if pipe is not None and (staged or not keep_loaded or not success):
                _offload_painter(pipe)
                mm.soft_empty_cache()
        return IO.NodeOutput(_pack_painted(items))


class TripoSRLoader(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="TripoSRLoaderROCm",
            display_name="TripoSR Loader (ROCm)",
            category="3d/TripoSR",
            inputs=[],
            outputs=[IO.Custom("TRIPOSR_MODEL").Output(display_name="model")],
        )

    @classmethod
    def execute(cls):
        from .vendor.triposr import TripoSR

        directory = model_directory("triposr", "TripoSR")
        key = ("TripoSR", directory)
        if key not in _cache:
            _cache[key] = TripoSR.load(directory)
        return IO.NodeOutput(_cache[key])


class TripoSRImageToMesh(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="TripoSRImageToMeshROCm",
            display_name="TripoSR Image to Mesh (ROCm)",
            category="3d/TripoSR",
            inputs=[
                IO.Custom("TRIPOSR_MODEL").Input("model"),
                IO.Image.Input("image"),
                IO.Mask.Input("mask", optional=True),
                IO.Int.Input("resolution", default=192, min=64, max=384, step=32),
                IO.Float.Input("threshold", default=25.0, min=0.1, max=100.0, step=0.1),
                IO.Boolean.Input("keep_loaded", default=False),
            ],
            outputs=[IO.Mesh.Output()],
        )

    @classmethod
    def execute(cls, model, image, resolution=192, threshold=25.0, keep_loaded=False, mask=None):
        from .vendor.triposr import prepare_image

        device = reserve(4)
        progress = ProgressBar(len(image) * (16 + (resolution**3 + 65535) // 65536))

        def advance():
            check()
            progress.update(1)

        meshes = []
        success = False
        try:
            with backends("pytorch"):
                model.to(device)
                for i, item in enumerate(image):
                    data = prepare_image(*foreground(item, batch_mask(mask, i)))
                    meshes.append(model.reconstruct(data.to(device), resolution, threshold, advance))
                success = True
        finally:
            if not keep_loaded or not success:
                model.to("cpu")
                mm.soft_empty_cache()
        return IO.NodeOutput(_pack(meshes))


class Step1XLoader(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Step1XGeometryLoaderROCm",
            display_name="Step1X-3D Geometry Loader (ROCm)",
            category="3d/Step1X",
            inputs=[],
            outputs=[IO.Custom("STEP1X_GEOMETRY").Output(display_name="model")],
        )

    @classmethod
    def execute(cls):
        from .vendor.step1x import Step1X

        root = model_directory("step1x", "Step1X-3D")
        key = ("Step1X", root)
        if key not in _cache:
            with torch.random.fork_rng(devices=[]):
                _cache[key] = Step1X(root)
        return IO.NodeOutput(_cache[key])


class Step1XImageToMesh(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Step1XImageToMeshROCm",
            display_name="Step1X-3D Image to Mesh (ROCm)",
            category="3d/Step1X",
            inputs=[
                IO.Custom("STEP1X_GEOMETRY").Input("model"),
                IO.Image.Input("image"),
                IO.Mask.Input("mask", optional=True),
                IO.Int.Input("seed", default=42, min=0, max=0xFFFFFFFF, control_after_generate=True),
                IO.Int.Input("steps", default=50, min=2, max=100),
                IO.Float.Input("guidance", default=7.5, min=1.0, max=20.0, step=0.1),
                IO.Int.Input("resolution", default=128, min=64, max=384, step=32),
            ],
            outputs=[IO.Mesh.Output()],
        )

    @classmethod
    def execute(cls, model, image, seed=42, steps=50, guidance=7.5, resolution=128, mask=None):
        device = reserve(6)
        meshes = []
        progress = ProgressBar((steps + 1) * len(image))
        with backends("pytorch"):
            for index, item in enumerate(image):
                try:
                    rgb, alpha = foreground(item, batch_mask(mask, index))
                    ref = crop_on_white(rgb, alpha, padding_ratio=0.026)
                    meshes.append(
                        model.generate(
                            ref, device, seed + index, steps, guidance, resolution, lambda: progress.update(1), check
                        )
                    )
                    progress.update(1)
                finally:
                    model.cpu()
                    mm.soft_empty_cache()
        return IO.NodeOutput(_pack(meshes))


NODES = [
    Step1XLoader,
    Step1XImageToMesh,
    TripoSRLoader,
    TripoSRImageToMesh,
    TripoSGScribbleLoader,
    TripoSGScribbleToMesh,
    TripoSGLoader,
    TripoSGImageToMesh,
    Hunyuan3DPaintLoader,
    Hunyuan3DPaint,
]
