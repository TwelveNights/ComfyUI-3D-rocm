# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
# except for the third-party components listed below.
# Hunyuan 3D does not impose any additional limitations beyond what is outlined
# in the repsective licenses of these third-party components.
# Users must comply with all terms and conditions of original licenses of these third-party
# components and must ensure that the usage of the third party components adheres to
# all relevant laws and regulations.

# For avoidance of doubts, Hunyuan 3D means the large language models and
# their software and algorithms, including trained model weights, parameters (including
# optimizer states), machine-learning model code, inference-enabling code, training-enabling code,
# fine-tuning enabling code and other elements of the foregoing made publicly available
# by Tencent in accordance with TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT.

import torch
from PIL import Image
from .DifferentiableRenderer.MeshRender import MeshRender
from .utils.pipeline_utils import ViewProcessor
from .utils.image_super_utils import imageSuperNet
from .utils.uvwrap_utils import mesh_uv_wrap


class Hunyuan3DPaintConfig:
    def __init__(self, max_num_view, resolution):
        self.device = "cuda"

        self.multiview_cfg_path = "hy3dpaint/cfgs/hunyuan-paint-pbr.yaml"
        self.custom_pipeline = "hunyuanpaintpbr"
        self.multiview_pretrained_path = "tencent/Hunyuan3D-2.1"
        self.dino_ckpt_path = "facebook/dinov2-giant"
        self.realesrgan_ckpt_path = "ckpt/RealESRGAN_x4plus.pth"

        self.raster_mode = "cr"
        self.bake_mode = "back_sample"
        self.render_size = 1024 * 2
        self.texture_size = 1024 * 4
        self.max_selected_view_num = max_num_view
        self.resolution = resolution
        self.bake_exp = 4
        self.merge_method = "fast"

        # view selection
        self.candidate_camera_azims = [0, 90, 180, 270, 0, 180]
        self.candidate_camera_elevs = [0, 0, 0, 0, 90, -90]
        self.candidate_view_weights = [1, 0.1, 0.5, 0.1, 0.05, 0.05]

        for azim in range(0, 360, 30):
            self.candidate_camera_azims.append(azim)
            self.candidate_camera_elevs.append(20)
            self.candidate_view_weights.append(0.01)

            self.candidate_camera_azims.append(azim)
            self.candidate_camera_elevs.append(-20)
            self.candidate_view_weights.append(0.01)


class Hunyuan3DPaintPipeline:

    def __init__(self, config):
        from .utils.multiview_utils import multiviewDiffusionNet

        self.config = config
        self.models = {
            "super_model": imageSuperNet(config),
            "multiview_model": multiviewDiffusionNet(config),
        }

    @torch.no_grad()
    def __call__(self, mesh, reference, target_faces=40000, check=lambda: None, seed=0,
                 staged=False, tile_size=0, callback=None, advance=lambda: None):
        # The cache owns only model weights. Renderer buffers live for one mesh.
        config = self.config
        render = MeshRender(default_resolution=config.render_size, texture_size=config.texture_size,
                            bake_mode=config.bake_mode, raster_mode=config.raster_mode, device=config.device)
        processor = ViewProcessor(config, render, check)
        check()
        if target_faces and len(mesh.faces) > target_faces:
            mesh = mesh.simplify_quadric_decimation(face_count=target_faces)
        mesh = mesh_uv_wrap(mesh)
        render.load_mesh(mesh)
        elevs, azims, weights = processor.bake_view_selection(
            config.candidate_camera_elevs, config.candidate_camera_azims,
            config.candidate_view_weights, config.max_selected_view_num,
        )
        normals = processor.render_normal_multiview(elevs, azims, use_abs_coor=True)
        positions = processor.render_position_multiview(elevs, azims)

        advance()
        image = reference.resize((512, 512))
        style = Image.new("RGB", image.size, "white")
        style.paste(image, mask=image.getchannel("A"))
        views = self.models["multiview_model"](
            [style], normals + positions, prompt="high quality", custom_view_size=config.resolution, resize_input=True,
            seed=seed, staged=staged, callback=callback,
        )
        del normals, positions
        upscaler = self.models["super_model"]
        upscaler.model.to(config.device)
        enhance_views(views, lambda view: upscaler(view, tile_size, check), config.render_size, check)
        if staged:
            upscaler.model.to("cpu")
        advance()
        texture, mask = processor.bake_pbr(views["albedo"], views["mr"], elevs, azims, weights)
        del views
        advance()
        mask = mask.squeeze(-1).byte().mul_(255).cpu().numpy()
        texture = texture.cpu().numpy()
        color = render.uv_inpaint(texture[..., :3], mask)
        check()
        material = render.uv_inpaint(texture[..., 3:], mask)
        return mesh, color, material


def enhance_views(views, upscale, size, check):
    for maps in (views["albedo"], views["mr"]):
        for i, view in enumerate(maps):
            check()
            enhanced = upscale(view)
            if isinstance(enhanced, torch.Tensor):
                if enhanced.shape[:2] != (size, size):
                    # Match PIL bicubic downsampling for 768px inputs.
                    enhanced = Image.fromarray(enhanced.cpu().numpy()).resize((size, size))
            elif enhanced.size != (size, size):
                enhanced = enhanced.resize((size, size))
            maps[i] = enhanced
