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
import numpy as np


class ViewProcessor:
    def __init__(self, config, render, check=lambda: None):
        self.check = check
        self.config = config
        self.render = render

    def render_normal_multiview(self, camera_elevs, camera_azims, use_abs_coor=True):
        normal_maps = []
        for elev, azim in zip(camera_elevs, camera_azims):
            self.check()
            normal_map = self.render.render_normal(elev, azim, use_abs_coor=use_abs_coor, return_type="pl")
            normal_maps.append(normal_map)

        return normal_maps

    def render_position_multiview(self, camera_elevs, camera_azims):
        position_maps = []
        for elev, azim in zip(camera_elevs, camera_azims):
            self.check()
            position_map = self.render.render_position(elev, azim, return_type="pl")
            position_maps.append(position_map)

        return position_maps

    def bake_view_selection(
        self, candidate_camera_elevs, candidate_camera_azims, candidate_view_weights, max_selected_view_num
    ):

        original_resolution = self.render.default_resolution
        self.render.set_default_render_resolution(1024)
        try:
            # Scale is relative to the selection resolution. Keep this even on the fast path.
            self.render.set_boundary_unreliable_scale(2)
            cameras = (candidate_camera_elevs, candidate_camera_azims, candidate_view_weights)
            if max_selected_view_num == 6:
                return tuple(values[:6] for values in cameras)

            areas = self.render.get_face_areas(from_one_index=True)
            ratios = areas / areas.sum()
            visible = []
            for elev, azim in zip(*cameras[:2]):
                self.check()
                ids = self.render.render_alpha(elev, azim, return_type="np")
                visible.append(set(np.unique(ids)))
            selected = list(range(6))
            covered = set.union(*visible[:6])
            for _ in range(max_selected_view_num - 6):
                best, gain = None, 0.01
                for i in range(6, len(visible)):
                    extra = ratios[list(visible[i] - covered)].sum()
                    if extra > gain:
                        best, gain = i, extra
                if best is None:
                    break
                selected.append(best)
                covered.update(visible[best])
            return tuple([values[i] for i in selected] for values in cameras)
        finally:
            self.render.set_default_render_resolution(original_resolution)

    def bake_pbr(self, albedo, mr, camera_elevs, camera_azims, view_weights):
        """Visibility, bilinear coordinates and weights are identical for both RGB maps."""
        def paired():
            for color, material in zip(albedo, mr, strict=True):
                if isinstance(color, torch.Tensor):
                    pixels = torch.cat((color, material), dim=-1)
                    yield pixels.float().div_(255) if pixels.dtype == torch.uint8 else pixels
                else:
                    pixels = np.concatenate((np.asarray(color), np.asarray(material)), axis=-1)
                    yield torch.from_numpy(pixels).to(self.render.device, torch.float32).div_(255)

        return self.bake_from_multiview(paired(), camera_elevs, camera_azims, view_weights)

    def bake_from_multiview(self, views, camera_elevs, camera_azims, view_weights):
        total = trust = None
        for view, elev, azim, weight in zip(views, camera_elevs, camera_azims, view_weights, strict=True):
            self.check()
            texture, cosine, _ = self.render.back_project(view, elev, azim, return_boundary=False)
            weights = cosine.pow_(self.config.bake_exp).mul_(weight)
            if total is None:
                total = torch.zeros_like(texture)
                trust = torch.zeros_like(weights)
            else:
                # Same >99% overlap rejection as fast_bake_texture, without a GPU scalar read.
                visible = weights > 0
                overlap = (visible & (trust > 0)).sum() / visible.sum().clamp_min(1)
                weights.mul_(overlap <= 0.99)
                del visible
            total.add_(texture.mul_(weights))
            trust.add_(weights)
            del texture, weights, cosine, view
        if total is None:
            raise ValueError("At least one view is required")
        mask = trust > 1e-8
        return total.div_(trust.clamp_min_(1e-8)), mask
