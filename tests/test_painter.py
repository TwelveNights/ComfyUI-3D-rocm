import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch
from PIL import Image

from mesh_io import crop_on_white, foreground, pbr_tensors
from vendor.hy3dpaint.DifferentiableRenderer.MeshRender import MeshRender
from vendor.hy3dpaint.DifferentiableRenderer.camera_utils import matmul_rows
from vendor.hy3dpaint.textureGenPipeline import enhance_views
from vendor.hy3dpaint.utils.pipeline_utils import ViewProcessor


class ForegroundTests(unittest.TestCase):
    def test_large_object_and_inverse_soft_alpha(self):
        img = torch.zeros(11, 12, 3)
        mask = torch.zeros(11, 12)
        mask[1:-1, 1:-1] = 0.3
        mask[0, 0] = 0.3
        for source in [mask, 1 - mask]:
            rgb, alpha = foreground(img, source)
            torch.testing.assert_close(alpha, mask)
            self.assertEqual(crop_on_white(rgb, alpha, 0).size, (11, 11))

    def test_triposg_symmetric_odd_crop(self):
        img = torch.rand(12, 15, 3)
        mask = torch.ones(12, 15)
        self.assertEqual(crop_on_white(img, mask, symmetric=True).size, (17, 16))
        self.assertEqual(crop_on_white(img, mask).size, (17, 17))

    def test_placeholder_and_empty(self):
        img = torch.ones(8, 8, 3)
        with self.assertRaisesRegex(ValueError, "foreground"):
            foreground(img, torch.zeros(64, 64))
        with self.assertRaises(ValueError):
            crop_on_white(img, torch.zeros(8, 8))
        img[1:-1, 2:-2] = 0
        rgb, alpha = foreground(img, torch.zeros(64, 64))
        self.assertEqual(alpha.sum(), 24)
        self.assertEqual(crop_on_white(rgb, alpha, 0).size, (6, 6))


class PaintingTests(unittest.TestCase):
    def test_fixed_six_and_greedy(self):
        r = MeshRender(device="cpu", default_resolution=2048)
        p = ViewProcessor(None, r)
        r.get_face_areas = Mock(return_value=np.array([0, 6, 1, 2]))
        r.render_alpha = Mock(side_effect=[np.array([i]) for i in [1] * 6 + [2, 3]])
        args = (list(range(8)), [0] * 8, [1] * 8)
        self.assertEqual(p.bake_view_selection(*args, 6)[0], list(range(6)))
        r.render_alpha.assert_not_called()
        r.get_face_areas.assert_not_called()
        self.assertEqual(r.bake_unreliable_kernel_size, 4)
        self.assertEqual(p.bake_view_selection(*args, 7)[0], list(range(6)) + [7])
        self.assertEqual(tuple(r.default_resolution), (2048, 2048))
        r.render_alpha.side_effect = InterruptedError
        with self.assertRaises(InterruptedError):
            p.bake_view_selection(*args, 8)
        self.assertEqual(tuple(r.default_resolution), (2048, 2048))

    def test_shared_stream_matches_release_including_skip(self):
        r = MeshRender(device="cpu", texture_size=10)
        p = ViewProcessor(SimpleNamespace(bake_exp=4), r)
        rgb = [torch.full((10, 10, 3), i / 5) for i in range(4)]
        mr = [1 - t for t in rgb]
        maps = [torch.full((10, 10, 1), i) for i in [0.0, 0.5, 0.7, 1.0]]
        maps[1][0] = 0
        weights = [0.0, 0.4, 1.0, 0.6]
        expected = [r.fast_bake_texture(values, [c**4 * w for c, w in zip(maps, weights)]) for values in [rgb, mr]]
        r.back_project = Mock(side_effect=lambda x, i, a, **kw: (x, maps[i], None))
        actual, mask = p.bake_pbr(rgb, mr, range(4), range(4), weights)
        self.assertEqual(r.back_project.call_count, 4)
        torch.testing.assert_close(actual, torch.cat([v[0] for v in expected], -1))
        torch.testing.assert_close(mask, expected[0][1])

    def test_shared_vertex_inpaint(self):
        r = MeshRender(device="cpu", texture_size=12)
        f = np.array([[0, 1, 2], [0, 2, 3]])
        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
        r.get_mesh = Mock(return_value=(np.column_stack([uv, np.ones(4)]), f, uv, f))
        mask = np.zeros((12, 12), np.uint8)
        mask[:8, :8] = 255
        x = np.random.default_rng(42).random((12, 12, 6), dtype=np.float32)
        expected = [r.uv_inpaint(a, mask) for a in np.split(x, 2, axis=-1)]
        r.get_mesh.reset_mock()
        actual = r.uv_inpaint(x, mask)
        r.get_mesh.assert_called_once()
        np.testing.assert_array_equal(expected, actual)

    def test_resize_all_materials(self):
        for count in (6, 9):
            views = {name: [Image.new("RGB", (12, 12))] * count for name in ("albedo", "mr")}
            enhance_views(views, lambda x: x, 8, lambda: None)
            self.assertTrue(all(img.size == (8, 8) for maps in views.values() for img in maps))

    def test_gfx12_block_product(self):
        a = torch.arange(4 * (2**19 + 1), dtype=torch.float32).view(-1, 4)
        self.assertTrue(torch.equal(matmul_rows(a, torch.eye(4)), a))

    def test_pbr_layout(self):
        uv = np.array([[0.25, 0.8], [0.1, 0.2], [1, 0]], np.float32)
        mesh = SimpleNamespace(vertices=np.eye(3), faces=[[2, 0, 1]], visual=SimpleNamespace(uv=uv))
        for size in (1024, 2048, 4096):
            pixels = np.full((size, size, 3), [23, 77, 99], dtype=np.uint8)
            for down in (True, False):
                out = pbr_tensors(mesh, pixels, pixels, down)
                dim = size // (2 if down else 1)
                self.assertEqual(out["texture"].shape, (1, dim, dim, 3))
                self.assertEqual(out["metallic_roughness"].shape, (1, dim, dim, 3))
                torch.testing.assert_close(out["metallic_roughness"][0, 0, 0] * 255, torch.tensor([0.0, 77.0, 23.0]))
                torch.testing.assert_close(out["uvs"][0, 0], torch.tensor([0.25, 0.2]))
                np.testing.assert_array_equal(out["faces"][0], mesh.faces)
                np.testing.assert_array_equal(out["vertices"][0], mesh.vertices)
                del out


class TileTests(unittest.TestCase):
    def test_halo_and_edge_tiles(self):
        from vendor.hy3dpaint.utils.image_super_utils import upscale_tiles
        from torch.nn import functional as F

        def model(data):
            return F.interpolate(F.avg_pool2d(data, 3, 1, 1), scale_factor=4, mode="nearest")

        x = torch.linspace(0, 1, 21 * 19 * 3).reshape(1, 3, 21, 19)
        check = Mock()
        torch.testing.assert_close(upscale_tiles(model, x, 8, check, pad=1), model(x))
        self.assertEqual(check.call_count, 9)
        check.side_effect = InterruptedError
        with self.assertRaises(InterruptedError):
            upscale_tiles(model, x, 8, check)


class TripoSRTests(unittest.TestCase):
    def test_xyz_surface_outward_and_empty(self):
        import trimesh
        from vendor.triposr import surface

        grid = np.indices((32,) * 3)
        field = 1 - np.linalg.norm(grid - np.array([12, 17, 22])[:, None, None, None], axis=0) / 8
        v, f = surface(field, 0.25)
        mesh = trimesh.Trimesh(v, f)
        self.assertTrue(mesh.is_watertight)
        self.assertGreater(mesh.volume, 0)
        np.testing.assert_allclose(mesh.center_mass, (np.array([3, 13, -7]) / 31) * 0.87, atol=1e-5)
        with self.assertRaises(ValueError):
            surface(field, 5)


class GuidanceTests(unittest.TestCase):
    def test_equal_guidance_and_reference_rescaling(self):
        from vendor.hy3dpaint.utils.guidance import branch_count, guide, view_scales

        pred = torch.randn(24, 4, 5, 5)
        uncond, ref, full = pred.chunk(3)
        scale = view_scales(pred, [0, 45, 90, 360], 2, 3)
        torch.testing.assert_close(scale.flatten(), torch.tensor([3.0, 4.5, 6.0, 3.0] * 2))
        expected = uncond + scale * (ref - uncond) + scale * (full - ref)
        self.assertEqual(branch_count(0), 2)
        torch.testing.assert_close(guide(torch.cat([uncond, full]), scale, 0, None), expected)
        self.assertEqual(branch_count(0.2), 3)
        rescale = Mock(return_value=42)
        self.assertEqual(guide(pred, scale, 0.2, rescale), 42)
        torch.testing.assert_close(rescale.call_args.args[0], expected)
        torch.testing.assert_close(rescale.call_args.args[1], ref)
        self.assertEqual(rescale.call_args.kwargs["guidance_rescale"], 0.2)


class AttentionTests(unittest.TestCase):
    def test_bounded_math_attention(self):
        from unittest.mock import patch
        from vendor.hy3dpaint.utils import attention_utils as a

        q = torch.randn(2, 2, 9, 4)
        k = torch.randn(2, 2, 7, 4)
        v = torch.randn(2, 2, 7, 8)
        with patch.object(a, "_MAX_SCORES", 60):
            for mask in (None, torch.randn(1, 1, 1, 7), torch.rand(9, 7) > 0.4):
                expected = torch.nn.functional.scaled_dot_product_attention(q, k, v, mask, scale=0.33)
                torch.testing.assert_close(a.split_value_sdpa(q, k, v, mask, scale=0.33), expected)
            expected = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
            torch.testing.assert_close(a.split_value_sdpa(q, k, v, is_causal=True), expected)
