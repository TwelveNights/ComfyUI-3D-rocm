"""Optional CPU integration tests. Set COMFYUI_DIR to a ComfyUI checkout."""

import io
import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
import trimesh

from mesh_io import pbr_tensors
from scripts.benchmark import load_pack
from scripts.run_workflow import to_prompt

ROOT = Path(__file__).resolve().parents[1]


class WorkflowTests(unittest.TestCase):
    def test_links(self):
        for path in sorted((ROOT / "example_workflows").glob("*.json")):
            with self.subTest(graph=path.name):
                graph = json.loads(path.read_text(encoding="utf8"))
                nodes = {n["id"]: n for n in graph["nodes"]}
                self.assertEqual(len(nodes), len(graph["nodes"]))
                self.assertIn("SaveGLB", {n["type"] for n in nodes.values()})
                ids = set()
                for lid, src, slot, dst, port, kind in graph["links"]:
                    self.assertNotIn(lid, ids)
                    ids.add(lid)
                    output = nodes[src]["outputs"][slot]
                    self.assertIn(lid, output["links"])
                    self.assertEqual(nodes[dst]["inputs"][port]["link"], lid)
                    self.assertEqual(output["type"], kind)
                if os.getenv("COMFYUI_SCHEMA"):
                    schema = json.loads(Path(os.environ["COMFYUI_SCHEMA"]).read_text(encoding="utf8"))
                    prompt = to_prompt(graph, schema)
                    for node in prompt.values():
                        for value in node["inputs"].values():
                            if isinstance(value, list):
                                self.assertIn(value[0], prompt)


@unittest.skipUnless(os.getenv("COMFYUI_DIR"), "Set COMFYUI_DIR to run ComfyUI integration tests")
class ComfyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nodes = load_pack(ROOT, Path(os.environ["COMFYUI_DIR"]), True)

    def test_ids(self):
        ids = {node.define_schema().node_id for node in self.nodes.NODES}
        self.assertEqual(len(ids), len(self.nodes.NODES))
        self.assertTrue(
            {"TripoSGLoaderROCm", "TripoSGImageToMeshROCm", "Hunyuan3DPaintLoaderROCm", "Hunyuan3DPaintROCm"} <= ids
        )

    def test_export_uv_and_material_batch(self):
        from comfy_extras.nodes_save_3d import mesh_item_to_glb_bytes

        color = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
        material = color[::-1].copy()
        items = []
        for n in (3, 4):
            vertices = np.array([[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])[:n]
            uv = vertices[:, :2].astype(np.float32)
            mesh = SimpleNamespace(
                vertices=vertices, faces=[[0, 1, 2], [2, 3, 0]][: n - 2], visual=SimpleNamespace(uv=uv)
            )
            items.append(pbr_tensors(mesh, color, material))
        packed = self.nodes._pack_painted(items)
        self.assertIsInstance(packed, self.nodes.Types.MESH)
        for i, (v, f) in enumerate(self.nodes.mesh_items(packed)):
            self.assertEqual(len(v), i + 3)
            self.assertEqual(len(f), i + 1)
            glb = mesh_item_to_glb_bytes(packed, i)
            loaded = trimesh.load(io.BytesIO(glb), file_type="glb", force="mesh", process=False)
            np.testing.assert_array_equal(loaded.vertices, v)
            np.testing.assert_array_equal(loaded.faces, f)
            np.testing.assert_array_equal(loaded.visual.uv, v[:, :2])
            maps = loaded.visual.material
            np.testing.assert_array_equal(np.asarray(maps.baseColorTexture)[..., :3], color)
            np.testing.assert_array_equal(np.asarray(maps.metallicRoughnessTexture)[..., 1:3], material[..., 1::-1])

    def test_cancel_cleanup_and_state(self):
        n = self.nodes
        mesh = n._pack([(torch.eye(3), torch.tensor([[0, 1, 2]]))])
        mv = SimpleNamespace(pipeline=Mock(scheduler=None), dino_v2=Mock())
        up = Mock()

        def fail(*args, **kwargs):
            torch.rand(2)
            kwargs["callback"](None, 0, None, {})
            raise InterruptedError

        pipe = Mock(models={"multiview_model": mv, "super_model": up}, side_effect=fail)
        before = torch.random.get_rng_state()
        sdpa, cudnn = torch.nn.functional.scaled_dot_product_attention, torch.backends.cudnn.enabled
        with (
            patch.object(n, "_paint_pipeline", return_value=pipe),
            patch.object(n, "ProgressBar") as bar,
            patch.object(
                n,
                "use_sage_attention",
                side_effect=lambda: setattr(torch.nn.functional, "scaled_dot_product_attention", Mock()),
            ),
        ):
            with self.assertRaises(InterruptedError):
                n.Hunyuan3DPaint.execute(
                    {}, mesh, torch.rand(1, 4, 4, 3, generator=torch.Generator()), keep_loaded=True
                )
            bar.return_value.update.assert_called_once_with(1)
        for obj in (mv.pipeline, mv.dino_v2, up.model):
            obj.to.assert_called_once_with("cpu")
        torch.testing.assert_close(before, torch.random.get_rng_state())
        self.assertIs(sdpa, torch.nn.functional.scaled_dot_product_attention)
        self.assertEqual(cudnn, torch.backends.cudnn.enabled)
