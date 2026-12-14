"""Operator feasibility check for the Stability UV unwrapper and texture baker APIs.

This fixture exercises the proposed replacements without importing upstream
extensions or loading gated models. It does not validate material inference.
"""

import unittest

import numpy as np
import torch
import trimesh
import xatlas

from vendor.hy3dpaint.DifferentiableRenderer.rasterizer_torch import interpolate, rasterize


def rasterize_uv(uv, indices, size):
    # The target API samples (col / size, 1 - row / size) rather than endpoints.
    xy = torch.stack([uv[:, 0], 1 - uv[:, 1]], -1) * (2 * size / (size - 1)) - 1
    pos = torch.cat([xy, torch.zeros_like(xy[:, :1]), torch.ones_like(xy[:, :1])], -1)
    ids, bary = rasterize(pos[None], indices, (size, size))
    return torch.cat([bary, (ids - 1).float()[..., None]], -1)


def sample(attr, rast, indices):
    return interpolate(attr[None], rast[..., 3].int() + 1, rast[..., :3], indices)[0]


class BakerContractTests(unittest.TestCase):
    def test_triangle_convention(self):
        uv = torch.tensor([[0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
        indices = torch.tensor([[0, 1, 2]])
        rast = rasterize_uv(uv, indices, 16)
        torch.testing.assert_close(rast[4, 2], torch.tensor([0.625, 0.125, 0.25, 0.0]))
        torch.testing.assert_close(rast[-1, -1], torch.tensor([0.0, 0.0, 0.0, -1.0]))
        torch.testing.assert_close(sample(uv, rast, indices)[4, 2], torch.tensor([0.125, 0.75]))

    def test_seams_and_attributes(self):
        mesh = trimesh.creation.box()
        mapping, indices, uv = xatlas.parametrize(mesh.vertices, mesh.faces)
        # The consumer expects the original sequence of triangle corners.
        np.testing.assert_array_equal(mapping[indices], mesh.faces)
        indices = torch.from_numpy(indices.astype(np.int64))
        rast = rasterize_uv(torch.from_numpy(uv), indices, 128)
        mask = rast[..., 3] >= 0
        self.assertGreater(mask.sum(), 0)
        positions = torch.tensor(mesh.vertices[mapping], dtype=torch.float32)
        surface = sample(positions, rast, indices)
        torch.testing.assert_close(surface[mask].abs().amax(-1), torch.full_like(surface[mask][:, 0], 0.5))
        self.assertFalse(surface[~mask].any())
