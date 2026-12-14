"""Compare GLBs in the same world coordinates, rendering four views on the CPU."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vendor.hy3dpaint.DifferentiableRenderer.rasterizer_torch import interpolate, rasterize  # noqa: E402


def stats(mesh):
    welded = mesh.copy()
    welded.merge_vertices(merge_tex=True, merge_norm=True)
    mat = getattr(mesh.visual, "material", None)
    return dict(
        vertices=len(mesh.vertices),
        welded=len(welded.vertices),
        faces=len(mesh.faces),
        euler=int(welded.euler_number),
        watertight=bool(welded.is_watertight),
        consistent=bool(welded.is_winding_consistent),
        signed_volume=float(welded.volume),
        bounds=mesh.bounds.tolist(),
        maps=[
            getattr(getattr(mat, name, None), "size", None) for name in ("baseColorTexture", "metallicRoughnessTexture")
        ],
    )


def render(mesh, center, radius, size):
    """Unlit base color + linear G/B material channels, or flat shading for bare meshes."""
    points = (mesh.vertices - center) / radius
    faces = torch.tensor(np.asarray(mesh.faces), dtype=torch.long)
    mat = getattr(mesh.visual, "material", None)
    base = getattr(mat, "baseColorTexture", None)
    mr = getattr(mat, "metallicRoughnessTexture", None)
    if base is not None:
        uv = torch.tensor(np.asarray(mesh.visual.uv), dtype=torch.float32)
        uv[:, 1] = 1 - uv[:, 1]
        maps = np.array(base.convert("RGB"))
        if mr is not None:
            maps = np.concatenate([maps, np.asarray(mr.convert("RGB"))[..., 1:]], axis=-1)
    images, masks = [], []
    for angle in np.deg2rad([0, 60, 180, 300]):
        right = np.array([np.cos(angle), 0, -np.sin(angle)])
        front = np.array([np.sin(angle), 0.24, np.cos(angle)])
        front /= np.linalg.norm(front)
        down = np.cross(right, front)
        xyz = points @ np.stack([right, down, -front], 1)
        clip = torch.tensor(np.column_stack([xyz, np.ones(len(xyz))]), dtype=torch.float32)
        ids, bary = rasterize(clip[None], faces, (size, size))
        mask = ids.numpy() > 0
        if base is None:
            light = np.clip(mesh.face_normals @ (front - down - right) / np.sqrt(3), 0, 1)
            gray = (60 + light[ids.numpy() - 1] * 190).astype(np.uint8)
            rgb = np.repeat(gray[..., None], 3, axis=-1)
        else:
            coords = interpolate(uv[None], ids, bary, faces)[0].numpy().clip(0, 1)
            x, y = np.rint(coords * (np.array(base.size) - 1)).astype(int).transpose(2, 0, 1)
            rgb = maps[y, x]
        rgb[~mask] = 235
        images.append(rgb)
        masks.append(mask)
    return np.hstack(images), np.hstack(masks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--sheet", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    rows = []
    for i, path in enumerate(args.files):
        mesh = trimesh.load(path, force="mesh", process=False)
        if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
            raise ValueError(f"Empty or non-finite mesh in {path}")
        if i == 0:
            center = mesh.bounds.mean(0)
            radius = np.linalg.norm(mesh.vertices - center, axis=1).max() * 1.08
        rgb, mask = render(mesh, center, radius, args.size)
        rows.append(rgb[..., :3])
        metrics = stats(mesh)
        points = trimesh.sample.sample_surface(mesh, 50000, seed=42)[0]
        if i == 0:
            ref, visible, reference_points = rgb, mask, points
        else:
            overlap = mask & visible
            metrics["silhouette_iou"] = float(overlap.sum() / (mask | visible).sum())
            metrics["mean_surface_sample_distance"] = float(
                np.mean(
                    [cKDTree(a).query(b)[0].mean() for a, b in [(points, reference_points), (reference_points, points)]]
                )
            )
            if overlap.any() and ref.shape == rgb.shape:
                mae = np.abs(ref[overlap].astype(float) - rgb[overlap]).mean(0)
                metrics["rgb_mae_255"] = float(mae[:3].mean())
                if len(mae) == 5:
                    metrics.update(roughness_mae_255=float(mae[3]), metallic_mae_255=float(mae[4]))
        print(json.dumps(dict(path=str(path), **metrics)))
    Image.fromarray(np.vstack(rows)).save(args.sheet)


if __name__ == "__main__":
    main()
