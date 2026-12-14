"""Pinned model files. Complete local directories never require Hub metadata requests."""

import json
import os
from pathlib import Path

import torch

MODELS = json.loads(Path(__file__).with_name("models.json").read_text(encoding="utf8"))
REALESRGAN = "RealESRGAN_x4plus.pth"
REALESRGAN_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/" + REALESRGAN


def roots(category):
    import folder_paths

    default = os.path.join(folder_paths.models_dir, category)
    folder_paths.add_model_folder_path(category, default)
    return [Path(p) for p in folder_paths.get_folder_paths(category)]


def _matches(path, size):
    return path.is_file() and path.stat().st_size == size


def _offline():
    return any(
        os.getenv(key, "").lower() in {"1", "yes", "true", "on"} for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    )


def model_directory(category, name):
    spec = MODELS[name]
    # Prefer complete copies, then resume in the most complete directory.
    candidates = [p / name for p in roots(category)]

    def missing(root):
        return [file for file, size in spec["files"].items() if not _matches(root / file, size)]

    path = min(candidates, key=lambda p: len(missing(p)))
    needed = missing(path)
    if not needed:
        return str(path)
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    # A complete standard Hub cache is also usable without making a new copy.
    first = next(iter(spec["files"]))
    cached = try_to_load_from_cache(spec["repo"], first, revision=spec["revision"])
    if isinstance(cached, str):
        snapshot = Path(cached).parents[len(Path(first).parts) - 1]
        if not missing(snapshot):
            return str(snapshot)
    if _offline():
        raise FileNotFoundError(f"Offline. Missing or incomplete files under {path}: {', '.join(needed)}")
    for file in needed:
        dest = path / file
        hf_hub_download(
            repo_id=spec["repo"],
            revision=spec["revision"],
            filename=file,
            local_dir=str(path),
            force_download=dest.exists(),
        )
        if not _matches(dest, spec["files"][file]):
            raise OSError(f"Incomplete download: {dest}. Retry to resume.")
    return str(path)


def paint_models():
    paint = model_directory("hunyuan3d", "Hunyuan3D-2.1")
    dino = model_directory("hunyuan3d", "dinov2-giant")
    paths = [p / REALESRGAN for p in roots("upscale_models")]
    for path in paths:
        if _matches(path, 67040989):
            return paint, dino, str(path)
    path = paths[0]
    if _offline():
        raise FileNotFoundError(f"Offline. Missing or incomplete upscaler: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.hub.download_url_to_file(REALESRGAN_URL, str(path))
    if not _matches(path, 67040989):
        raise OSError(f"Incomplete download: {path}. Retry to resume.")
    return paint, dino, str(path)
