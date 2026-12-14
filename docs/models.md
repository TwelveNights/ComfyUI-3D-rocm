# Models, licensing and compatibility

Only the nodes you run request weights. Use the individual model cards and license files to check that your intended use and territory are covered. The extension's Apache license covers its original wrapper code. It does not relicense the networks or upstream implementations.

## Automatic downloads

Paths are relative to the ComfyUI models directory. Sizes are decimal GB, rounded, for the required files only. Open [models.json](../models.json) for the exact revisions, relative filenames and byte counts. Config files belong alongside the weights in their original subdirectories.

| Loader | Directory or file | Download | Source and terms |
| --- | --- | ---: | --- |
| TripoSG | `triposg/TripoSG` | 7.95 GB | [VAST-AI/TripoSG](https://huggingface.co/VAST-AI/TripoSG), MIT |
| TripoSG Scribble | `triposg/TripoSG-scribble` | 4.71 GB | [VAST-AI/TripoSG-scribble](https://huggingface.co/VAST-AI/TripoSG-scribble), MIT |
| TripoSR | `triposr/TripoSR` | 1.68 GB | [stabilityai/TripoSR](https://huggingface.co/stabilityai/TripoSR), MIT |
| Step1X geometry | `step1x/Step1X-3D` | 7.25 GB | [stepfun-ai/Step1X-3D](https://huggingface.co/stepfun-ai/Step1X-3D), Apache-2.0 |
| Painter | `hunyuan3d/Hunyuan3D-2.1` | 4.26 GB | [Tencent](https://huggingface.co/tencent/Hunyuan3D-2.1), Hunyuan 3D 2.1 Community |
| Painter | `hunyuan3d/dinov2-giant` | 4.55 GB | [facebook/dinov2-giant](https://huggingface.co/facebook/dinov2-giant), Apache-2.0 |
| Painter | `upscale_models/RealESRGAN_x4plus.pth` | 0.067 GB | [Real-ESRGAN release](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth), [upstream BSD-3-Clause](https://github.com/xinntao/Real-ESRGAN/blob/master/LICENSE) |

The PBR model uses learned material embeddings. The CLIP text encoder and tokenizer from an older installation can stay in place. The loader no longer needs to download them. TripoSR reads the official checkpoint using PyTorch's weights-only loader. Step1X uses the unlabelled 1300M geometry checkpoint. The loader preserves the upstream spelling of `visual_eature_extractor`.

### Existing files, offline use and recovery

The loader checks every required file in each configured category before requesting Hub metadata. A full pinned Hugging Face cache snapshot also works. Keep a model together under one root. On a retry the loader asks the Hub for missing files, uses its partial download cache, and replaces incorrectly sized files. RealESRGAN uses a temporary download and retries the whole file. File length checks detect truncation, but cannot detect corruption that leaves the size unchanged. Move a suspect file aside before retrying. Keep customized weights in a separate directory.

Add entries to ComfyUI's `extra_model_paths.yaml` using the same categories, then restart. The example below uses a Linux path. On Windows a path like `D:/AI/models` works.

```yaml
shared_3d:
  base_path: /data/ComfyUI/models
  triposg: triposg
  triposr: triposr
  step1x: step1x
  hunyuan3d: hunyuan3d
  upscale_models: upscale_models
  checkpoints: checkpoints
  diffusion_models: diffusion_models
  clip_vision: clip_vision
  vae: vae
  background_removal: background_removal
```

For an offline machine, copy the complete model directories plus any native files below. Set `HF_HUB_OFFLINE=1` before starting ComfyUI. This pack reports missing or incomplete files instead of starting downloads. ComfyUI Manager and other extensions control their own network access.

## Native workflow weights

The examples include model download metadata. When downloading manually, use the **saved filename** in the table. Select the matching file in each loader if you keep models in subfolders.

| Workflows | ComfyUI folder | Files |
| --- | --- | --- |
| Original TripoSG and Hunyuan 2.1 graphs, Pixal3D, TRELLIS.2 | `background_removal` | [birefnet.safetensors](https://huggingface.co/Comfy-Org/BiRefNet/resolve/main/background_removal/birefnet.safetensors) |
| Hunyuan 2.1 | `checkpoints` | [hunyuan_3d_v2.1.safetensors](https://huggingface.co/Comfy-Org/hunyuan3D_2.1_repackaged/resolve/main/hunyuan_3d_v2.1.safetensors) |
| Hunyuan 2mini | `checkpoints` | Save Tencent's [model.fp16.safetensors](https://huggingface.co/tencent/Hunyuan3D-2mini/resolve/main/hunyuan3d-dit-v2-mini/model.fp16.safetensors) as `hunyuan3d-dit-v2-mini_fp16.safetensors` |
| Hunyuan 2mv or Turbo | `checkpoints` | [hunyuan3d-dit-v2-mv_fp16.safetensors](https://huggingface.co/Comfy-Org/hunyuan3D_2.0_repackaged/resolve/main/split_files/hunyuan3d-dit-v2-mv_fp16.safetensors) or [hunyuan3d-dit-v2-mv-turbo_fp16.safetensors](https://huggingface.co/Comfy-Org/hunyuan3D_2.0_repackaged/resolve/main/split_files/hunyuan3d-dit-v2-mv-turbo_fp16.safetensors) |
| Pixal3D single or multiview | `diffusion_models` | [pixal3d_int8_convrot.safetensors or pixal3d_multiview_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/Pixal3D/tree/main/diffusion_models) |
| Pixal3D | `clip_vision` | [dino_v3_L_naf_fp32.safetensors](https://huggingface.co/Comfy-Org/Pixal3D/tree/main/clip_vision) |
| TRELLIS.2 | `diffusion_models` | [trellis_2_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/TRELLIS.2/tree/main/diffusion_models) |
| TRELLIS.2 | `clip_vision` | [dino_v3_vit_l.safetensors](https://huggingface.co/Comfy-Org/TRELLIS.2/tree/main/clip_vision) |
| Both Pixal3D and TRELLIS.2 | `vae` | [trellis_2_shape_vae_bf16.safetensors and trellis_2_texture_vae_bf16.safetensors](https://huggingface.co/Comfy-Org/TRELLIS.2/tree/main/vae) |

To use a BF16 diffusion checkpoint, replace the `_int8_convrot` suffix with `_bf16` in the diffusion model loader. Keep both VAEs and the corresponding vision encoder. INT8 describes the checkpoint format. Kernel selection, any dequantization and memory scheduling are handled by ComfyUI.

See the [Hunyuan3D-2mini](https://huggingface.co/tencent/Hunyuan3D-2mini) and [Hunyuan3D-2mv](https://huggingface.co/tencent/Hunyuan3D-2mv) model cards for Tencent's terms. The [Pixal3D](https://huggingface.co/Comfy-Org/Pixal3D) and [TRELLIS.2](https://huggingface.co/Comfy-Org/TRELLIS.2) repackaged repositories list MIT. Review the respective upstream licenses for their components, including [DINOv3](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) and [BiRefNet](https://github.com/ZhengPeng7/BiRefNet).

## Implementation notes and remaining ports

| Project inspected | Findings |
| --- | --- |
| [TripoSG-rocm](https://github.com/TwelveNights/TripoSG-rocm/tree/b809733d46741b1d44d8fa578f5eb916168ef19d) | Reuses the vendored decoder and PyTorch extraction path. Scribble follows the distilled pipeline with CFG 0, 16 steps and a dense depth-8 grid. The prompt and sketch control different cross-attention inputs. |
| [Hunyuan3D-2.1-rocm](https://github.com/TwelveNights/Hunyuan3D-2.1-rocm/tree/ad0d862e0e36726deba4f377f4c588a261de9707) | Reuses the PyTorch z-buffer, NumPy vertex fill and the gfx12 workaround for tall matrix products. The fixed six cameras need no coverage search. Albedo and material share projection weights, overlap rejection and vertex fill. |
| [TripoSR](https://github.com/VAST-AI-Research/TripoSR/tree/107cefdc244c39106fa830359024f6a2f1c78871) | ViT and Diffusers blocks load the released state strictly. The PyTorch triplane sampler queries up to 65,536 positions at once, followed by scikit-image marching cubes on the CPU. The reference camera maps to +Z. Use the painter for PBR materials. |
| [Step1X-3D](https://github.com/stepfun-ai/Step1X-3D/tree/cb5ac944709c6c913109070c7b90c3447f57f3d4) | Geometry runs with DINOv2 registers, Diffusers FLUX blocks, an FP16 Michelangelo decoder and CPU marching cubes. The original texture pipeline requires a compiled rasterizer, nvdiffrast, PyTorch3D and CuPy for CUDA 12. Upstream quotes 27 GB for geometry plus texture and 29 GB for the label variant. Connect the geometry output to this pack's painter to reuse its rasterizer and baker. |
| [Stable Fast 3D](https://github.com/Stability-AI/stable-fast-3d/tree/ff21fc491b4dc5314bf6734c7c0dabd86b5f5bb2) | Upstream reports about 6 GB. HIP support in the extension build still requires compiling `texture_baker` and `uv_unwrapper`. The system and mesh modules import them at load time. The pinned Transformers 4.42.3 conflicts with ComfyUI 0.48.0. Its mesh path also imports gpytoolbox and pynanoinstantmeshes. |
| [SPAR3D](https://github.com/Stability-AI/stable-point-aware-3d/tree/fdc311b16809e6a8adc2f5a3407ebb3db1a95bd1) | Upstream reports 10.5 GB or about 7 GB in low-VRAM mode. It shares the compiled UV and baking dependencies and pinned Transformers issue. It also expects CLIP, AlphaCLIP and its point-conditioning path. |

[Stable Fast 3D](https://huggingface.co/stabilityai/stable-fast-3d) and [SPAR3D](https://huggingface.co/stabilityai/stable-point-aware-3d) require acceptance of Stability AI's Community License, which includes commercial-use conditions. No license acceptance or gated downloads were performed. [The CPU feasibility tests](../tests/test_uv_backend.py) exercise xatlas seam indices, top-left sampling, zero-based triangle IDs with a negative background, and barycentric interpolation. An integration still needs model-specific tangent frames, material and normal decoding, dependency isolation and comparison with authorized reference outputs. Neither model is registered as a working node.
