# ComfyUI-3D-rocm

Generate a mesh from an image, a sketch and prompt, or multiple camera views on AMD Radeon and Instinct GPUs. Paint a ComfyUI `MESH` with base color, metallic and roughness, then use **Save 3D Model** to write a GLB. The pack works with ComfyUI's ROCm PyTorch on Windows and Linux. It requires no CUDA-only package, local extension build or Blender installation.

![A robot image and two painted meshes from TripoSG and Hunyuan3D](assets/robot.jpg)

[Example workflows](example_workflows) · [Model files and licenses](docs/models.md) · [Benchmarks and test commands](docs/validation.md) · [Changelog](CHANGELOG.md)

Warm TripoSG painting took **25.1–26.4 seconds on the W7900** and **47.5 seconds on the RX 7800 XT** in the matched examples. That reduced painting time by 25–32% versus 1.0.5 while exporting 2048 maps. See the [test conditions and comparison renders](docs/validation.md) before extrapolating to other inputs.

## Install

Start with a working AMD build of ComfyUI. Use [Windows portable for AMD](https://github.com/Comfy-Org/ComfyUI/releases) or [ROCm PyTorch for Linux](https://pytorch.org/get-started/locally/). This pack retains the existing ComfyUI 0.34 minimum for the original nodes. **Use ComfyUI 0.48.0 for the complete example set.** Older installations can lack the native Pixal3D, TRELLIS.2 or mesh processing nodes.

**ComfyUI Manager** — Open Custom Nodes Manager, search for `comfyui-3d-rocm` or **3D generation (ROCm)**, install and restart. Manager uses [requirements.txt](requirements.txt). A local checkout can contain changes newer than the Manager release. Keep only one copy of this pack under `custom_nodes`.

**Windows portable** — From the directory containing `python_embeded` and `ComfyUI`, use Command Prompt with Git installed.

```bat
git clone https://github.com/TwelveNights/ComfyUI-3D-rocm.git ComfyUI\custom_nodes\ComfyUI-3D-rocm
python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\ComfyUI-3D-rocm\requirements.txt
python_embeded\python.exe -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.get_device_name())"
```

**Linux** — From the ComfyUI directory with its Python environment active, run the following commands.

```sh
git clone https://github.com/TwelveNights/ComfyUI-3D-rocm.git custom_nodes/ComfyUI-3D-rocm
python -m pip install -r custom_nodes/ComfyUI-3D-rocm/requirements.txt
python -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.get_device_name())"
```

For a local or downloaded copy, put the folder containing `__init__.py` directly in `custom_nodes` and skip cloning. A successful device check prints a HIP version and your GPU name. The `torch.cuda` API is also used on ROCm. The requirements do not pin or request another torch build. Restart ComfyUI with its usual launcher.

## First result

1. Open **Templates → Extensions → comfyui-3d-rocm** or drag a JSON file from [example_workflows](example_workflows) onto the canvas.
2. For a quick check, choose **triposr-light**. Replace the placeholder with a photo of one object, preferably a transparent PNG. Queue the workflow. The first run downloads about 1.68 GB. Find the GLB in `output/3d`.
3. For PBR, try **triposg-paint**. Download the native BiRefNet file offered by the workflow. TripoSG and the painter automatically fetch about 16.8 GB together. For any other mesh, connect it to **Hunyuan3D-2.1 Paint (ROCm)**, supply the loader settings, a matching front image and optional mask, then connect the output to **Save 3D Model**.
4. Keep the console open for download progress. ComfyUI shows inference progress and supports interruption between steps, tiles, views and meshes. An active native call such as xatlas may have to finish before cancellation takes effect.

The JSONs reference example filenames. Choose your own images in **Load Image**. The [model guide](docs/models.md) lists folders for native downloads, extra model paths, offline installation and recovery after an interrupted transfer.

## Choose a workflow

| Template | Input | Output and settings |
| --- | --- | --- |
| [triposg-paint](example_workflows/triposg-paint.json) | One image | Original TripoSG shape and PBR graph. FP16, 25 sampling steps and depth 8 are the node defaults. |
| [triposg-scribble](example_workflows/triposg-scribble.json) | Sketch and text | Untextured mesh. Start with a dark sketch on white, 16 steps, CFG 0, prompt confidence 1 and scribble confidence 0.4. Adjust the confidences independently. |
| [triposr-light](example_workflows/triposr-light.json) | One image | Lightweight shape for 8 GB targets. Defaults to a 192³ field and threshold 25. Try 128 for faster extraction. |
| [step1x-geometry](example_workflows/step1x-geometry.json) | One image | Step1X-3D-Geometry-1300m mesh. The example uses 30 steps and resolution 128. Increase resolution for detail at higher decode cost. |
| [hunyuan3d-2.1-paint](example_workflows/hunyuan3d-2.1-paint.json) | One image | Original native shape subgraph and PBR painter. |
| [hunyuan3d-2mini-paint](example_workflows/hunyuan3d-2mini-paint.json) | One image | Native 0.6B shape model plus staged painting. |
| [hunyuan3d-2mv-paint](example_workflows/hunyuan3d-2mv-paint.json) and [Turbo](example_workflows/hunyuan3d-2mv-turbo-paint.json) | Front, left, back, right | Native multiview conditioning, with the front image as the PBR reference. |
| [pixal3d-int8](example_workflows/pixal3d-int8.json) and [multiview](example_workflows/pixal3d-multiview-int8.json) | One image or four views | Native Pixal3D shape, material generation and GLB export. |
| [trellis2-int8](example_workflows/trellis2-int8.json) | One image | Native TRELLIS.2 geometry, voxel materials and GLB export. |

For multiple views, keep the subject, scale, background and elevation consistent. Pixal3D and TRELLIS.2 use a 1024 cascade, solid remeshing at 384, simplification toward 100,000 faces, PEC UVs and 2048 maps. Remeshing closes gaps and can remove very thin details. To repaint these meshes, connect the mesh after simplification to the Hunyuan painter. The original native material path can be omitted in that case.

## Painter settings

| Control | Behavior |
| --- | --- |
| `views` | Six fixed cameras skip the candidate search. Seven through nine permit additional coverage where useful. |
| `view_resolution` | 512 or 768 per generated view. The larger option increases diffusion and upscaling memory. |
| `texture_size` and `downsample` | Both exported maps are 1024, 2048 or 4096 pixels square. Enable downsampling to halve the exported dimensions. Baking still uses the selected size. |
| `target_faces` | Defaults to 40,000. A larger mesh is simplified before UV unwrapping. Zero disables simplification. UV seams can duplicate vertices. |
| `seed` | Painter seed defaults to 0 and is independent of the shape seed. The seed increments for each batch item. |
| `keep_loaded` | Off by default. Weights return to system RAM between calls. Enable only when the GPU can hold resident models and working buffers together. |
| `staged` and `tile_size` | Staging moves DINO, diffusion and the upscaler off the GPU in turn and overrides `keep_loaded`. Tile size 0 processes a whole view. Try 256 for lower memory. |

Use one reference image for the entire mesh batch or one per mesh. Painting runs sequentially and packs the results with their individual vertex and face counts. Large texture batches need substantial system RAM. A foreground mask may be white on black or inverted. The border determines polarity, so leave some clear background around the object. A constant placeholder mask falls back to corner-color segmentation. For a busy background use **Remove Background**. A sketch guides shape only. Use a separate color reference when painting it.

### Memory and AMD compatibility

- **8 GB target** — Start with TripoSR shape only. The W7900 measured 1.92 GiB of peak PyTorch allocations at 192³. A full painter run on a physical 8 GB card remains unverified.
- **12 GB target** — Use FP16 TripoSG, depth 8, six views at 512, 1024 or 2048 textures, `staged=true`, `tile_size=256` and `keep_loaded=false` on both nodes. This is a test configuration for 12 GB. Smaller cards can have different workspaces and driver overhead.
- **16 GB and above** — Start with the defaults. Close other GPU-heavy apps if Windows spills into shared memory. The native Pixal3D and TRELLIS.2 graphs were exercised on an Instinct with much more memory.

| Tested configuration | Coverage |
| --- | --- |
| RX 7800 XT, gfx1101, 16 GB, Windows AMD portable 0.48.0, torch 2.9.1+rocm7.2.1 | Clean portable install, TripoSG and PBR via PyTorch SDPA, staged and default modes |
| Radeon PRO W7900 Dual Slot, gfx1100, 48 GB, Linux, torch 2.10.0+rocm7.0 | Direct benchmarks with ComfyUI 0.45.0, workflow execution on 0.48.0, optional SageAttention-rocm |
| MI300X VF, gfx942, 192 GB, Linux, ComfyUI 0.48.0, torch 2.14.1+rocm7.2 | Native Pixal3D single and multiview, TRELLIS.2, INT8 and BF16 |
| RDNA4 / gfx12, other CDNA, physical 8 GB and 12 GB | Hardware validation outstanding. The gfx12 blocked matrix product remains enabled. |

`attention=auto` uses [SageAttention-rocm](https://github.com/TwelveNights/SageAttention-rocm) for eligible operations when installed. Follow that project's OS-specific installation guide if desired. Select `pytorch` to use PyTorch's kernels or `sage` to require SageAttention. Native ComfyUI nodes use their own attention configuration. Painting uses FP16. BF16 in the TripoSG loader changes shape precision. MIOpen convolutions and the local SDPA override are scoped to node execution. The pack respects an existing `MIOPEN_FIND_MODE` setting.

## License and attribution

Original wrapper code is [Apache-2.0](LICENSE). Vendored [TripoSG](vendor/triposg_pkg/LICENSE) and [TripoSR](vendor/triposr/LICENSE) are MIT. [Step1X](vendor/step1x/LICENSE) is Apache-2.0. Consult the [Tencent Hunyuan 3D 2.1 Community License](vendor/hy3dpaint/LICENSE) and [notices](vendor/hy3dpaint/Notice.txt) before using the painter. **That license expressly excludes the EU, United Kingdom and South Korea.** Each set of weights has its own terms. See the [model guide](docs/models.md) for upstream repositories, credits and the Stable Fast 3D and SPAR3D feasibility findings.
