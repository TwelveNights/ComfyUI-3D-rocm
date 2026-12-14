# Validation for 1.1.0

The baseline is release 1.0.5 at `712acff`. Measurements below are from local checkouts. They are small, matched engineering checks, with one warm observation per input for each listed build. Run more passes to estimate variance on your system.

## Image to GLB

Direct node calls used TripoSG FP16, 25 steps, guidance 7, seed 42, octree depth 8, reference alpha from PNG, six 512 views, painter seed 0, target 40,000 faces, 2048 bake and `keep_loaded=false`. The release exports 1024 maps under those settings. This build exports 2048. Both use ComfyUI's GLB writer. Shape, paint and export are timed separately with device synchronization. Total includes all three and excludes opening the input PNG and downloading weights.

Cold means the first chair in a fresh process with local weights. OS caches and MIOpen kernel caches were left in place. Warm means the second pass, after processing every input once. The Linux sequence was chair, robot, chair, robot. Windows used chair twice. The reported reduction is `100 × (1 − new paint time / old paint time)`. Runs with overlapping benchmark jobs were discarded.

| GPU and input | Build | Cold total (s) | Warm shape (s) | Warm paint (s) | Warm export (s) | Warm total (s) | Warm peak (GiB) | Paint reduction |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RX 7800 XT, chair | 1.0.5 | 110.79 | 24.99 | 70.17 | 0.08 | 95.23 | 11.99 | — |
| RX 7800 XT, chair | 1.1.0 | 88.32 | 24.84 | 47.45 | 0.29 | 72.59 | 11.32 | 32.4% |
| RX 7800 XT, chair | 1.1.0 staged, tile 256 | 89.30 | 24.83 | 47.94 | 0.32 | 73.09 | 5.81 | — |
| W7900, chair | 1.0.5 | 66.74 | 15.65 | 36.32 | 0.14 | 52.12 | 9.65 | — |
| W7900, chair | 1.1.0 | 54.72 | 15.15 | 26.36 | 0.51 | 42.02 | 7.93 | 27.4% |
| W7900, robot | 1.0.5 | — | 17.49 | 33.53 | 0.15 | 51.16 | 9.65 | — |
| W7900, robot | 1.1.0 | — | 16.93 | 25.08 | 0.49 | 42.49 | 8.22 | 25.2% |

RX 7800 XT used a fresh AMD Windows portable build of ComfyUI 0.48.0 with torch 2.9.1+rocm7.2.1 and PyTorch SDPA. Stage profiling was on for both builds. W7900 Dual Slot used Linux, ComfyUI 0.45.0, torch 2.10.0+rocm7.0 and `auto` with the ROCm implementation of SageAttention installed. Stage profiling was off for the Linux table. Compare versions within one row pair. Hardware, CPU, attention settings and ComfyUI versions differ between hosts.

Peak means `torch.cuda.max_memory_allocated` across shape and painting. The driver, display, non-PyTorch allocations, allocator fragmentation and other applications can require additional VRAM. These cards have 16 and 48 GB respectively. The physical 8 GB and 12 GB targets still require tests.

### Where the time went

An initial W7900 profile after the projection rewrite put 20.57 of 33.45 warm painting seconds in multiview diffusion. The two guidance residuals have the same per-view multiplier. Their reference-only terms cancel, so ordinary inference now runs two branches. Nonzero guidance rescaling still needs the reference-only prediction. This transformation can change FP16 rounding.

| RX 7800 XT warm stage, chair | 1.0.5 (s) | 1.1.0 (s) |
| --- | ---: | ---: |
| xatlas | 2.61 | 2.77 |
| UV rasterization | 0.13 | 0.12 |
| Camera selection | 0.63 | <0.001 |
| Normal and position rendering | 0.67 | 0.55 |
| Multiview diffusion | 50.41 | 35.09 |
| RealESRGAN | 7.14 | 5.07 |
| Projection and blending | 1.88 | 0.43 |
| Inpainting | 2.10 | 1.92 |

These instrumented stages exclude some transfers, simplification and output preparation. They do not sum to total time. The upscaler was untiled in both columns. Workspace selection can affect convolution speed.

## Fidelity and topology

The CPU bake fixture uses fixed cameras and independent random material maps. At 256 it matched the release mask and floating-point output exactly. On the W7900 and shared MI300X at 512 the same test matched coverage, with a maximum absolute channel error of 2.98e-7. The peak PyTorch allocation in the last warm projection run fell from 552 to 178 MiB on the W7900 and from 596 to 222 MiB on the MI300X. This isolates projection from diffusion, packing and texture codecs.

For the end-to-end comparison we sampled 50,000 surface points with a fixed seed and rendered four matching orthographic views at 320 pixels. Errors are mean absolute differences on the common visible pixels, using unlit RGB and the linear G/B material channels on a 0–255 scale. The surface metric is the mean of the two directional nearest-sample distances in model units. Geometry statistics merge coincident UV seam vertices. Inspect the saved views as well as the metrics, especially on thin features.

| Comparison against 1.0.5 | Silhouette IoU | Surface distance | RGB error | Roughness error | Metallic error |
| --- | ---: | ---: | ---: | ---: | ---: |
| W7900 chair | 1.000 | 0.00000485 | 2.24 | 2.10 | 0.92 |
| W7900 robot | 1.000 | 0.00000694 | 2.49 | 1.58 | 1.51 |
| RX 7800 XT chair | 1.000 | 0.00000980 | 2.32 | 1.62 | 0.73 |
| RX 7800 XT chair, staged | 1.000 | 0.00000980 | 2.33 | 1.63 | 0.79 |

Each W7900 sheet shows 1.0.5 above 1.1.0. These are unlit base-color renders, so use the table for the two additional material channels. Inputs are the MIT-licensed TripoSR examples credited below.

![Four views of the painted chair from both builds](../assets/compare-chair.png)

![Four views of the painted robot from both builds](../assets/compare-robot.png)

All compared outputs have 40,000 faces. The W7900 chair is watertight after welding, while the Windows chair is not. The W7900 robot has open or non-manifold edges in both versions. Its welded vertex and Euler counts can differ after eliminating the intermediate OBJ rounding. A mesh suitable for a viewer may still require repair for printing.

## Functional checks

- Both original workflows ran on ComfyUI 0.48.0 on the W7900. Each exported the shape and painted GLB. Native 2mini, 2mv and 2mv Turbo also exported painted meshes. The four-view input produced a recognizable subject across views. These native surface-net results were not watertight after simplification.
- Scribble used [the cat sketch](https://github.com/TwelveNights/TripoSG-rocm/blob/b809733d46741b1d44d8fa578f5eb916168ef19d/assets/example_scribble_data/cat_with_wings.png) and “a cat with wings”. A direct 16-step run produced 171,142 faces in 18.65 seconds with a 5.72 GiB peak. The shipped graph exported a GLB.
- TripoSR used 1.92 GiB on the W7900 at 192³. Warm shape times were 1.78 seconds for the chair and 1.57 seconds for the robot. CPU runs at 128³ produced 20,644 and 38,356 faces respectively. Step1X at 30 steps and resolution 128 produced 64,500 and 112,458 faces with a peak of about 2.83 GiB. Both sets of shape outputs were watertight. Both shipped graphs also ran through a fresh Linux Python environment with the existing ROCm torch, torchvision and Triton packages, newly installed ComfyUI and pack dependencies, and a clean pip dependency check.
- TripoSR batch painting on the W7900 exported two 20,000-face GLBs at 1024 with staged offload and 256 tiles. Peak was 5.76 GiB. A 768-view chair run exported both maps at 4096 with an 8.15 GiB peak. Both preserved the device RNG state. Live PyTorch memory after inference was about 108 MiB above process startup in each test.
- On the 16 GB Windows card, a standalone run with an 8 GiB PyTorch allocator cap completed TripoSR plus staged painting at a 5.80 GiB peak. The robot GLB contained two 1024 maps from a downsampled 2048 bake. The script checked that all registered model parameters and buffers moved to CPU and the device RNG state was unchanged. A separate cold TripoSG robot run with a 12 GiB allocator cap on the same card exported 2048 maps in 92.89 seconds at a 5.80 GiB peak.
- A separate W7900 trial using BF16 TripoSG and PyTorch SDPA produced a recognizable chair, with 18.54 seconds warm shape and 37.45 seconds warm FP16 painting. Its topology differed from the FP16/Sage run. Both precision and attention changed, so the run cannot isolate either effect.
- ComfyUI 0.48.0 on a shared Linux MI300X VF with torch 2.14.1+rocm7.2 ran native Pixal3D single-image, Pixal3D multiview and TRELLIS.2 with INT8 and BF16 diffusion checkpoints. All six final GLBs had 2048 PBR maps, consistent winding and watertight geometry after welding seams. Directly simplifying the raw decoded shapes gave patchy surfaces. The shipped graphs apply solid remeshing first. Shared hardware and graph caching preclude a controlled native speed comparison. No custom AMD patch was needed for these native graphs.
- [SageAttention-rocm](https://github.com/TwelveNights/SageAttention-rocm/tree/1d71a30852a7ceead7fe5fc907ff493ed163cfae) offers RDNA3 WMMA and CDNA3 MFMA paths. The pack retains PyTorch SDPA and limits query chunks for large, unfused paint attention. The MI300X native tests do not establish a SageAttention speedup on CDNA. The gfx12 blocked-product regression runs on CPU. RDNA4 still needs on-device corruption and performance checks.

## Reproduce

Use the pack root as the current directory, ComfyUI's Python and locally available weights. On Windows portable substitute the absolute path to `python_embeded\python.exe` and the ComfyUI directory. Run one benchmark process at a time. The scripts are standalone processes and enable the same experimental AOTriton startup setting as ComfyUI unless overridden. They do not change the system Python installation.

### CPU tests

All 20 tests passed on Linux with ComfyUI 0.45.0 and 0.48.0, including prompt conversion against the 0.48.0 schema. They also passed in the Windows portable 0.48.0 environment, with the optional live-schema check disabled. Windows printed an `offload-arch` detection warning after the CPU tests. The separate GPU runs identified the RX 7800 XT and completed. The Linux scikit-image build emitted NumPy deprecation warnings during marching cubes.

```sh
export OMP_NUM_THREADS=4
export COMFYUI_DIR=/path/to/ComfyUI
# Optional for graph-to-prompt validation against your installed nodes
curl -fsS http://127.0.0.1:8188/object_info -o /tmp/3d-schema.json
export COMFYUI_SCHEMA=/tmp/3d-schema.json
python -m unittest discover -s tests -v
```

For the Windows portable build, run from the pack directory. Explicitly adding the current directory handles the embedded interpreter's isolated import path.

```bat
set COMFYUI_DIR=..\..
set OMP_NUM_THREADS=4
..\..\..\python_embeded\python.exe -c "import sys, os, unittest; sys.path.insert(0, os.getcwd()); sys.exit(not unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover(sys.argv[1])).wasSuccessful())" tests
```

Without `COMFYUI_DIR` the Comfy-specific tests skip. The remaining tests load no weights and require no server. The optional schema check expects ComfyUI 0.48.0 with this pack installed.

### End-to-end and stage timings

Use a separate baseline checkout. In an isolated benchmark environment install the extra release dependency `pymeshlab` if needed. The old painter expects its full snapshot including the CLIP text encoder, unlike a fresh 1.1.0 download. Preload the models before measuring. The fixtures are from [TripoSR](https://github.com/VAST-AI-Research/TripoSR/tree/107cefdc244c39106fa830359024f6a2f1c78871/examples).

```sh
git worktree add --detach ../rocm3d-105 712acff
curl -fL https://raw.githubusercontent.com/VAST-AI-Research/TripoSR/107cefdc244c39106fa830359024f6a2f1c78871/examples/chair.png -o chair.png
curl -fL https://raw.githubusercontent.com/VAST-AI-Research/TripoSR/107cefdc244c39106fa830359024f6a2f1c78871/examples/robot.png -o robot.png
export HF_HUB_OFFLINE=1
python scripts/benchmark.py --comfy "$COMFYUI_DIR" --repo ../rocm3d-105 --out old --repeats 3 chair.png robot.png
python scripts/benchmark.py --comfy "$COMFYUI_DIR" --out new --repeats 3 chair.png robot.png
python scripts/compare_runs.py old new
python scripts/compare_glb.py old/chair-1.glb new/chair-1.glb --sheet chair-comparison.png
python scripts/compare_glb.py old/robot-1.glb new/robot-1.glb --sheet robot-comparison.png
```

Add `--profile` to both invocations for synchronized stage timings. Specify `--attention pytorch` or `--attention sage` to force one backend. The table used two passes. Each output directory contains GLBs and `results.jsonl` with input hashes, settings, runtime and device information. The comparison script checks matching devices, settings, hashes and order, then excludes the first pass. Use new output directories for each run.

### Memory, batch, projection and workflow checks

```sh
python scripts/benchmark.py --comfy "$COMFYUI_DIR" --out staged --staged --profile --attention pytorch chair.png
python scripts/benchmark.py --comfy "$COMFYUI_DIR" --out twelve --staged --profile --attention pytorch --allocator-gib 12 --repeats 1 robot.png
python scripts/benchmark.py --comfy "$COMFYUI_DIR" --out sr --shape triposr --shape-only chair.png robot.png
python scripts/check_batch.py --comfy "$COMFYUI_DIR" --out batch chair.png robot.png
python scripts/check_batch.py --comfy "$COMFYUI_DIR" --out capped --allocator-gib 8 --size 2048 --downsample robot.png
python scripts/check_batch.py --comfy "$COMFYUI_DIR" --out large --resolution 768 --size 4096 --attention auto chair.png
python scripts/benchmark_bake.py --repo ../rocm3d-105 --device cuda --size 512 --save reference.npz
python scripts/benchmark_bake.py --device cuda --size 512 --compare reference.npz
python scripts/run_workflow.py --port 8188 --image robot.png example_workflows/triposg-paint.json
python scripts/run_workflow.py --port 8188 example_workflows/pixal3d-multiview-int8.json
```

The direct scripts accept `--models /path/to/models` for an extra root and `--allocator-gib 8` to limit PyTorch in that process. This cap cannot emulate driver behavior on a physically smaller GPU. For CPU projection omit `--device cuda` and use the same size on both runs. For the API runner, start a dedicated local ComfyUI server first. Put the named inputs in its `input` directory. Multiview examples expect `front.png`, `left.png`, `back.png` and `right.png`. The runner handles the shipped graphs, including the original Hunyuan subgraph. API wall time includes queueing and may reuse cached outputs, so use the direct scripts for performance comparisons.
