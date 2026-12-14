# Changelog

## 1.1.0 — 2026-12-14

### Compatibility and installation

- Retains the original TripoSG and Hunyuan3D Paint IDs, saved workflow JSONs, loader directories, registry name and publisher. New painter options are optional for existing API prompts.
- Removes PyMeshLab from the requirements. The pack uses prebuilt Python packages and keeps the installed ROCm torch build.
- Supports extra model paths, pinned Hub revisions, complete local snapshots and recovery of missing or truncated downloads.

### Generation and painting

- Adds six nodes for TripoSG Scribble, TripoSR and Step1X-3D-Geometry-1300m. All produce native ComfyUI meshes.
- Adds nine example workflows, including native Hunyuan3D-2mini, 2mv and 2mv Turbo with the painter, plus INT8 Pixal3D single and multiview and TRELLIS.2 with native material baking.
- Adds a paint seed, target face count, batch painting, progress and cancellation, staged offload and tiled RealESRGAN. Model memory is requested through ComfyUI. Renderer buffers last for one mesh.
- Skips candidate rendering for six cameras, streams paired projections, shares vertex inpainting and eliminates the redundant reference-only guidance branch when rescaling is off.
- Uses scoped backend settings, separate RNG generators and a bounded fallback for unfused multiview attention. The gfx12 matrix multiplication workaround remains in place.

### Output changes

- Corrects mask polarity for large foregrounds, handles soft masks and preserves TripoSG's original symmetric padding.
- Resizes every 768-pixel view. Writes the requested 1024, 2048 or 4096 PBR dimensions into the native mesh with no intermediate JPEG or OBJ. **Existing workflows now export larger maps by default.** Enable `downsample` for the previous half-size dimensions.
- Preserves glTF UV orientation, roughness in green and metallic in blue. Higher resolution, removal of intermediate rounding, mask fixes and FP16 arithmetic can change pixel and seam values.

See [validation](docs/validation.md) for measured performance, known topology limitations and reproducible tests. The [model guide](docs/models.md) lists license terms and the blockers for Stable Fast 3D and SPAR3D.
