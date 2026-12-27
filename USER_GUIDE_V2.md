# BluePhaze24x7 3D Forge v2.0 — User & Trade-Off Guide

**Target Hardware Baseline:** 16 GB VRAM (RTX 5080) | ComfyUI Native 3D + BP3D Nodes  
**Goal:** Game-Ready & Asset-Store-Ready `.glb` Assets with Clear Commercial Licensing

---

## 1. Template Decision Matrix: Which v2.0 Flow Should You Use?

Both `v2.0` templates produce a **decimated, UV-unwrapped low-poly `.glb`** with embedded **2K BaseColor, ORM (AO + Roughness + Metallic), Tangent-Space Normal, and Emission** maps, a **ground-snapped pivot (`Y=0`)**, a **Unity URP/HDRP MaskMap**, and a **JSON QC report**.

| Feature | `Direct3DV3_GameReady_v2` | `Trellis2_GameReady_v2` (`True` = TRELLIS.2) | `Trellis2_GameReady_v2` (`False` = Pixal3D) |
| :--- | :--- | :--- | :--- |
| **Best For** | Stylized characters/props generated from **text prompts** or needing strict **4-view consistency** | **Single-image / perspective concept art** needing **360° seamless PBR** with zero blind spots | **Single-image props/characters** where **exact front-view pixel alignment** is top priority |
| **Text-to-3D Built In?** | **Yes** (`FLUX.2 Klein 4B` 4-view turnaround) | Image-to-3D (pair with any Concept image) | Image-to-3D (pair with `MoGe-2` FoV) |
| **Geometry Style** | Sharp sculpted relief (`VecShape` → `Direct3D-V3 1.1` 512→1024) | Clean sparse O-Voxel (`TRELLIS.2` 1024) | Clean sparse voxel (`Pixal3D` 1024) |
| **Texturing Method** | `BP3D_MarigoldIID` + `BP3D_FrequencyDelight` + 4-view projection (`blend_exponent=8.0`) | Native 3D O-Voxel PBR (`BakeTextureFromVoxel` — zero blind spots) | Native 3D O-Voxel PBR (`BakeTextureFromVoxel`) |
| **Speed (16 GB GPU)** | Slower (~5–7 min end-to-end) | **Fastest** (~1.5–2.5 min end-to-end) | Fast (~2–3 min end-to-end) |
| **Commercial License Stack** | Apache 2.0 (`FLUX.2 4B`) + MIT (`Direct3D-V3`, `BiRefNet`, `VecShape` code*) + Open RAIL++-M (`Marigold`) + Meta `DINOv3` | **Pure MIT** (`TRELLIS.2`, `BiRefNet`, `MoGe-2`) + Meta `DINOv3` | **Pure MIT** (`Pixal3D`, `BiRefNet`, `MoGe-2`) + Meta `DINOv3` |

*\*Note: `ComfyUI-VecShape` carries an upstream Tencent Hunyuan FlashVDM notice on its vendored FlashVDM portions. If you want the cleanest possible commercial IP chain (zero FlashVDM, zero RAIL++-M), prefer **`Trellis2_GameReady_v2`**.*

*(Why `UltraTex` and `Hunyuan3D` are excluded: `UltraTex` relies on `FLUX.2 Klein 9B` Non-Commercial weights, and `Hunyuan3D` uses the Tencent Hunyuan Community License with MAU/service restrictions.)*

---

## 2. Node-by-Node Settings & Trade-Offs

### Stage 1: Input & Masking
* **`BP3D_MaskCleanup` (`strip_enclosed_white=True`, `white_threshold=0.92`, `erode_px=2`):**
  * **Trade-off:** `erode_px=2` removes white studio halos cleanly without eating thin straps. Drop to `1` for slender weapons/antennae; raise `white_threshold` to `0.95` if bright white armor is being clipped.
* **`MoGeInference` → `MoGeGeometryToFOV` (`Trellis2_GameReady_v2` only):**
  * Automatically estimates camera field-of-view for perspective concept art so `Pixal3D` doesn't distort depth.

### Stage 2: High-Poly Geometry
* **`VecShapeImageToMesh` (`steps=25`, `guidance_scale=5.0`, `resolution='512'`, `fix_normals=True`):**
  * **Trade-off:** `25` steps is ~2× faster than `50` with nearly identical coarse silhouette for `Direct3D-V3` to refine. Keep `fix_normals=True` because upstream VecShape outputs inside-out winding.
* **`Direct3DV3Conditioning` / `Direct3DV3UpsampleStage` (`512 → 1024`, `steps=8`, `cfg=4.0`):**
  * **Trade-off:** `1024` INT8 (`8` steps) is the sweet spot on 16 GB VRAM. Avoid `1536` on 16 GB cards if running FLUX.2 + Marigold in the same graph.
* **`Trellis2UpsampleStage` (`1024` vs `1536`):**
  * **Trade-off:** Set to **`1024`** by default for 16 GB RTX 5080 stability. Only switch to `1536` on 24 GB+ GPUs.
* **`WeldVertices(1e-05)` → `FillHoles(max_perimeter=0.03, max_vertices=16)` → `MeshSmoothNormals(60)`:**
  * Seals small micro-holes before decimation and normal baking. Keep `max_vertices <= 16` so large intentional openings aren't bridged.

### Stage 3: Game-Ready Retopology & 2K Baking
* **`DecimateMesh` (`target_face_count=25000`, `placement_mode='midpoint'`):**
  * **Recommended Budgets:** `5,000–12,000` tris for environment props; `20,000–35,000` tris for hero characters.
  * **Trade-off:** `midpoint` is the cumesh-faithful preset that preserves thin features cleanly; switch to `qem` only for hard-surface architectural assets needing crease-weight tuning.
* **`UnwrapMesh` (`segmenter='pec'`, `resolution=2048`, `padding=4`, `weld_distance=0.0002`):**
  * **Trade-off:** `pec` runs on GPU and is dramatically faster than CPU `adaptive`. Running `UnwrapMesh` *after* `DecimateMesh` makes 2K unwrapping fast and maximizes texel density.
* **`BakeNormalMapFromMesh` (`resolution=2048`, `cage_distance=0.05`, `ignore_backfaces=True`):**
  * **Trade-off:** If thin overlapping armor plates show missing patches, raise `cage_distance` to `0.08`; if tight fingers/folds grab opposite surfaces, lower to `0.025`.
* **`BakeAmbientOcclusion` (`resolution=2048`, `samples=64`, `max_distance=0.5`, `bias=0.01`):**
  * **Trade-off:** `64` samples is clean and fast. Raise `bias` to `0.02` if flat surfaces show dark speckling.

### Stage 4: PBR Calibration & Projection
* **`BP3D_FrequencyDelight` (`low_freq_blend=0.35`, `blur_radius=12.0` — `Direct3DV3_GameReady_v2`):**
  * **Trade-off:** Higher `low_freq_blend` lifts baked shadows more aggressively but can flatten stylized color contrast.
* **`BP3D_PBRCalibrator`:**
  * In `Direct3DV3_GameReady_v2`: `bg_metallic_floor=-1.0` auto-estimates and removes Marigold's ~0.33 metallic bias.
  * In `Trellis2_GameReady_v2`: `bg_metallic_floor=0.0` preserves TRELLIS.2's native O-Voxel metallic channel while still suppressing false metallic sheen on saturated non-gold dielectrics.
* **`BakeTextureFromViews` (`resolution=2048`, `blend_exponent=8.0`, `fill_unseen=True` — `Direct3DV3_GameReady_v2`):**
  * **Trade-off:** `blend_exponent=8.0` strongly favors head-on cameras, preventing side-view smearing across faces without needing hardcoded pixel masks. Lower to `4.0` if seams between views look too sharp.

### Stage 5: Export & Engine Integration (`BP3D_AssetPacker`)
* **`normal_convention`:**
  * **`OpenGL (+Y, glTF/Unity)` (Default):** Standard for glTF 2.0, Unity, Godot, and Blender.
  * **`DirectX (-Y, Unreal)`:** Automatically inverts the Normal Map green channel.
* **`normalize_transform` + `target_height_meters`:**
  * Centers `X/Z` at `(0, 0)` and snaps mesh bottom to `Y = 0.0` (e.g., `1.80` m for humanoids, `0.50` m for props; `0.0` keeps original scale).
* **Outputs:**
  1. `<prefix>.glb`: Self-contained glTF 2.0 binary with embedded BaseColor, ORM (`R=AO, G=Roughness, B=Metallic`), Normal, and Emission (omitted automatically if black).
  2. `UnityMaskMap.png`: Ready for Unity URP/HDRP Lit/MaskMap (`R=Metallic, G=AO, B=0, A=Smoothness`).
  3. `qc_report` (JSON string): Triangle count, watertightness, winding consistency, UV validity, physical dimensions, and `PASS` / `PASS WITH WARNINGS` verdict.

---

## 3. Validation Commands

```bat
<ComfyUI>\python_embeded\python.exe tests\test_nodes.py -v
python -m unittest tests.test_validate_workflow -v
python scripts\preflight_check.py --comfy-dir "<ComfyUI>"
python scripts\validate_workflow.py example_workflows\BluePhaze24x7_Commercial3D_Direct3DV3_GameReady_v2.json --live-url http://127.0.0.1:8188
python scripts\validate_workflow.py example_workflows\BluePhaze24x7_Commercial3D_Trellis2_GameReady_v2.json --live-url http://127.0.0.1:8188
```
