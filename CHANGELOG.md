# Changelog

All notable changes to **BluePhaze24x7 3D Forge** are documented in this file.

## [2.0.1] - 2026-12-28

### Changed
- **Untangled Workflow Layouts & Enlarged Previews:**
  - Enlarged the **`SaveGLB`** interactive 3D preview viewport to **`600×620`** in both `BluePhaze24x7_Commercial3D_Direct3DV3_GameReady_v2.json` and `BluePhaze24x7_Commercial3D_Trellis2_GameReady_v2.json` so generated 3D assets render immediately without manual resizing.
  - Added **`Preview 4-View Turnaround (Masked)`** (`PreviewImage`, `500×440`) to Group 1 of `Direct3DV3_GameReady_v2` for quick silhouette inspection before 3D reconstruction.
  - Reorganized Group 4 of `Direct3DV3_GameReady_v2` into 5 clean columns (`Alignment & Cameras`, `2K Bake Nodes`, `240×260 Texture Previews`, `Apply/AssetPacker/UnityMaskMap`, and `3D Preview`), moved the Low-Poly Retopology & UV Unwrap row into Group 2, and added clearance between `Shared negative prompt` / `Front prompt` and `CreateCameraInfo` / `CreateCameraOrbit`.
  - Moved `BP3D_MaskCleanup` into `Image Pre-Processing`, added `Low-Poly Retopology & 2K Baking` and `3D Preview & Game-Ready Export` groups, and arranged the 7 `SaveImage` texture previews into a 2-row grid in `Trellis2_GameReady_v2`.
- **Emission Calibration Polish:**
  - Tightened `BP3D_EmissionExtractor` defaults in `Direct3DV3_GameReady_v2` from `(0.72, 0.45)` to **`(0.80, 0.55)`** (`luminance_threshold`, `saturation_threshold`) to prevent warm skin/brass highlights from bleeding into `Emission.png`.

## [2.0.0] - 2026-12-27

### Added
- Initial public commercial-safe v2.0 release:
  - `BluePhaze24x7_Commercial3D_Direct3DV3_GameReady_v2.json` (`FLUX.2 Klein Base 4B` 4-view turnaround → `VecShape` → `Direct3D-V3 1.1` → `Marigold IID` + `BP3D_FrequencyDelight` + `BP3D_PBRCalibrator` → 2K Normal/AO/PBR bake → `BP3D_AssetPacker`).
  - `BluePhaze24x7_Commercial3D_Trellis2_GameReady_v2.json` (`BiRefNet` + `BP3D_MaskCleanup` + `MoGe-2` → `TRELLIS.2` / `Pixal3D` switch → 2K O-Voxel/Normal/AO bake → `BP3D_PBRCalibrator` → `BP3D_AssetPacker`).
  - `BP3D_AssetPacker` node for ground-snapped `.glb` export, Unity URP/HDRP `MaskMap`, and JSON QC reporting.
  - Documentation & tooling: `USER_GUIDE_V2.md`, `PROMPT_GUIDE_V2.md`, `SECURITY.md`, `scripts/preflight_check.py`, `scripts/validate_workflow.py`, and GitHub CI/Comfy Registry publishing workflows.
