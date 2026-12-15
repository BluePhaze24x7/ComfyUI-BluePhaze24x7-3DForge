# BluePhaze24x7 3D Forge

Commercial-safe ComfyUI helper nodes for 3D character/asset generation and PBR texturing.
Zero extra dependencies: everything runs on the `torch`, `numpy` and `Pillow` already bundled with ComfyUI.

## Nodes

| Node (class key) | Display name | Category |
| --- | --- | --- |
| `BP3D_MaskCleanup` | Mask Cleanup (BluePhaze24x7) | BluePhaze24x7 3D/Masking |
| `BP3D_OrthoViewAlign` | Ortho View Align (BluePhaze24x7) | BluePhaze24x7 3D/Alignment |
| `BP3D_FrequencyDelight` | Frequency-Separated Delight (BluePhaze24x7) | BluePhaze24x7 3D/PBR |
| `BP3D_PBRCalibrator` | PBR Metallic & Roughness Calibrator (BluePhaze24x7) | BluePhaze24x7 3D/PBR |
| `BP3D_EmissionExtractor` | Emission Extractor (BluePhaze24x7) | BluePhaze24x7 3D/PBR |

- **Mask Cleanup** – strips white studio-background pockets (enclosed gaps between legs/capes plus any
  border-connected white the segmenter kept) using a vectorized torch flood fill, then erodes the
  silhouette by `erode_px` to remove white halos. Pockets of any width are stripped when their colour
  matches the studio backdrop (measured from the border-connected white); subject whites that differ from
  it, such as clipped specular glints, are kept. Stripping is skipped if it would remove most of the
  silhouette (white subjects).
- **Ortho View Align** – scales/centers the subject so its mask height is `target_height_fraction`
  (default 0.83, matching `CreateCameraInfo` ortho framing) of a square canvas. The image, mask and up to
  three PBR maps get the identical transform; unconnected PBR outputs are black canvases.
- **Frequency-Separated Delight** – `low_freq_blend` × Marigold low frequencies + (1 − blend) × raw low
  frequencies + 100 % raw high-frequency detail. `blur_radius` is the Gaussian sigma in pixels.
- **PBR Calibrator** – removes Marigold-IID-Appearance's positive metallic bias (floor auto-estimated
  from the background when `bg_metallic_floor < 0`), drives saturated non-gold dielectrics to 0 metallic,
  and maps roughness between cloth and metal ranges by calibrated metalness.
- **Emission Extractor** – keeps bright (HSV value) and saturated pixels inside the mask on black;
  neutral speculars and background are rejected.

All nodes accept batches (`[B, H, W, C]` images, e.g. 4-view turnarounds) and `[H, W]` or `[B, H, W]`
masks, and are safe on empty masks.

## Install

Clone or junction this folder into `ComfyUI/custom_nodes/`:

```bat
mklink /J "<ComfyUI>\custom_nodes\ComfyUI-BluePhaze24x7-3DForge" "<path-to>\ComfyUI-BluePhaze24x7-3DForge"
```

## Tests

Stdlib `unittest`, CPU only, no pytest required. Run with ComfyUI's Python:

```bat
<ComfyUI python.exe> tests\test_nodes.py -v
```

## License

MIT – see [LICENSE](LICENSE).
