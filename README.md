# BluePhaze24x7 3D Forge

ComfyUI helper nodes and a four-stage template for generating a 3D asset with
BaseColor, Metallic, Roughness, and Emission maps. The repository code is MIT
licensed; model weights and third-party nodes have their own terms (see
[Model licenses](#model-licenses)).

## Included nodes

| Class key | Display name | Purpose |
| --- | --- | --- |
| `BP3D_MaskCleanup` | Mask Cleanup (BluePhaze24x7) | Removes studio-background pockets and mask halos while protecting white subjects. |
| `BP3D_OrthoViewAlign` | Ortho View Align (BluePhaze24x7) | Applies one silhouette transform to the image, mask, and up to three PBR maps. |
| `BP3D_FrequencyDelight` | Frequency-Separated Delight (BluePhaze24x7) | Uses Marigold low frequencies while preserving raw image high-frequency detail. |
| `BP3D_PBRCalibrator` | PBR Metallic & Roughness Calibrator (BluePhaze24x7) | Calibrates metallic and roughness maps and reduces metallic bias. |
| `BP3D_EmissionExtractor` | Emission Extractor (BluePhaze24x7) | Extracts bright, saturated pixels inside the subject mask. |
| `BP3D_MarigoldIID` | Marigold IID Appearance (BluePhaze24x7) | Runs Marigold IID Appearance v1.1 and returns albedo, metallic, and roughness. |
| `BP3D_AssetPacker` | Game-Ready Asset Packer & QC (BluePhaze24x7) | Packs mesh + BaseColor, ORM, Normal, and Emission into a single `.glb`, normalizes ground pivot/scale, emits Unity MaskMap, and outputs a QC report. |

### Node behavior

- **Mask Cleanup** strips enclosed and border-connected white pockets that
  match the studio background, then erodes the mask by `erode_px` to reduce
  halos. It skips destructive cleanup when the mask suggests a mostly white
  subject.
- **Ortho View Align** scales and centers the subject to
  `target_height_fraction` (default `0.83`) of a square canvas, applying the
  same transform to the image, mask, and connected PBR maps. Unconnected map
  outputs are black. When the optional `mesh` and `camera_info` inputs are
  connected (the bake's mesh and cameras), each view is instead fitted to the
  mesh's projected silhouette box and `target_height_fraction` is ignored.
- **Frequency-Separated Delight** blends Marigold and raw low frequencies by
  `low_freq_blend`, while preserving the raw image's high-frequency detail.
  `blur_radius` is the Gaussian sigma in pixels.
- **PBR Calibrator** compensates for Marigold's positive metallic bias; a
  negative `bg_metallic_floor` auto-estimates the floor from the background.
  Saturated non-gold dielectrics are driven toward zero metallic.
- **Emission Extractor** keeps bright, saturated pixels inside the mask on
  black; neutral speculars and background are rejected.
- **Marigold IID** returns sRGB albedo and linear metallic/roughness. It
  processes each view in turn to limit GPU memory.

The image-processing nodes support batches; masks can be `[H, W]` or
`[B, H, W]`.

The first five nodes use ComfyUI's bundled `torch`, `numpy`, and Pillow.
`BP3D_MarigoldIID` additionally requires `diffusers`, `transformers`,
`accelerate`, and `safetensors`; install the optional dependencies into the
same Python environment ComfyUI uses:

```bat
<ComfyUI>\python_embeded\python.exe -m pip install -r <repo>\requirements.txt
```

## Install

### Option 1: ComfyUI Manager / Comfy Registry (Recommended)

1. Open **ComfyUI Manager → Custom Nodes Manager** and search for **BluePhaze24x7 3D Forge** (or install via CLI: `comfy node install comfyui-bluephaze24x7-3dforge`).
2. Restart ComfyUI.
3. Open **Workflow → Browse Templates → BluePhaze24x7 3D Forge** to load a `v2.0` template, then use ComfyUI's built-in **Missing Models** dialog (or run `preflight_check.py` below) to download the weights.

### Option 2: Manual Git Clone

Clone into `ComfyUI/custom_nodes/`, install Python dependencies into ComfyUI's Python, and restart ComfyUI:

```bat
cd <ComfyUI>\custom_nodes
git clone https://github.com/BluePhaze24x7/ComfyUI-BluePhaze24x7-3DForge.git
<ComfyUI>\python_embeded\python.exe -m pip install -r ComfyUI-BluePhaze24x7-3DForge\requirements.txt
```

### Preflight Check & Optional Model Downloader

Run the opt-in preflight script to verify Python packages, `ComfyUI-VecShape` (for `Direct3DV3_GameReady_v2`), and model file placement:

```bat
python scripts\preflight_check.py --comfy-dir "<ComfyUI>" --workflow all
```

Pass `--download-models` to automatically download any missing `.safetensors` weights into `<ComfyUI>\models\`:

```bat
python scripts\preflight_check.py --comfy-dir "<ComfyUI>" --workflow trellis2 --download-models
```

## Run the workflow templates (v2.0 Game-Ready & v1.0)

Open ComfyUI's **Browse Templates** menu (or load directly from `example_workflows/`):

* **`BluePhaze24x7_Commercial3D_Direct3DV3_GameReady_v2.json`** — **4-View Turnaround + Sharp Sculpted Relief + 2K Normal/AO/PBR Bake** (`FLUX.2 Klein 4B` Apache-2.0 → `VecShape` → `Direct3D-V3 1.1` MIT → `DecimateMesh` 25K → `BakeNormalMapFromMesh`/`BakeAmbientOcclusion` → `BP3D_MarigoldIID` + `BP3D_AssetPacker`).
* **`BluePhaze24x7_Commercial3D_Trellis2_GameReady_v2.json`** — **Fast Single-Image 360° Seamless O-Voxel PBR** (`BiRefNet` + `MoGe-2` FoV → `TRELLIS.2` MIT / `Pixal3D` MIT switch → `DecimateMesh` 25K → `BakeTextureFromVoxel` + Normal/AO → `BP3D_PBRCalibrator` + `BP3D_AssetPacker`).
* **`BluePhaze24x7_Commercial3D_PBR_v1.json`** (and `D5_FaceProtection` / `D6_MeshFit`) — Legacy 1K high-poly v1.0 templates.

See [USER_GUIDE_V2.md](USER_GUIDE_V2.md) for the full template decision matrix, node-by-node tuning guide, Unity/Unreal import checklist, and commercial license breakdown, [PROMPT_GUIDE_V2.md](PROMPT_GUIDE_V2.md) for 3D-ready prompting templates and anti-patterns, and [CHANGELOG.md](CHANGELOG.md) for release notes.

The graph can generate a turnaround from its front-view prompt. To use a
concept image instead, follow the Group 1 note in the graph: choose a square
image and connect it to both the front reference conditioning and the view
batch. Use a single centered subject with the full body visible.

### Experimental D5 face-protection copy

[`BluePhaze24x7_Commercial3D_PBR_v1_D5_FaceProtection.json`](example_workflows/BluePhaze24x7_Commercial3D_PBR_v1_D5_FaceProtection.json)
is a separate, optional copy; the default template is unchanged. Its feathered
128x120 px region (x=448, y=106 at 1024x1024) removes central-face pixels from
the left and right view masks only. Front and back views remain untouched.
Adjust the `SolidMask`, `FeatherMask`, and `MaskComposite` widgets to fit another
aligned subject, or reconnect `BP3D_OrthoViewAlign.aligned_mask` directly to
the four bake nodes to bypass the protection. Outputs go to
`ComfyUI/output/BluePhaze24x7/FaceProtection_D5/`.

### Experimental D6 mesh-fit copy

[`BluePhaze24x7_Commercial3D_PBR_v1_D6_MeshFit.json`](example_workflows/BluePhaze24x7_Commercial3D_PBR_v1_D6_MeshFit.json)
builds on D5 and connects the unwrapped mesh and bake cameras to
`BP3D_OrthoViewAlign`. `CreateCameraInfo` frames the mesh by its
bounding-sphere diameter, so a fixed `0.83` height fraction can leave the
painted views smaller than the mesh silhouette. The bake then shows a smaller
copy of the texture inside the mesh outline. In the dark elf ranger test, the
mesh projected 890 px tall while the fixed-fraction views were 850 px.
Mesh-fit alignment matched them, and mesh pixels without source paint dropped
from 28,548 to 12,824. The face-protection region is rescaled to 134x126 px
(x=445, y=87; 13 px feather). Outputs go to
`ComfyUI/output/BluePhaze24x7/MeshFit_D6/`. The fresh run took 354.9 s, with
14,408 MiB peak VRAM.

### Sample prompts

Paste one of these into **Front prompt** in Group 1 and leave the left, back,
and right prompts unchanged. They use the front image as their reference.
For a first run, avoid weapons, capes, and other parts that overlap the
silhouette or look different when viewed from behind.

**Dark elf ranger (humanoid)**

> Straight-on orthographic front view of one full-body stylized dark elf ranger
> with dusky violet skin, pointed ears, short silver hair, fitted forest-green
> leather armor, brown boots, and simple bronze buckles. Neutral A-pose, arms
> angled slightly away from the torso, feet apart, hands empty. No bow, cape,
> or loose straps. Show the entire figure from head to toe, centered with
> generous margins, on a plain white background. Flat neutral studio lighting,
> no cast shadows, no perspective distortion.

**Copper courier robot (hard surfaces)**

> Straight-on orthographic front view of one full-body stylized copper courier
> robot with rounded armor plates, exposed dark rubber joints, and one small
> glowing cyan chest panel. Neutral A-pose, arms clear of the torso, feet apart,
> hands empty. No cables or accessories. Show the entire figure centered with
> generous margins on a plain white background. Flat neutral studio lighting,
> no cast shadows, no perspective distortion.

**Ceramic lantern (prop)**

> Straight-on orthographic front view of one squat ceramic lantern with a matte
> teal body, a bronze base, and a narrow glowing amber band around its middle.
> A simple solid shape with no handle, cutouts, or lettering. Show the whole
> object centered with generous margins on a plain white background. Flat
> neutral studio lighting, no cast shadows, no perspective distortion.

### Stages

1. **Input and turnaround:** FLUX.2 Klein 4B creates front, left, back, and
   right views; BiRefNet segments them and `BP3D_MaskCleanup` tidies the masks.
2. **Geometry:** VecShape creates a coarse mesh from the front view. Direct3D-V3
   1.1 INT8 refines it at 512 and 1024; the graph welds coincident vertices and
   normalizes shading.
3. **PBR decomposition:** `BP3D_MarigoldIID` processes each camera view
   individually. It returns sRGB albedo and linear metallic/roughness maps;
   Frequency-Separated Delight restores high-frequency albedo detail, and the
   calibrator and emission extractor prepare the remaining maps.
4. **Projection and export:** the aligned views use a target silhouette height
   fraction of `0.83`. The graph creates a four-camera orthographic orbit,
   unwraps with 4-pixel UV padding, bakes the maps, and saves a textured GLB.
   The GLB contains BaseColor, Metallic, and Roughness. Emission is saved as a
   separate PNG because the installed `ApplyTextureToMesh` node has no
   emissive input.

### Models and GPU memory

The template's model loaders declare their downloadable files in ComfyUI's
native Missing Models dialog. The three Marigold files are placed in
`ComfyUI/models/marigold/`. If downloading them in a browser, rename them to
the dialog's names because the upstream UNet and VAE share the same filename:

- `marigold-iid-appearance-v1-1_unet_fp16.safetensors`
- `marigold-iid-appearance-v1-1_vae_fp16.safetensors`
- `marigold-iid-appearance-v1-1_text_encoder_fp16.safetensors`

The desktop Missing Models downloader uses the declared names. VecShape is the
exception: its model loader downloads its roughly 17 GB model bundle to
`ComfyUI/models/vecshape/` on first use rather than through the dialog. It also
uses `facebook/dinov2-large` from the Hugging Face cache.

The graph is configured for a 16 GB GPU: geometry uses the 512-to-1024 INT8
cascade, and Marigold runs one view at a time with four denoising steps. Close
other GPU-heavy applications before running. If memory is insufficient, lower
the 1024-pixel generation or bake sizes; avoid the 1536 geometry stage on a
16 GB card.

Outputs are written under `ComfyUI/output/BluePhaze24x7/`:
`Asset.glb`, `BaseColor.png`, `Metallic.png`, `Roughness.png`, and
`Emission.png` (ComfyUI may append batch or collision suffixes).

## Model licenses

The workflow was assembled to use permissive commercial-use weights where
available. Two user-approved exceptions are included and should be reviewed
against their upstream terms before commercial deployment:

- Marigold IID Appearance v1.1: CreativeML Open RAIL++-M.
- Direct3D-V3's DINOv3 ViT-H conditioning encoder: Meta DINOv3 License.

Other declared model weights use MIT or Apache-2.0 licenses, including
VecShape's MIT-licensed weights. VecShape self-provisions its bundle. The
Hugging Face cache dependency `facebook/dinov2-large` is Apache-2.0.
The repository's [MIT license](LICENSE) applies to this code, not third-party
nodes, model weights, or generated assets. Always review current upstream
licenses and any usage conditions yourself.

## Validation and tests

Run the CPU node tests with ComfyUI's Python and the standalone workflow
validator with Python:

```bat
<ComfyUI>\python_embeded\python.exe tests\test_nodes.py -v
python -m unittest tests.test_validate_workflow -v
python scripts\validate_workflow.py
python scripts\validate_workflow.py --live-url http://127.0.0.1:8188
python scripts\validate_workflow.py example_workflows\BluePhaze24x7_Commercial3D_PBR_v1_D5_FaceProtection.json --live-url http://127.0.0.1:8188
python scripts\validate_workflow.py example_workflows\BluePhaze24x7_Commercial3D_PBR_v1_D6_MeshFit.json --live-url http://127.0.0.1:8188
```

The validator checks graph links and structure, all BP3D node schemas, model
download declarations, and (when given `--live-url`) every workflow node
against the running ComfyUI `/object_info` registry.

### Recorded GPU validation

The full workflow completed through ComfyUI's API using the template defaults
and the generated front-view prompt. On an NVIDIA GeForce RTX 5080 (16,303 MiB)
with ComfyUI 0.48.0, frontend 1.61.17, Python 3.12.10, and PyTorch 2.8.0+cu128,
it finished in 421.61 seconds. `nvidia-smi` sampling recorded 14,559 MiB peak
use (2,949 MiB at queue time). The four 1024x1024 PNGs were verified, as was
the GLB 2.0 file with one mesh, an embedded BaseColor texture, and an embedded
Metallic/Roughness texture. The Emission PNG is separate.

The dark elf ranger sample above also ran end to end at template defaults on
the same RTX 5080: 320.97 seconds and 13,902 MiB sampled peak GPU memory. It
exported one 1,865,395-triangle mesh and four 1024x1024 maps. The Emission map
was black for this non-glowing subject. The robot and lantern prompts are
suggested test inputs, not recorded runs.

A separate six-node BP3D smoke graph using synthetic 256x256 input, one
Marigold step, and 256-pixel processing completed in 6.05 seconds with 4,876
MiB sampled peak use (2,875 MiB baseline). This reduced smoke run is not a
production-quality timing. GPU timings vary by hardware and system load.

## License

MIT for this repository's code; see [LICENSE](LICENSE).
