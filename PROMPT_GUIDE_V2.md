# BluePhaze24x7 3D Forge v2.0 — 3D Asset Prompting Guide

**Target Workflows:** `Direct3DV3_GameReady_v2` (4-View Turnaround) & `Trellis2_GameReady_v2` (Single Hero-View)  
**Image Model:** `FLUX.2 Klein Base 4B` (`flux-2-klein-base-4b.safetensors`, Apache-2.0) + `Qwen3-4B` (`qwen_3_4b_fp4_flux2.safetensors`, Apache-2.0)  
**Goal:** Generate 3D-ready concept images and multi-view turnarounds that produce clean silhouettes, accurate geometry, and unbaked 2K PBR maps in your game-ready `.glb` exports.

> See [USER_GUIDE_V2.md](USER_GUIDE_V2.md) for the node-by-node settings, VRAM tuning, and engine import checklist, and [README.md](README.md) for installation and validation commands.

---

## Why 3D Asset Prompting Is Different from 2D Art Prompting

A 2D illustration wants **atmosphere**: dramatic rim lighting, deep cast shadows, lens bokeh, glowing bloom, and dynamic camera angles. A 3D reconstruction + PBR pipeline wants **physical truth**:

1. **No baked lighting:** Any hard shadow or specular hotspot in your generated image gets treated as permanent paint on `BaseColor.png`—even after `BP3D_MarigoldIID` and `BP3D_FrequencyDelight` run.
2. **Clean segmentation:** `BiRefNet v1` and `BP3D_MaskCleanup` need a crisp, high-contrast silhouette on an uncluttered, uniform white studio backdrop.
3. **Geometric consistency:** `Direct3DV3_GameReady_v2` uses one `Front prompt` (Node 11) to generate a `1024×1024` front view, then rotates that front latent via `ReferenceLatent` into separate `Left`, `Back`, and `Right` passes. `Trellis2_GameReady_v2` uses a single hero image plus `MoGe-2` FoV estimation to reconstruct a 360° O-Voxel asset.

### How `FLUX.2 Klein Base 4B` Behaves in This Pipeline

Unlike step-distilled FLUX.2 Klein variants (which run in 4 steps at `CFG 1.0` and ignore negative prompts), `Direct3DV3_GameReady_v2` uses **`flux-2-klein-base-4b.safetensors`** at **`22` Euler steps and `CFG 4.0`** with the **`Qwen3-4B`** text encoder:

* **Natural language over tag spam:** Write 30–80 words of clear, scene-first prose. Comma-separated SD1.5/SDXL buzzwords (`masterpiece, 8k, trending on artstation`) dilute Qwen3's attention and invite 2D illustration habits.
* **Front-loaded attention:** `FLUX.2` weights the opening tokens heavily. Always put **view/camera + subject** first, followed by **pose/silhouette**, **materials**, **framing/background**, and **lighting**.
* **No automatic prompt upsampling:** `FLUX.2 Klein` generates strictly what you describe—if you omit lighting, framing, or feet-to-head visibility, it will invent dramatic shadows or crop the legs.
* **Both positive opposites and `Shared negative prompt` work:** Because the Base 4B model runs at `CFG 4.0`, pair positive visual instructions (*"flat neutral studio lighting, entire figure centered on a plain white background"*) with the concise structural `Shared negative prompt` (Node 10).
* **Exact hex color support:** `FLUX.2` natively understands hex codes (e.g., `#3A5F4B` muted sage) when you need strict color control or want to keep light armor away from pure `#FFFFFF` studio white.

### Commercial-Safe Model Alignment

All recommendations in this guide strictly target the commercial-safe model stack in `ComfyUI-BluePhaze24x7-3DForge`:

* **Permissive Core:** `FLUX.2 Klein Base 4B` (Apache-2.0), `Qwen3-4B` (Apache-2.0), `BiRefNet v1` (MIT), `MoGe-2` (MIT), `TRELLIS.2` (MIT), `Pixal3D` (MIT), `Direct3D-V3 1.1` (MIT), and `VecShape` (MIT weights; see `USER_GUIDE_V2.md` regarding upstream FlashVDM notices).
* **Disclosed Exceptions in `Direct3DV3_GameReady_v2`:** `Marigold IID Appearance v1.1` (CreativeML Open RAIL++-M) and `Meta DINOv3` (`dino_v3_vit_h` / `dino_v3_L_naf`, Meta DINOv3 License).
* **Excluded:** `Hunyuan3D`, `FLUX.2 Klein 9B`, and `UltraTex` are intentionally excluded due to non-commercial or restrictive service/MAU terms.

---

## 1. Modular Prompt Template (Anatomy of a 3D-Ready Prompt)

Use this **8-module blueprint** in order. Every slot maps directly to a downstream node in the `v2.0` graphs.

```text
[1. VIEW & CAMERA PROJECTION] of [2. SUBJECT, COUNT & PROPORTIONS].
[3. POSE, GROUNDING & SILHOUETTE GEOMETRY].
[4. MATERIAL & PBR SURFACE CUES (+ OPTIONAL EMISSIVE ACCENT)].
[5. STYLE & ART DIRECTION].
[6. FRAMING, MARGINS & BACKGROUND ISOLATION].
[7. LIGHTING & SHADOW SUPPRESSION].

Shared Negative Prompt (Node 10, Base 4B CFG 4.0):
[8. NEGATIVE / AVOIDANCE GUARDRAILS]
```

---

### Module 1: View & Camera Projection
* **Copy-paste phrasing:**
  * For `Direct3DV3_GameReady_v2`: `Straight-on orthographic front view of...`
  * For `Trellis2_GameReady_v2`: `Eye-level front three-quarter studio view, 50mm lens, slight 20-degree angle showing front and side depth of...`
* **What it does:** Locks the camera projection (orthographic vs. distortion-free 50mm perspective) and yaw/pitch orientation in the first tokens.
* **Why it is critical for this pipeline:**
  * In `Direct3DV3_GameReady_v2`, `VecShapeImageToMesh` builds the coarse mesh **from the front view alone**, and `CreateCameraOrbit` projects all 4 views back onto the mesh using **orthographic cameras**. `BP3D_OrthoViewAlign` (D6 Mesh-Fit) aligns each view to the mesh's orthographic bounding box.
  * In `Trellis2_GameReady_v2`, `MoGeInference` → `MoGeGeometryToFOV` estimates horizontal FoV for `Pixal3DConditioning`, while `TRELLIS.2` expects a clean hero angle without lens warping.
* **What goes wrong if omitted or phrased poorly:** A slight 3/4 drift in `Direct3DV3_GameReady_v2`'s front view causes `Left`, `Back`, and `Right` `ReferenceLatent` passes to rotate off-axis (e.g., 70° instead of 90°), misaligning `Direct3DV3Conditioning` and smearing textures during `BakeTextureFromViews` (`blend_exponent=8.0`). Wide-angle perspective in `Trellis2_GameReady_v2` inflates or warps `MoGe-2` depth.

### Module 2: Subject, Count & Proportions
* **Copy-paste phrasing:** `one full-body stylized bronze-and-leather adventurer` / `one single compact sci-fi pulse carbine` / `one squat oak-and-iron apothecary workbench`
* **What it does:** Explicitly enforces **singular count (`one`)** and establishes macro proportions and anchor features visible from all angles.
* **Why it is critical for this pipeline:**
  * `BiRefNet` + `BP3D_MaskCleanup` expects a single connected foreground silhouette; `VecShape` and `TRELLIS.2` reconstruct one watertight object centered at origin before `BP3D_AssetPacker` normalizes `X/Z` to `(0, 0)`.
  * In `Direct3DV3_GameReady_v2`, any asymmetric or tiny detail omitted from `Front prompt` leaves `Left`/`Back`/`Right` guessing.
* **What goes wrong if omitted or phrased poorly:** `FLUX.2 Klein` may generate a pair of boots, a character holding a floating companion, or a weapon rack with multiple props—causing `BiRefNet` to merge them into one broken mesh or `DecimateMesh` (`25,000` tris) to waste polygons on stray fragments.

### Module 3: Pose, Grounding & Silhouette Geometry
* **Copy-paste phrasing:**
  * Characters: `Neutral A-pose, arms angled slightly away from the torso, feet apart and planted flat, hands empty, no cape, weapon, or loose straps.`
  * Props/Furniture: `Sturdy solid construction, chunky beveled edges, flat level base, no floating parts, thin wires, or delicate chains.`
* **What it does:** Separates limbs/sub-parts cleanly, establishes a flat ground contact plane, and enforces thick, manifold-friendly silhouette features.
* **Why it is critical for this pipeline:**
  * `BP3D_MaskCleanup` runs `erode_px=2` at `1024×1024` to strip white halos—features thinner than ~4–6 px get eaten away.
  * `BakeNormalMapFromMesh` (`cage_distance=0.05`) and `BakeAmbientOcclusion` (`max_distance=0.5`) cast rays between high-poly and decimated low-poly meshes: arms pressed against hips or capes overlapping legs cause ray-hit bleeding and fused geometry.
  * `BP3D_AssetPacker` snaps the mesh bottom to `Y = 0.0`—a flat, planted stance or level base guarantees clean engine placement.
* **What goes wrong if omitted or phrased poorly:** Dynamic action poses fuse arms to the torso in `VecShape`/`Direct3D-V3`; thin straps vanish under `erode_px=2`; tilted bases float awkwardly when `BP3D_AssetPacker` snaps `Y = 0`.

### Module 4: Material & PBR Surface Cues (+ Optional Emissive Accent)
* **Copy-paste phrasing:** `matte forest-green dyed leather, worn dark brown boots, tarnished bronze buckles, and one small glowing cyan chest gem`
* **What it does:** Names explicit **base colors + roughness/material classes** (matte leather, raw wood, brushed steel, tarnished bronze) and isolates any **saturated glowing accent** on a solid dark/neutral backing.
* **Why it is critical for this pipeline:**
  * `BP3D_PBRCalibrator` uses `dielectric_sat_threshold=0.28` and `protect_gold_hue=True` (30°–60° orange-yellow band for gold/brass/bronze/copper):
    * **Neutral metals** (steel, iron, silver, gunmetal) stay metallic (`metal_roughness` `0.26–0.56` in Direct3D-V3, `0.20–0.55` in TRELLIS.2).
    * **Warm metals** (gold, brass, bronze, copper) are protected from dielectric suppression.
    * **Saturated non-gold dielectrics** (green cloth, blue leather, red paint) are pushed toward `0.0` metallic (`cloth_roughness` `0.70–0.92`).
  * `BP3D_EmissionExtractor` extracts pixels inside the mask with **both** high brightness (`V > 0.72` in Direct3D-V3, `V > 0.78` in TRELLIS.2) **and** high saturation (`S > 0.45–0.50`). Neutral white speculars are rejected.
* **What goes wrong if omitted or phrased poorly:** Prompting *"mirror chrome"* or *"glossy wet finish"* bakes bright environment reflections into `BaseColor.png` and confuses `Marigold IID`. Prompting *"neon purple anodized metal"* triggers `dielectric_sat_threshold=0.28` and suppresses metallic to `0`. Prompting *"white glowing core"* fails the saturation check in `BP3D_EmissionExtractor` and outputs a black `Emission.png`.

### Module 5: Style & Art Direction
* **Copy-paste phrasing:** `clean stylized 3D game asset` / `realistic PBR game-ready prop asset, crisp surface micro-detail`
* **What it does:** Sets the surface detail density and color-block discipline without invoking painterly 2D illustration artifacts.
* **Why it is critical for this pipeline:**
  * `Direct3D-V3` (`512 → 1024`) sculpts real geometric relief onto `VecShape`'s coarse mesh; `TRELLIS.2` (`1024` O-Voxel) bakes 2K `BakeTextureFromVoxel` maps.
  * `BP3D_FrequencyDelight` (`blur_radius=12.0`, `low_freq_blend=0.35`) keeps **100% of high-frequency texture detail** from the raw image while lifting only low-frequency shading.
* **What goes wrong if omitted or phrased poorly:** Terms like *"oil painting"*, *"watercolor"*, or *"hand-painted concept sketch"* bake directional brush strokes and fake painted highlights into high-frequency `BaseColor.png` where `BP3D_FrequencyDelight` cannot remove them.

### Module 6: Framing, Margins & Background Isolation
* **Copy-paste phrasing:** `entire object visible from top to bottom, centered with generous even margins, isolated on a plain solid white studio background`
* **What it does:** Guarantees zero edge cropping, balanced padding, and a uniform neutral-white backdrop (`RGB >= 0.92`, `saturation <= 0.15`).
* **Why it is critical for this pipeline:**
  * `BiRefNet v1` segments cleanly against uniform white; `BP3D_MaskCleanup` (`strip_enclosed_white=True`, `white_threshold=0.92`) samples border-connected studio white to strip trapped background pockets between legs or under arms.
  * In `Trellis2_GameReady_v2`, `ImageCropToMask` (`1024×1024`, padding `1.1`) crops tightly around the mask—any cropped limb or weapon tip in the source image is permanently missing from the 3D mesh.
  * In `Direct3DV3_GameReady_v2`, `BP3D_OrthoViewAlign` rescales by mask bounding box height—if the front view touches the canvas edge, `Left`/`Back`/`Right` views may clip.
* **What goes wrong if omitted or phrased poorly:** Gradient gray backdrops, studio floors, or pedestals fool `BiRefNet` and `BP3D_MaskCleanup`, leaving jagged floor geometry attached to the asset's feet and ruining `BP3D_AssetPacker`'s `Y = 0` ground snap.

### Module 7: Lighting & Shadow Suppression
* **Copy-paste phrasing:** `flat even shadowless studio lighting, diffuse illumination, no cast shadows, no harsh specular glare`
* **What it does:** Forces the image generator toward an unlit/albedo-like diffuse illumination state.
* **Why it is critical for this pipeline:**
  * `BP3D_FrequencyDelight` (`blur_radius=12.0`, `low_freq_blend=0.35`) only lifts *broad, low-frequency* shading from `Marigold IID`. **Sharp cast shadows, strong rim lights, and tight specular hotspots are high-frequency features—100% of them pass straight into `BaseColor.png`.**
  * In `Trellis2_GameReady_v2`, there is no Marigold delighting pass—`TRELLIS.2` infers PBR directly from the single image, so baked shadows become dark smudges on the O-Voxel albedo.
* **What goes wrong if omitted or phrased poorly:** Dramatic top-down or side lighting bakes permanent black shadows under chins, belts, and weapon receivers, fighting against your real-time engine lights and `BakeAmbientOcclusion`.

### Module 8: Negative / Avoidance Guardrails
* **Copy-paste phrasing (`Shared negative prompt`, Node 10):**
  `multiple subjects, cropped limbs, duplicate figures, perspective, cast shadow, scenery, text, skewed pose`
* **What it does:** Acts as a structural safety net on `FLUX.2 Klein Base 4B` (`CFG 4.0`), reinforcing the positive prompt's framing and lighting rules.
* **Why it is critical for this pipeline:** Keep the negative prompt **short, literal, and structural**. Because `FLUX.2 Klein Base 4B` uses Qwen3-4B, stuffing 40 quality tags into the negative box adds noise and can cause color/contrast drift at `CFG 4.0`.
* **What goes wrong if omitted or phrased poorly:** Leaving the negative prompt empty on `Base 4B` increases the odds of subtle floor shadows, perspective convergence on tall characters, or stray floating text/labels on turnaround-style prompts.

---

## 2. Workflow-Specific Prompt Patterns & Trade-Offs

### 2.1 `Direct3DV3_GameReady_v2` (FLUX.2 Klein Base 4B 4-View Turnaround)

**How the graph works:** You do **not** prompt a 2×2 grid sheet. Instead, Node 11 (`Front prompt`) generates one `1024×1024` front view. Node 16 (`Encode front reference`) encodes that image into a latent and feeds it via `ReferenceLatent` into three separate `1024×1024` camera-rotation passes:
* **Left (Node 18):** `"Turn only the camera 90 degrees to the subject's left side, facing its exact profile. Preserve design, proportions, pose, scale, materials and background."`
* **Back (Node 24):** `"Turn only the camera 180 degrees to the subject's straight-on back. Preserve design, proportions, pose, scale, materials and background."`
* **Right (Node 30):** `"Turn only the camera 90 degrees to the subject's right side, facing its exact profile. Preserve design, proportions, pose, scale, materials and background."`

**Exact Rules for Scale-Locked, Drift-Free 4-View Turnarounds:**
1. **Edit `Front prompt` only (most runs):** Leave `Left`, `Back`, and `Right` prompts untouched so the `ReferenceLatent` rotation instruction stays pure.
2. **Optional `Back prompt` anchor:** Only append a short clause to `Back prompt` if the back needs a specific feature not visible from the front (e.g., `"...background. Show a plain brown leather backpack centered on the back."`). Never contradict the silhouette established in the front view.
3. **Avoid view-occluding props:** Capes, wide shields, shoulder-mounted weapons, and long flowing hair look completely different from the side/back and cause `Direct3DV3Conditioning` to hallucinate floating shells.
4. **Roll `Front seed` (Node 12) before running 3D:** Mute or bypass Group 2–5 (or inspect the 4 decoded views first) if you are iterating on a new design—if the front view has cropped feet or a twisted torso, all 3 rotated views inherit that flaw.
5. **White subjects:** `BP3D_MaskCleanup` (`white_threshold=0.92`) automatically skips interior white-stripping if >60% of the mask is white, but white armor edges still blend into a white backdrop in `BiRefNet`. For pale/white armor, specify a **light-gray or off-white hex tint** (e.g., `#D8DCE2` pale steel or `#EAE6DF` bone ivory) so `BP3D_MaskCleanup` separates the subject cleanly.

---

### 2.2 `Trellis2_GameReady_v2` (Single Hero-View Input Image)

**How the graph works:** You load a single PNG/JPG into `LoadImage` (Node 122). `BiRefNet v1` + `BP3D_MaskCleanup` (`True, 0.92, 2`) segments it, `ImageCropToMask` (`1024×1024`, padding `1.1`) frames it, `MoGe-2` (`resolution_level=9`) estimates horizontal FoV, and the `Engine Switch` (Node 316) chooses **`TRELLIS.2`** (`True`, 360° O-Voxel PBR) or **`Pixal3D`** (`False`, front pixel-aligned).

**Optimal Camera & Framing Rules:**
* **For `TRELLIS.2` (`Engine Switch = True`, default):** Prompt a **front three-quarter hero view (15°–30° yaw, neutral 5°–12° eye-level pitch)**. Unlike `Direct3D-V3`, `TRELLIS.2` gets only *one* image—a slight 3/4 turn exposes side depth, thickness, and bevels so the O-Voxel stage doesn't guess a flat pancake.
* **For `Pixal3D` (`Engine Switch = False`):** Prompt a **straight-on front or gentle 10°–15° view** so `Pixal3DConditioning` locks onto front-facing pixel detail without heavy occlusion.
* **Focal length for `MoGe-2`:** Always specify a **50mm–85mm studio lens** (natural ~30°–47° FoV). Never prompt `24mm`, `wide-angle`, `fisheye`, or `dramatic low angle`—curved perspective lines cause `MoGe-2` to overestimate FoV and warp the mesh.
* **Why `Trellis2_GameReady_v2` handles complexity better:** Because `BakeTextureFromVoxel` bakes directly from 3D O-Voxels rather than 4-view projection (`BakeTextureFromViews`), it handles **asymmetric props, overhangs, recessed handles, and angled weapons** with zero projection blind spots.

---

### 2.3 Style & Asset-Class Prompting Matrix

| Dimension | Best Prompting Strategy | Pipeline Interaction |
| :--- | :--- | :--- |
| **PBR Realistic** | Name physical materials + wear state (`brushed gunmetal, matte olive polymer, scuffed rubber grip, fine grain`). Keep micro-contrast clean without baked directional shadows. | `BP3D_FrequencyDelight` (`blur_radius=12.0`) keeps crisp micro-grain; `BP3D_PBRCalibrator` maps neutral metals to `0.26–0.56` roughness and dielectrics to `0.70–0.92`. |
| **Stylized / Hand-Painted** | Use clean color-blocking, chunky silhouettes, and subtle gradients (`stylized hand-sculpted game asset, clean color blocks, smooth matte surfaces, bold bevels`). Avoid *"painterly brush strokes"* or *"painted highlights"*. | Prevents fake painted rim-light from baking into `BaseColor.png` while giving `Direct3D-V3` / `TRELLIS.2` strong readable forms at `25,000` tris. |
| **Hard-Surface** | Emphasize **beveled edges, recessed panel seams, solid thickness, and sturdy joints** (`chamfered armor plates, recessed seams, thick structural struts`). | `BakeNormalMapFromMesh` (`cage_distance=0.05`) captures crisp bevels; `DecimateMesh` (`midpoint`) preserves sharp silhouettes cleanly. |
| **Organic / Character** | Enforce **neutral A-pose** (or T-pose for wide-shouldered rigs), **empty hands, separated fingers/legs, short/sculpted hair, no loose capes/straps**. | Prevents `erode_px=2` from eating thin strands, avoids `BakeNormalMapFromMesh` ray-bleed between limbs, and keeps `BP3D_OrthoViewAlign` centered. |

---

## 3. Proven Ready-to-Use Templates + Worked Examples

### Category 1: Hard-Surface Weapon / Sci-Fi Prop

**Fill-in-the-Blank Template (`Trellis2_GameReady_v2` Hero View):**
> `Eye-level front three-quarter studio view, 50mm lens, slight 20-degree angle of one [COMPACT SCI-FI PROP/WEAPON] with [CHUNKY HARD-SURFACE SILHOUETTE FEATURES], [NEUTRAL METAL + MATTE POLYMER MATERIALS], and [OPTIONAL SMALL SATURATED EMISSIVE CORE]. Realistic PBR game asset, sturdy thick geometry with clean beveled seams. Entire object centered with generous margins on a plain solid white background. Flat even shadowless studio lighting, no cast shadows, no glare.`

**Worked Example — `Direct3DV3_GameReady_v2` (`Front prompt`, Node 11):**
> `Straight-on orthographic front view of one compact industrial plasma cutter tool standing upright on a flat base, built with matte charcoal polymer housing, brushed gunmetal steel plates, tarnished brass fittings, and one small glowing cyan power core. Stylized PBR game prop with chunky beveled edges and solid thickness, no thin wires. Entire object centered with generous margins on a plain white background, flat neutral studio lighting, no cast shadows, no perspective distortion.`

**Worked Example — `Trellis2_GameReady_v2` (Hero PNG Prompt):**
> `Eye-level front three-quarter studio view, 50mm lens, slight 25-degree angle of one compact sci-fi pulse carbine resting horizontally, featuring a matte slate-gray polymer receiver, brushed dark steel barrel shroud, rubberized grip, and one small glowing amber charge indicator. Realistic PBR game weapon asset, crisp panel seams and beveled edges, no sling or loose cables. Entire weapon centered with generous margins on a plain solid white background, flat diffuse studio lighting, no cast shadows, no specular hotspots.`

* **Pipeline Tips:** Set `DecimateMesh` to `8,000–15,000` tris for props/weapons; set `BP3D_AssetPacker` `target_height_meters` to `0.35–0.85` (or `0.0` to keep unit scale). Keep `BP3D_MaskCleanup` `erode_px=1` if the barrel/muzzle is slender.

---

### Category 2: Fantasy / Stylized Game Prop

**Fill-in-the-Blank Template (`Direct3DV3_GameReady_v2` Front Prompt):**
> `Straight-on orthographic front view of one [FANTASY PROP] featuring [BOLD SCULPTED DETAILS], made of [WOOD / STONE / BRONZE / IRON MATERIALS] and [OPTIONAL GLOWING RUNE]. Stylized 3D game asset with chunky proportions and clean color blocks, no floating fragments. Entire object centered with generous margins on a plain white background, flat neutral studio lighting, no cast shadows, no perspective distortion.`

**Worked Example — `Direct3DV3_GameReady_v2` (`Front prompt`, Node 11):**
> `Straight-on orthographic front view of one upright stylized ironbound alchemist relic chest with a flat base, crafted from dark weathered oak planks, thick hammered bronze corner brackets, a heavy iron clasp, and one small glowing emerald rune lock. Stylized 3D game asset with bold sculpted bevels and matte surface finish. Entire chest centered with generous margins on a plain white background, flat neutral studio lighting, no cast shadows, no perspective distortion.`

**Worked Example — `Trellis2_GameReady_v2` (Hero PNG Prompt):**
> `Eye-level front three-quarter studio view, 50mm lens, slight 20-degree angle of one stylized dwarven battle axe standing upright, featuring a thick forged iron blade with chiseled bevels, tarnished bronze collar, wrapped brown leather grip, and one small glowing cyan rune etched on the blade. Stylized 3D game prop, chunky silhouette, no tassels or chains. Entire axe centered with generous margins on a plain solid white background, flat even studio lighting, no cast shadows.`

* **Pipeline Tips:** Because bronze/brass falls inside `BP3D_PBRCalibrator`'s `30°–60°` `protect_gold_hue` window, bronze brackets stay metallic while dark oak and leather are cleanly suppressed to dielectric roughness (`0.70–0.92`).

---

### Category 3: Architecture / Environment Furniture Asset

**Fill-in-the-Blank Template:**
> `[ORTHOGRAPHIC FRONT VIEW / 50MM 3/4 STUDIO VIEW] of one [FURNITURE / ARCHITECTURE PIECE] with [SYMMETRIC OR CLEAR STRUCTURAL LEGS/PLINTH], constructed from [MATTE WOOD / CARVED STONE / WROUGHT IRON], with a flat level base and chunky sturdy geometry. [STYLIZED / REALISTIC] 3D environment game asset, no clutter on top. Entire object centered with generous margins on a plain solid white background, flat diffuse studio lighting, no cast shadows.`

**Worked Example — `Direct3DV3_GameReady_v2` (`Front prompt`, Node 11):**
> `Straight-on orthographic front view of one carved granite wayshrine pedestal with a wide flat base, stepped stone plinth, recessed bronze trim band, and one small glowing amber crystal set into the upper niche. Stylized 3D environment game asset with crisp chiseled edges and matte weathered stone texture. Entire structure centered with generous margins on a plain white background, flat neutral studio lighting, no cast shadows, no perspective distortion.`

**Worked Example — `Trellis2_GameReady_v2` (Hero PNG Prompt):**
> `Eye-level front three-quarter studio view, 50mm lens, slight 25-degree angle of one medieval oak-and-wrought-iron apothecary workbench with four sturdy square legs, one lower shelf, and two simple brass-handled drawers, empty clean tabletop with no loose bottles. Realistic PBR game environment asset, matte wood grain and dark forged iron. Entire workbench centered with generous margins on a plain solid white background, flat shadowless studio lighting, no floor shadows.`

* **Pipeline Tips:** For hard-surface furniture in `Direct3DV3_GameReady_v2` or `Trellis2_GameReady_v2`, you can switch `DecimateMesh` `placement_mode` to `'qem'` and budget `5,000–12,000` tris. Set `BP3D_AssetPacker` `target_height_meters` to match real scale (e.g., `0.90` for a workbench, `1.50` for a wayshrine).

---

### Category 4: Character / Creature in A-Pose or T-Pose

**Fill-in-the-Blank Template (`Direct3DV3_GameReady_v2` Front Prompt):**
> `Straight-on orthographic front view of one full-body [STYLIZED / REALISTIC] [CHARACTER / CREATURE] with [HEAD / FACE / SKIN DETAILS], wearing [FITTED OUTFIT & MATERIALS + OPTIONAL SMALL EMISSIVE ACCENT]. Neutral A-pose, arms angled slightly away from the torso, feet apart and planted flat, hands empty, no cape, weapon, or loose straps. Entire figure visible from head to toe, centered with generous margins on a plain white background, flat neutral studio lighting, no cast shadows, no perspective distortion.`

**Worked Example — `Direct3DV3_GameReady_v2` (`Front prompt`, Node 11):**
> `Straight-on orthographic front view of one full-body stylized frontier mechanist wearing fitted olive-gray canvas coveralls (#4F5D52), dark brown leather tool belt and boots, tarnished brass shoulder pads, and a small glowing cyan visor lens. Neutral A-pose, arms angled away from the torso, feet apart, hands empty, short sculpted hair, no cape or dangling tools. Entire figure visible from head to toe, centered with generous margins on a plain white background, flat neutral studio lighting, no cast shadows, no perspective distortion.`

**Worked Example — `Trellis2_GameReady_v2` (Hero PNG Prompt):**
> `Eye-level straight-on front studio view, 50mm lens, of one full-body stylized stone-and-moss forest golem with broad rounded shoulders, carved slate torso plates, matte emerald moss patches, and two small glowing amber eyes. Neutral A-pose with arms clearly separated from the body and feet planted apart on a level plane. Entire creature visible from head to toe with generous margins on a plain solid white background, flat even studio lighting, no cast shadows.`

* **Pipeline Tips:** Keep `DecimateMesh` at `20,000–35,000` tris for hero characters and `BP3D_AssetPacker` `target_height_meters` at `1.80`. Use the `Shared negative prompt` default in Node 10 (`multiple subjects, cropped limbs, duplicate figures, perspective, cast shadow, scenery, text, skewed pose`).

---

### Before & After Breakdowns ("Naive Prompt vs. 3D-Optimized Prompt")

#### Breakdown 1: Character for `Direct3DV3_GameReady_v2`

* **Naive 2D Prompt:**
  > `A badass dark elf assassin in a dynamic crouching pose, holding twin daggers, flowing black cloak, dramatic moonlight with strong blue rim lighting, dark misty dungeon background, cinematic bokeh, 8k, masterpiece, ultra detailed.`
* **3D-Optimized Prompt (`Front prompt`, Node 11):**
  > `Straight-on orthographic front view of one full-body stylized dark elf ranger with dusky violet skin, pointed ears, short silver hair, fitted forest-green leather armor, brown boots, and simple bronze buckles. Neutral A-pose, arms angled slightly away from the torso, feet apart, hands empty, no daggers, cloak, or loose straps. Show the entire figure from head to toe, centered with generous margins on a plain white background, flat neutral studio lighting, no cast shadows, no perspective distortion.`

| What Changed | Why It Rescues the Pipeline |
| :--- | :--- |
| Added `Straight-on orthographic front view` | Aligns `VecShape` coarse mesh and `CreateCameraOrbit` orthographic projection so `Left`/`Back`/`Right` `ReferenceLatent` passes stay scale-locked. |
| `dynamic crouching pose` + `twin daggers` + `flowing cloak` → `Neutral A-pose, hands empty, no cloak` | Prevents limbs and cloak from fusing in `Direct3D-V3` and eliminates `BakeNormalMapFromMesh` (`cage_distance=0.05`) ray bleeding. |
| `dramatic moonlight, blue rim lighting` → `flat neutral studio lighting, no cast shadows` | Stops `BP3D_FrequencyDelight` (`blur_radius=12.0`) from baking high-frequency blue rim streaks and harsh shadows into `BaseColor.png`. |
| `dark misty dungeon, cinematic bokeh` → `plain white background` + `generous margins` | Gives `BiRefNet` and `BP3D_MaskCleanup` (`white_threshold=0.92`) a clean studio backdrop with zero cropped boots. |
| Removed `8k, masterpiece, ultra detailed` | Eliminates SDXL tag spam so `Qwen3-4B` focuses on structural prose. |

#### Breakdown 2: Sci-Fi Prop for `Trellis2_GameReady_v2`

* **Naive 2D Prompt:**
  > `Close-up wide-angle 24mm shot of a shiny chrome sci-fi drone hovering over a wet reflective floor, glowing white neon thrusters with lens flare, cinematic cyberpunk lighting.`
* **3D-Optimized Prompt (Hero PNG for `TRELLIS.2`):**
  > `Eye-level front three-quarter studio view, 50mm lens, slight 20-degree angle of one compact sci-fi recon drone with matte slate-gray armor panels, brushed gunmetal titanium struts, and two small glowing cyan sensor lenses. Realistic PBR game prop, sturdy thick fins, no thin antennas. Entire drone centered with generous margins on a plain solid white background, flat diffuse studio lighting, no floor reflections, no lens flare.`

| What Changed | Why It Rescues the Pipeline |
| :--- | :--- |
| `Close-up wide-angle 24mm` → `50mm lens, slight 20-degree angle, entire drone centered` | Prevents cropped wings in `ImageCropToMask` and stops `MoGe-2` from warping depth due to wide-angle barrel distortion. |
| `shiny chrome` + `wet reflective floor` → `matte slate-gray + brushed gunmetal` + `plain white background` | Avoids mirror environment reflections baking into `BakeTextureFromVoxel` and removes floor reflections that trap `BiRefNet`. |
| `glowing white neon` + `lens flare` → `small glowing cyan sensor lenses, no lens flare` | `BP3D_EmissionExtractor` (`V > 0.78, S > 0.50`) rejects neutral white glow; saturated cyan extracts cleanly without lens-flare halo artifacts. |

---

## 4. 3D Prompting Anti-Patterns ("2D Traps") Cheat Sheet

| 2D Trap Phrase | What Breaks in This Pipeline (Exact Node) | 3D-Safe Replacement Phrase |
| :--- | :--- | :--- |
| `dramatic lighting`, `chiaroscuro`, `strong rim light`, `moody shadows` | High-frequency shadows and rim highlights survive `BP3D_FrequencyDelight` (`blur_radius=12.0`) and bake permanently into `BaseColor.png`. | `flat neutral studio lighting, even diffuse illumination, no cast shadows` |
| `cinematic depth of field`, `bokeh`, `shallow focus`, `motion blur` | Soft edges confuse `BiRefNet` segmentation and `BP3D_MaskCleanup` (`erode_px=2`), causing ragged mesh silhouettes. | `sharp focus front to back, crisp edge definition` |
| `glowing bloom`, `lens flare`, `god rays`, `neon light spill` | Light spill bleeds onto adjacent surfaces in `BaseColor.png` and inflates `BP3D_EmissionExtractor` masks past the emitter. | `one small crisp glowing [color] accent, no bloom, no lens flare` |
| `glossy floor reflection`, `wet turntable`, `mirror chrome` | Floor reflections get segmented as geometry by `BiRefNet`; mirror chrome bakes fake room reflections into O-Voxel / Marigold albedo. | `brushed metal, satin finish, plain solid white background` |
| `cropped close-up`, `dynamic tilted Dutch angle` | `ImageCropToMask` and `BP3D_OrthoViewAlign` cannot reconstruct missing limbs/tips; tilted angles break `BP3D_AssetPacker` `Y=0` ground snap. | `entire object visible from top to bottom, centered with generous margins, level upright` |
| `busy environment`, `scenic backdrop`, `diorama base`, `gradient sweep` | `BiRefNet` and `BP3D_MaskCleanup` (`strip_enclosed_white=True`) attach scenery/pedestals to the mesh or leave gray border halos. | `isolated on a plain solid white studio background` |
| `thin wires`, `hair wisps`, `delicate chains`, `translucent glass/smoke` | `BP3D_MaskCleanup` (`erode_px=2`) erases sub-4px strands; `Direct3D-V3` and `TRELLIS.2` require opaque solid surfaces. | `sturdy solid geometry, short sculpted hair, opaque matte/satin materials` |
| `pure white (#FFFFFF) matte armor` | Blends into the `#FFFFFF` backdrop in `BiRefNet` and risks clipping at `white_threshold=0.92`. | `light cool-gray steel (#D8DCE2)` or `warm bone ivory (#EAE6DF)` |
| `24mm wide-angle`, `fisheye`, `extreme low/high angle` | Distorts `MoGe-2` (`MoGeGeometryToFOV`) depth estimation and breaks orthographic alignment in `Direct3D-V3`. | `50mm lens, eye-level` (or `orthographic camera` for 4-view) |
| `crossed arms`, `held weapons across chest`, `flowing cape` | Fuses limbs/props in `VecShape` and causes ray-hit bleeding in `BakeNormalMapFromMesh` (`cage_distance=0.05`). | `neutral A-pose, arms clear of torso, hands empty, no cape` |
| `neon purple/blue anodized metal` | `BP3D_PBRCalibrator` (`dielectric_sat_threshold=0.28`) suppresses saturated non-gold colors toward `0.0` metallic. | `brushed gunmetal, dark steel, tarnished bronze, or brass` |
| `masterpiece, 8k, trending on artstation, unreal engine 5` | Dilutes `Qwen3-4B` natural-language attention and triggers 2D illustration lighting/post-processing bias. | Omit entirely; write clear 30–80 word descriptive prose. |

---

## 5. Copy-Paste Quick-Reference Worksheet

### A. `Direct3DV3_GameReady_v2` (Paste into Node 11 `Front prompt`)

```text
Straight-on orthographic front view of one [full-body / upright] [STYLE: stylized / realistic] [SUBJECT] with [KEY MACRO SHAPES & SYMMETRIC DETAILS], made of [PRIMARY MATTE/DIELECTRIC MATERIAL], [SECONDARY METAL: steel/iron/bronze/brass], and [OPTIONAL: one small glowing <SATURATED COLOR> accent]. [POSE/CONSTRUCTION: Neutral A-pose, arms away from torso, feet apart, hands empty / Sturdy solid shape with beveled edges, no thin wires or loose straps]. Entire [figure/object] visible with generous margins, centered on a plain white background. Flat neutral studio lighting, no cast shadows, no perspective distortion.
```

**`Shared negative prompt` (Node 10 — keep as-is):**
```text
multiple subjects, cropped limbs, duplicate figures, perspective, cast shadow, scenery, text, skewed pose
```

**Optional `Back prompt` (Node 24) suffix if the back has a specific feature:**
```text
Turn only the camera 180 degrees to the subject's straight-on back. Preserve design, proportions, pose, scale, materials and background. Show [1 SIMPLE CENTERED BACK FEATURE].
```

---

### B. `Trellis2_GameReady_v2` (Hero Single-View Prompt for FLUX.2 Klein Base 4B)

```text
Eye-level front three-quarter studio view, 50mm lens, slight 20-degree angle of one [SUBJECT] with [CHUNKY SILHOUETTE & KEY DETAILS], crafted from [MATTE/SATIN DIELECTRIC + METAL MATERIALS] and [OPTIONAL: one small glowing <SATURATED COLOR> accent]. [Stylized / Realistic] PBR 3D game asset, crisp beveled edges and clean surface detail, no thin wires or translucent parts. Entire object centered with generous margins on a plain solid white studio background. Flat even shadowless studio lighting, no cast shadows, no specular glare.
```

---

### C. 10-Second Pre-Flight Checklist

1. **Singular subject?** (`one` — no pairs, bases, or floating companions)
2. **Camera right?** (`orthographic front` for `Direct3DV3_v2`; `50mm 20° 3/4` for `TRELLIS.2`; `eye-level front` for `Pixal3D`)
3. **Full silhouette inside frame?** (generous margins, head-to-toe / tip-to-tip)
4. **Solid white studio background?** (no gradients, floors, pedestals, or scenery)
5. **No pure `#FFFFFF` subject?** (use `#D8DCE2` or `#EAE6DF` for light parts)
6. **Flat shadowless lighting?** (no rim light, no cast shadows, no bloom/glare)
7. **Thick, separated geometry?** (A-pose, empty hands, no capes, no sub-4px wires)
8. **Saturated emitter?** (cyan/amber/emerald/red if using `BP3D_EmissionExtractor`, never white)
