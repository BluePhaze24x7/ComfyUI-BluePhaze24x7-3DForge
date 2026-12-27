import io
import json
import os
import struct
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ._utils import normalize_image, resize_bhwc


def _extract_mesh_arrays(mesh):
    """Extract (vertices [N,3], faces [M,3], uvs [N,2]|None, normals [N,3]|None, tangents [N,4]|None)."""
    verts = getattr(mesh, "vertices", None)
    faces = getattr(mesh, "faces", None)
    if verts is None or faces is None:
        raise ValueError("BP3D_AssetPacker: input MESH has no vertices or faces.")

    v_cnt = getattr(mesh, "vertex_counts", None)
    f_cnt = getattr(mesh, "face_counts", None)

    if torch.is_tensor(verts):
        v = verts[0] if verts.ndim == 3 else verts
        if v_cnt is not None:
            v = v[: int(v_cnt[0].item())]
        v_np = v.detach().cpu().numpy().astype(np.float32)
    else:
        v_np = np.asarray(verts, dtype=np.float32)
        if v_np.ndim == 3:
            v_np = v_np[0]

    if torch.is_tensor(faces):
        f = faces[0] if faces.ndim == 3 else faces
        if f_cnt is not None:
            f = f[: int(f_cnt[0].item())]
        f_np = f.detach().cpu().numpy().astype(np.uint32)
    else:
        f_np = np.asarray(faces, dtype=np.uint32)
        if f_np.ndim == 3:
            f_np = f_np[0]

    if len(v_np) == 0 or len(f_np) == 0:
        raise ValueError("BP3D_AssetPacker: mesh has 0 vertices or 0 faces.")

    def _opt_attr(attr_name, width):
        t = getattr(mesh, attr_name, None)
        if t is None:
            return None
        if torch.is_tensor(t):
            a = t[0] if t.ndim == 3 else t
            a_np = a[: len(v_np)].detach().cpu().numpy().astype(np.float32)
        else:
            a_np = np.asarray(t, dtype=np.float32)
            if a_np.ndim == 3:
                a_np = a_np[0]
            a_np = a_np[: len(v_np)]
        if a_np.shape != (len(v_np), width):
            return None
        return a_np

    uv_np = _opt_attr("uvs", 2)
    n_np = _opt_attr("normals", 3)
    tan_np = _opt_attr("tangents", 4)
    return v_np, f_np, uv_np, n_np, tan_np


def _compute_vertex_normals(v_np, f_np):
    """Area-weighted smooth vertex normals fallback when mesh.normals is absent."""
    v0 = v_np[f_np[:, 0]]
    v1 = v_np[f_np[:, 1]]
    v2 = v_np[f_np[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(v_np, dtype=np.float32)
    np.add.at(vn, f_np[:, 0], fn)
    np.add.at(vn, f_np[:, 1], fn)
    np.add.at(vn, f_np[:, 2], fn)
    norms = np.linalg.norm(vn, axis=-1, keepdims=True)
    vn = np.where(norms > 1e-12, vn / np.maximum(norms, 1e-12), np.array([0.0, 1.0, 0.0], dtype=np.float32))
    return vn.astype(np.float32)


def _tensor_to_png_bytes(img_bhwc):
    arr = (img_bhwc[0].clamp(0.0, 1.0).detach().cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _resolve_output_path(filename_prefix):
    clean = str(filename_prefix).replace("\\", "/").strip("/") or "BluePhaze24x7/Asset"
    try:
        import folder_paths
        out_root = Path(folder_paths.get_output_directory())
    except Exception:
        out_root = Path.cwd() / "output"

    target = (out_root / clean).with_suffix(".glb")
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        return target

    stem = target.stem
    for idx in range(1, 10000):
        cand = target.with_name(f"{stem}_{idx:04d}.glb")
        if not cand.exists():
            return cand
    return target


def _align_4(n):
    return (n + 3) & ~3


def _build_glb_bytes(
    v_np,
    f_np,
    n_np,
    uv_np,
    tan_np,
    base_png,
    orm_png,
    normal_png,
    emissive_png,
    has_occlusion,
    emissive_strength,
):
    """Assemble a spec-compliant glTF 2.0 binary (.glb) with embedded PNG textures."""
    import pygltflib

    bin_buf = bytearray()
    buffer_views = []
    accessors = []

    def add_view(raw_bytes, target=None):
        pad = _align_4(len(bin_buf)) - len(bin_buf)
        if pad:
            bin_buf.extend(b"\x00" * pad)
        offset = len(bin_buf)
        bin_buf.extend(raw_bytes)
        bv = pygltflib.BufferView(buffer=0, byteOffset=offset, byteLength=len(raw_bytes), target=target)
        idx = len(buffer_views)
        buffer_views.append(bv)
        return idx

    def add_accessor(arr, comp_type, acc_type, target=None, with_minmax=False):
        raw = np.ascontiguousarray(arr).tobytes()
        bv_idx = add_view(raw, target=target)
        kwargs = dict(
            bufferView=bv_idx,
            byteOffset=0,
            componentType=comp_type,
            count=int(arr.shape[0]),
            type=acc_type,
        )
        if with_minmax:
            kwargs["min"] = [float(x) for x in arr.min(axis=0)]
            kwargs["max"] = [float(x) for x in arr.max(axis=0)]
        idx = len(accessors)
        accessors.append(pygltflib.Accessor(**kwargs))
        return idx

    pos_acc = add_accessor(v_np.astype(np.float32), pygltflib.FLOAT, pygltflib.VEC3, pygltflib.ARRAY_BUFFER, True)
    norm_acc = add_accessor(n_np.astype(np.float32), pygltflib.FLOAT, pygltflib.VEC3, pygltflib.ARRAY_BUFFER)
    attrs = pygltflib.Attributes(POSITION=pos_acc, NORMAL=norm_acc)
    if uv_np is not None:
        attrs.TEXCOORD_0 = add_accessor(uv_np.astype(np.float32), pygltflib.FLOAT, pygltflib.VEC2, pygltflib.ARRAY_BUFFER)
    if tan_np is not None:
        attrs.TANGENT = add_accessor(tan_np.astype(np.float32), pygltflib.FLOAT, pygltflib.VEC4, pygltflib.ARRAY_BUFFER)

    idx_acc = add_accessor(f_np.reshape(-1).astype(np.uint32), pygltflib.UNSIGNED_INT, pygltflib.SCALAR, pygltflib.ELEMENT_ARRAY_BUFFER)

    images = []
    textures = []
    samplers = [
        pygltflib.Sampler(
            magFilter=pygltflib.LINEAR,
            minFilter=pygltflib.LINEAR_MIPMAP_LINEAR,
            wrapS=pygltflib.REPEAT,
            wrapT=pygltflib.REPEAT,
        )
    ]

    def add_texture(png_bytes, name):
        bv_idx = add_view(png_bytes)
        img_idx = len(images)
        images.append(pygltflib.Image(bufferView=bv_idx, mimeType="image/png", name=name))
        tex_idx = len(textures)
        textures.append(pygltflib.Texture(sampler=0, source=img_idx, name=name))
        return pygltflib.TextureInfo(index=tex_idx)

    pbr = pygltflib.PbrMetallicRoughness(metallicFactor=1.0, roughnessFactor=1.0)
    if base_png is not None:
        pbr.baseColorTexture = add_texture(base_png, "BaseColor")
    if orm_png is not None:
        orm_info = add_texture(orm_png, "ORM")
        pbr.metallicRoughnessTexture = orm_info
    else:
        orm_info = None

    mat_kwargs = dict(name="BluePhaze24x7_PBR", pbrMetallicRoughness=pbr)
    if normal_png is not None:
        norm_tex = add_texture(normal_png, "Normal")
        mat_kwargs["normalTexture"] = pygltflib.NormalMaterialTexture(index=norm_tex.index, scale=1.0)
    if has_occlusion and orm_info is not None:
        mat_kwargs["occlusionTexture"] = pygltflib.OcclusionTextureInfo(index=orm_info.index, strength=1.0)

    extensions_used = []
    if emissive_png is not None:
        mat_kwargs["emissiveTexture"] = add_texture(emissive_png, "Emission")
        s = float(emissive_strength)
        clamped = min(max(s, 0.0), 1.0) if s <= 1.0 else 1.0
        mat_kwargs["emissiveFactor"] = [clamped, clamped, clamped]
        if s > 1.0:
            extensions_used.append("KHR_materials_emissive_strength")
            mat_kwargs["extensions"] = {"KHR_materials_emissive_strength": {"emissiveStrength": s}}

    # Final 4-byte padding on BIN chunk
    pad = _align_4(len(bin_buf)) - len(bin_buf)
    if pad:
        bin_buf.extend(b"\x00" * pad)

    gltf = pygltflib.GLTF2(
        asset=pygltflib.Asset(version="2.0", generator="ComfyUI-BluePhaze24x7-3DForge v2.0"),
        scene=0,
        scenes=[pygltflib.Scene(nodes=[0])],
        nodes=[pygltflib.Node(mesh=0, name="Asset")],
        meshes=[pygltflib.Mesh(primitives=[pygltflib.Primitive(attributes=attrs, indices=idx_acc, material=0)], name="AssetMesh")],
        materials=[pygltflib.Material(**mat_kwargs)],
        textures=textures,
        images=images,
        samplers=samplers,
        accessors=accessors,
        bufferViews=buffer_views,
        buffers=[pygltflib.Buffer(byteLength=len(bin_buf))],
        extensionsUsed=extensions_used,
    )
    gltf.set_binary_blob(bytes(bin_buf))
    return b"".join(gltf.save_to_bytes())


class BP3D_AssetPacker:
    """Pack a low-poly UV-mapped mesh and PBR maps into a game-ready GLB with Unity MaskMap and QC report."""

    CATEGORY = "BluePhaze24x7 3D/Export"
    RETURN_TYPES = ("STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("glb_path", "unity_mask_map", "qc_report")
    FUNCTION = "pack"
    OUTPUT_NODE = True
    DESCRIPTION = (
        "Packs a UV-mapped mesh and PBR maps (BaseColor, Metallic, Roughness, Normal, AO, Emission) into a "
        "single glTF 2.0 .glb file, normalizes ground pivot and real-world scale, emits a Unity URP/HDRP "
        "MaskMap (R=Metallic, G=AO, B=0, A=Smoothness), and generates an Asset Store QC report."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mesh": ("MESH",),
                "filename_prefix": (
                    "STRING",
                    {
                        "default": "BluePhaze24x7/GameReady_v2/Asset",
                        "tooltip": "Output path prefix under ComfyUI/output (writes <prefix>.glb).",
                    },
                ),
                "normal_convention": (
                    ["OpenGL (+Y, glTF/Unity)", "DirectX (-Y, Unreal)"],
                    {
                        "default": "OpenGL (+Y, glTF/Unity)",
                        "tooltip": "OpenGL (+Y) is the glTF 2.0 and Unity standard. Select DirectX (-Y) to invert the Normal green channel for Unreal Engine.",
                    },
                ),
                "normalize_transform": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Center X/Z at origin and snap mesh bottom to Y=0 (ground pivot) for clean game-engine placement.",
                    },
                ),
                "target_height_meters": (
                    "FLOAT",
                    {
                        "default": 1.80,
                        "min": 0.0,
                        "max": 100.0,
                        "step": 0.05,
                        "tooltip": "Target height in meters when normalize_transform is enabled (e.g. 1.80 for humanoid, 0.50 for prop; 0.0 preserves current scale).",
                    },
                ),
                "emissive_strength": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 10.0,
                        "step": 0.1,
                        "tooltip": "glTF emissiveFactor multiplier when an emission map contains glowing pixels (>1.0 adds KHR_materials_emissive_strength).",
                    },
                ),
            },
            "optional": {
                "base_color": ("IMAGE", {"tooltip": "sRGB BaseColor texture (falls back to mesh.texture if unset)."}),
                "metallic": ("IMAGE", {"tooltip": "Linear Metallic map (glTF ORM Blue channel; Unity MaskMap Red channel)."}),
                "roughness": ("IMAGE", {"tooltip": "Linear Roughness map (glTF ORM Green channel; inverted to Unity MaskMap Alpha)."}),
                "normal_map": ("IMAGE", {"tooltip": "Linear Tangent-Space Normal Map (auto-flips G if DirectX is selected)."}),
                "occlusion": ("IMAGE", {"tooltip": "Linear Ambient Occlusion map (glTF ORM Red channel; Unity MaskMap Green channel)."}),
                "emission": ("IMAGE", {"tooltip": "sRGB Emission map embedded in GLB (automatically omitted if completely black)."}),
            },
        }

    def pack(
        self,
        mesh,
        filename_prefix="BluePhaze24x7/GameReady_v2/Asset",
        normal_convention="OpenGL (+Y, glTF/Unity)",
        normalize_transform=True,
        target_height_meters=1.80,
        emissive_strength=1.0,
        base_color=None,
        metallic=None,
        roughness=None,
        normal_map=None,
        occlusion=None,
        emission=None,
    ):
        import trimesh

        v_np, f_np, uv_np, n_np, tan_np = _extract_mesh_arrays(mesh)
        if n_np is None:
            n_np = _compute_vertex_normals(v_np, f_np)

        if normalize_transform:
            vmin = v_np.min(axis=0)
            vmax = v_np.max(axis=0)
            cx = 0.5 * (vmin[0] + vmax[0])
            cz = 0.5 * (vmin[2] + vmax[2])
            v_np = v_np.copy()
            v_np[:, 0] -= cx
            v_np[:, 1] -= vmin[1]
            v_np[:, 2] -= cz
            height = float(vmax[1] - vmin[1])
            if float(target_height_meters) > 0.0 and height > 1e-6:
                scale = float(target_height_meters) / height
                v_np *= scale

        # Resolve textures from explicit inputs or mesh attributes
        if base_color is None and getattr(mesh, "texture", None) is not None:
            base_color = mesh.texture
        if normal_map is None and getattr(mesh, "normal_map", None) is not None:
            normal_map = mesh.normal_map
        mr_attr = getattr(mesh, "metallic_roughness", None)
        if mr_attr is not None:
            mr_norm = normalize_image(mr_attr)
            if occlusion is None and getattr(mesh, "occlusion_in_mr", False):
                occlusion = mr_norm[..., 0:1].expand(-1, -1, -1, 3)
            if roughness is None:
                roughness = mr_norm[..., 1:2].expand(-1, -1, -1, 3)
            if metallic is None:
                metallic = mr_norm[..., 2:3].expand(-1, -1, -1, 3)

        # Determine target PBR map size from provided maps
        map_candidates = [m for m in (base_color, metallic, roughness, normal_map, occlusion, emission) if m is not None]
        if map_candidates:
            ref_h = max(int(m.shape[1]) for m in map_candidates)
            ref_w = max(int(m.shape[2]) for m in map_candidates)
        else:
            ref_h, ref_w = 512, 512

        def _prep(img, default_val):
            if img is None:
                return torch.full((1, ref_h, ref_w, 3), float(default_val), dtype=torch.float32)
            t = normalize_image(img).cpu()
            return resize_bhwc(t, ref_h, ref_w).clamp(0.0, 1.0)

        bc_t = _prep(base_color, 0.8) if base_color is not None else None
        met_t = _prep(metallic, 0.0)
        rgh_t = _prep(roughness, 0.9)
        occ_t = _prep(occlusion, 1.0)

        # glTF ORM: R=AO, G=Roughness, B=Metallic
        has_any_orm = any(x is not None for x in (metallic, roughness, occlusion))
        orm_t = torch.cat([occ_t[..., 0:1], rgh_t[..., 0:1], met_t[..., 0:1]], dim=-1)
        # Unity URP/HDRP MaskMap: R=Metallic, G=AO, B=0, A=Smoothness (1 - Roughness)
        unity_mask_map = torch.cat(
            [
                met_t[..., 0:1],
                occ_t[..., 0:1],
                torch.zeros((1, ref_h, ref_w, 1), dtype=torch.float32),
                (1.0 - rgh_t[..., 0:1]).clamp(0.0, 1.0),
            ],
            dim=-1,
        ).contiguous()

        norm_t = None
        if normal_map is not None:
            norm_t = _prep(normal_map, 0.5)
            if str(normal_convention).startswith("DirectX"):
                norm_t = norm_t.clone()
                norm_t[..., 1] = 1.0 - norm_t[..., 1]

        has_emission = False
        emi_t = None
        if emission is not None:
            cand_e = _prep(emission, 0.0)
            if float(cand_e.max()) > 0.01:
                has_emission = True
                emi_t = cand_e

        base_png = _tensor_to_png_bytes(bc_t) if bc_t is not None else None
        orm_png = _tensor_to_png_bytes(orm_t) if has_any_orm else None
        normal_png = _tensor_to_png_bytes(norm_t) if norm_t is not None else None
        emissive_png = _tensor_to_png_bytes(emi_t) if has_emission else None

        glb_bytes = _build_glb_bytes(
            v_np=v_np,
            f_np=f_np,
            n_np=n_np,
            uv_np=uv_np,
            tan_np=tan_np,
            base_png=base_png,
            orm_png=orm_png,
            normal_png=normal_png,
            emissive_png=emissive_png,
            has_occlusion=(occlusion is not None),
            emissive_strength=float(emissive_strength),
        )

        out_path = _resolve_output_path(filename_prefix)
        out_path.write_bytes(glb_bytes)

        # Geometry & Asset Store QC inspection via trimesh
        tm = trimesh.Trimesh(vertices=v_np, faces=f_np, process=False)
        bmin, bmax = v_np.min(axis=0), v_np.max(axis=0)
        dims = bmax - bmin
        tris = int(len(f_np))
        verts_n = int(len(v_np))
        watertight = bool(tm.is_watertight)
        winding_ok = bool(tm.is_winding_consistent)
        uv_ok = bool(uv_np is not None and np.isfinite(uv_np).all())

        warnings = []
        if tris > 100_000:
            warnings.append(f"High triangle count ({tris:,}); decimate to <=35K for characters or <=15K for props.")
        if not watertight:
            warnings.append("Mesh is not watertight (open boundary edges detected).")
        if not winding_ok:
            warnings.append("Inconsistent triangle winding detected.")
        if not uv_ok:
            warnings.append("Missing or non-finite UVs.")

        budget_tag = "prop-ready (<=15K)" if tris <= 15_000 else ("character-ready (<=40K)" if tris <= 40_000 else "high-poly (>40K)")
        verdict = "PASS" if not warnings else "PASS WITH WARNINGS"
        report = {
            "verdict": verdict,
            "glb_path": str(out_path),
            "glb_size_kb": round(len(glb_bytes) / 1024.0, 1),
            "vertices": verts_n,
            "triangles": tris,
            "poly_tier": budget_tag,
            "watertight": watertight,
            "winding_consistent": winding_ok,
            "uv_valid": uv_ok,
            "dimensions_meters": {"width_x": round(float(dims[0]), 4), "height_y": round(float(dims[1]), 4), "depth_z": round(float(dims[2]), 4)},
            "pivot_min_y": round(float(bmin[1]), 5),
            "normal_convention": normal_convention,
            "embedded_textures": {
                "base_color": base_png is not None,
                "orm_metallic_roughness": orm_png is not None,
                "occlusion": occlusion is not None and orm_png is not None,
                "normal": normal_png is not None,
                "emission": emissive_png is not None,
            },
            "warnings": warnings,
        }
        return (str(out_path), unity_mask_map, json.dumps(report, indent=2))
