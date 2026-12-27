"""CPU unit tests for BluePhaze24x7 3D Forge nodes.

Run with ComfyUI's embedded Python (stdlib unittest only, no pytest needed):
    python tests\\test_nodes.py -v
"""

import importlib.util
import os
import sys
import time
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = "bp3d_forge_under_test"


def _load_pack():
    # Load under a private name so our `nodes` subpackage never collides with ComfyUI's `nodes.py`.
    if PKG in sys.modules:
        return sys.modules[PKG]
    spec = importlib.util.spec_from_file_location(
        PKG, os.path.join(ROOT, "__init__.py"), submodule_search_locations=[ROOT]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[PKG] = module
    spec.loader.exec_module(module)
    return module


pack = _load_pack()
M = pack.NODE_CLASS_MAPPINGS
gaussian_blur = sys.modules[PKG + ".nodes._utils"].gaussian_blur


def solid(h, w, rgb, b=1):
    return torch.tensor(rgb, dtype=torch.float32).view(1, 1, 1, 3).expand(b, h, w, 3).clone()


def bbox(m):
    ys, xs = torch.nonzero(m > 0.5, as_tuple=True)
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


class TestRegistration(unittest.TestCase):
    def test_mappings_names_and_categories(self):
        expected = {
            "BP3D_MaskCleanup": ("Mask Cleanup (BluePhaze24x7)", "BluePhaze24x7 3D/Masking"),
            "BP3D_MarigoldIID": ("Marigold IID Appearance (BluePhaze24x7)", "BluePhaze24x7 3D/PBR"),
            "BP3D_OrthoViewAlign": ("Ortho View Align (BluePhaze24x7)", "BluePhaze24x7 3D/Alignment"),
            "BP3D_FrequencyDelight": ("Frequency-Separated Delight (BluePhaze24x7)", "BluePhaze24x7 3D/PBR"),
            "BP3D_PBRCalibrator": ("PBR Metallic & Roughness Calibrator (BluePhaze24x7)", "BluePhaze24x7 3D/PBR"),
            "BP3D_EmissionExtractor": ("Emission Extractor (BluePhaze24x7)", "BluePhaze24x7 3D/PBR"),
            "BP3D_AssetPacker": ("Game-Ready Asset Packer & QC (BluePhaze24x7)", "BluePhaze24x7 3D/Export"),
        }
        self.assertEqual(set(M), set(expected))
        for key, (display, category) in expected.items():
            cls = M[key]
            self.assertEqual(pack.NODE_DISPLAY_NAME_MAPPINGS[key], display)
            self.assertEqual(cls.CATEGORY, category)
            self.assertTrue(callable(getattr(cls(), cls.FUNCTION)))
            self.assertEqual(len(cls.RETURN_TYPES), len(cls.RETURN_NAMES))
            cls.INPUT_TYPES()


class TestMarigoldMaps(unittest.TestCase):
    def test_linear_material_channel_order(self):
        extract = sys.modules[PKG + ".nodes.marigold_iid"]._material_maps
        properties = {
            "target_names": ["albedo", "material"],
            "material": {"sub_target_names": ["roughness", "metallicity", None]},
        }
        prediction = torch.tensor([[0.2, 0.3, 0.4], [0.25, 0.75, 0.9]]).reshape(2, 3, 1, 1)
        albedo, metallic, roughness = extract(prediction, properties, 1, 1)
        torch.testing.assert_close(albedo[0, 0], torch.tensor([0.2, 0.3, 0.4]))
        torch.testing.assert_close(metallic, torch.full((1, 1, 3), 0.75))
        torch.testing.assert_close(roughness, torch.full((1, 1, 3), 0.25))
        with self.assertRaisesRegex(ValueError, "prediction shape"):
            extract(prediction, properties, 2, 1)

    def test_weight_loading_aligns_clip_prefix_and_rejects_foreign_files(self):
        from safetensors.torch import save_file
        import tempfile

        load = sys.modules[PKG + ".nodes.marigold_iid"]._load_weights
        with tempfile.TemporaryDirectory() as folder:
            good, bad = os.path.join(folder, "good.safetensors"), os.path.join(folder, "bad.safetensors")
            save_file({"text_model.0.weight": torch.ones(2, 2), "text_model.0.bias": torch.ones(2)}, good)
            save_file({"other.weight": torch.ones(2, 2)}, bad)
            module = load(torch.nn.Sequential(torch.nn.Linear(2, 2)), good)
            self.assertEqual(module[0].weight.dtype, torch.float16)
            torch.testing.assert_close(module[0].bias, torch.ones(2, dtype=torch.float16))
            with self.assertRaisesRegex(ValueError, "does not match the Marigold IID"):
                load(torch.nn.Sequential(torch.nn.Linear(2, 2)), bad)


class TestMaskCleanup(unittest.TestCase):
    def _scene(self):
        img = solid(128, 128, (0.97, 0.97, 0.97))
        img[:, 20:110, 30:98] = torch.tensor([0.30, 0.25, 0.20])
        img[:, 50:70, 55:75] = 0.97  # enclosed studio-white pocket (e.g. gap between legs)
        img[:, 90:93, 40:43] = 1.0  # tiny specular glint, must survive
        mask = torch.zeros(1, 128, 128)
        mask[:, 20:110, 30:98] = 1.0  # segmenter included the pocket
        return img, mask

    def test_strips_enclosed_white_and_erodes(self):
        img, mask = self._scene()
        cleaned, masked = M["BP3D_MaskCleanup"]().cleanup(img, mask, True, 0.92, 2)
        self.assertEqual(cleaned.shape, (1, 128, 128))
        self.assertEqual(masked.shape, (1, 128, 128, 3))
        self.assertEqual(float(cleaned[0, 50:70, 55:75].max()), 0.0)  # pocket removed
        self.assertEqual(float(cleaned[0, 49, 64]), 0.0)  # pocket border eroded by 2px
        self.assertEqual(float(cleaned[0, 48, 64]), 0.0)
        self.assertEqual(float(cleaned[0, 47, 64]), 1.0)
        self.assertEqual(float(cleaned[0, 21, 64]), 0.0)  # outer silhouette eroded by 2px
        self.assertEqual(float(cleaned[0, 22, 64]), 1.0)
        self.assertEqual(float(cleaned[0, 91, 41]), 1.0)  # specular glint kept
        self.assertEqual(float(masked[0, 60, 64].abs().sum()), 0.0)
        self.assertTrue(torch.allclose(masked[0, 30, 40], img[0, 30, 40]))

    def test_strips_narrow_enclosed_pockets(self):
        img, mask = self._scene()
        img[:, 30:45, 85:87] = 0.97  # 2 px wide enclosed studio gap
        img[:, 100, 60] = 0.97  # single-pixel enclosed studio pinhole
        cleaned, _ = M["BP3D_MaskCleanup"]().cleanup(img, mask, True, 0.92, 0)
        self.assertEqual(float(cleaned[0, 30:45, 85:87].max()), 0.0)
        self.assertEqual(float(cleaned[0, 100, 60]), 0.0)
        self.assertEqual(float(cleaned[0, 30:45, 84].min()), 1.0)  # neighbours untouched
        self.assertEqual(float(cleaned[0, 90:93, 40:43].min()), 1.0)  # brighter-than-backdrop glint kept

    def test_no_strip_keeps_pocket(self):
        img, mask = self._scene()
        cleaned, _ = M["BP3D_MaskCleanup"]().cleanup(img, mask, False, 0.92, 0)
        self.assertTrue(torch.equal(cleaned, mask))

    def test_white_subject_guard(self):
        img = solid(64, 64, (0.97, 0.97, 0.97))
        img[:, 10:54, 10:54] = 0.96  # mostly-white subject
        img[:, 30:34, 10:54] = 0.2
        mask = torch.zeros(1, 64, 64)
        mask[:, 10:54, 10:54] = 1.0
        cleaned, _ = M["BP3D_MaskCleanup"]().cleanup(img, mask, True, 0.92, 0)
        self.assertTrue(torch.equal(cleaned, mask))

    def test_batch_2d_mask_and_empty_mask(self):
        img, mask = self._scene()
        batch = img.expand(4, -1, -1, -1).clone()
        cleaned, masked = M["BP3D_MaskCleanup"]().cleanup(batch, mask[0], True, 0.92, 2)  # [H, W] mask
        self.assertEqual(cleaned.shape, (4, 128, 128))
        self.assertEqual(masked.shape, (4, 128, 128, 3))
        self.assertTrue(torch.equal(cleaned[0], cleaned[3]))
        self.assertEqual(float(cleaned[2, 60, 64]), 0.0)

        empty, masked_e = M["BP3D_MaskCleanup"]().cleanup(img, torch.zeros(1, 128, 128), True, 0.92, 2)
        self.assertEqual(float(empty.sum()), 0.0)
        self.assertTrue(torch.isfinite(masked_e).all())

    def test_2k_performance(self):
        img = solid(2048, 2048, (0.97, 0.97, 0.97))
        img[:, 200:1900, 600:1450] = torch.tensor([0.3, 0.25, 0.2])
        img[:, 1200:1900, 950:1100] = 0.97  # leg gap touching the silhouette bottom
        img[:, 600:700, 900:1000] = 0.97  # fully enclosed pocket
        mask = torch.zeros(1, 2048, 2048)
        mask[:, 200:1900, 600:1450] = 1.0
        start = time.perf_counter()
        cleaned, _ = M["BP3D_MaskCleanup"]().cleanup(img, mask, True, 0.92, 2)
        elapsed = time.perf_counter() - start
        print(f"\n  MaskCleanup 2048x2048 CPU: {elapsed:.2f}s", end=" ")
        self.assertLess(elapsed, 30.0)
        self.assertEqual(float(cleaned[0, 650, 950]), 0.0)
        self.assertEqual(float(cleaned[0, 1500, 1020]), 0.0)
        self.assertEqual(float(cleaned[0, 400, 700]), 1.0)


class TestOrthoViewAlign(unittest.TestCase):
    def _scene(self, b=1):
        img = solid(200, 160, (0.5, 0.5, 0.5), b)
        mask = torch.zeros(b, 200, 160)
        img[:, 40:100, 50:80] = torch.tensor([0.8, 0.2, 0.1])
        img[:, 40:70, 50:80, 1] = torch.linspace(0, 1, 30)  # structure to verify pixel locking
        mask[:, 40:100, 50:80] = 1.0
        return img, mask

    def test_exact_83_percent_framing_and_pixel_locked_pbr(self):
        img, mask = self._scene()
        metallic = img.clone()
        roughness = mask.unsqueeze(-1).expand(-1, -1, -1, 3).clone()
        out = M["BP3D_OrthoViewAlign"]().align(img, mask, 0.83, 2048, "black", metallic, roughness, None)
        a_img, a_mask, p1, p2, p3 = out
        self.assertEqual(a_img.shape, (1, 2048, 2048, 3))
        self.assertEqual(a_mask.shape, (1, 2048, 2048))
        y0, y1, x0, x1 = bbox(a_mask[0])
        self.assertLessEqual(abs((y1 - y0) - round(0.83 * 2048)), 1)
        self.assertLessEqual(abs((y0 + y1) / 2 - 1024), 1)
        self.assertLessEqual(abs((x0 + x1) / 2 - 1024), 1)
        self.assertTrue(torch.allclose(p1, a_img, atol=1e-6))
        self.assertTrue(torch.allclose(p2[..., 0], a_mask, atol=1e-6))
        self.assertEqual(p3.shape, (1, 2048, 2048, 3))
        self.assertEqual(float(p3.abs().sum()), 0.0)

    def test_none_pbr_and_bg_color(self):
        img, mask = self._scene()
        a_img, _, p1, p2, p3 = M["BP3D_OrthoViewAlign"]().align(img, mask, 0.83, 256, "gray")
        for p in (p1, p2, p3):
            self.assertEqual(p.shape, (1, 256, 256, 3))
            self.assertEqual(float(p.abs().sum()), 0.0)
        self.assertAlmostEqual(float(a_img[0, 0, 0, 0]), 0.5, places=6)

    def test_batch_2d_mask_mismatched_pbr_and_empty_mask(self):
        img, mask = self._scene(b=4)
        mask[1] = 0.0
        mask[1, 10:190, 20:60] = 1.0  # different bbox per view
        small_pbr = torch.rand(1, 100, 80, 3)  # half-res, single batch -> resized and broadcast
        out = M["BP3D_OrthoViewAlign"]().align(img, mask, 0.83, 256, "white", small_pbr)
        self.assertEqual(out[0].shape, (4, 256, 256, 3))
        self.assertEqual(out[2].shape, (4, 256, 256, 3))
        for i in range(4):
            y0, y1, _, _ = bbox(out[1][i])
            self.assertLessEqual(abs((y1 - y0) - round(0.83 * 256)), 1)

        a_img, a_mask, *_ = M["BP3D_OrthoViewAlign"]().align(img[:1], mask[0] * 0.0, 0.83, 256, "gray")
        self.assertTrue(torch.isfinite(a_img).all())
        self.assertEqual(float(a_mask.sum()), 0.0)

        two_d = M["BP3D_OrthoViewAlign"]().align(img, mask[0], 0.83, 256, "gray")
        self.assertEqual(two_d[1].shape, (4, 256, 256))

    def test_mesh_fit_matches_projected_box_per_view_and_rejects_count_mismatch(self):
        module = sys.modules[PKG + ".nodes.ortho_view_align"]
        original = module.mesh_view_boxes
        boxes = [(20.0, 240.0, 100.0, 180.0), (-30.0, 200.0, 40.0, 120.0)]  # second box overflows the top
        module.mesh_view_boxes = lambda mesh, cams, size: boxes
        try:
            img, mask = self._scene(b=2)
            a_img, a_mask, p1, *_ = M["BP3D_OrthoViewAlign"]().align(
                img, mask, 0.83, 256, "black", img.clone(), mesh=object(), camera_info=object())
            y0, y1, x0, x1 = bbox(a_mask[0])
            self.assertLessEqual(abs(y0 - 20), 1)
            self.assertLessEqual(abs(y1 - 240), 1)
            self.assertLessEqual(abs((x0 + x1) / 2 - 140), 1)
            y0, y1, x0, x1 = bbox(a_mask[1])
            self.assertEqual(y0, 0)
            self.assertLessEqual(abs(y1 - 200), 1)
            self.assertLessEqual(abs((x0 + x1) / 2 - 80), 1)
            self.assertTrue(torch.allclose(p1, a_img, atol=1e-6))
            with self.assertRaises(ValueError):
                M["BP3D_OrthoViewAlign"]().align(img[:1], mask[:1], 0.83, 256, "black",
                                                 mesh=object(), camera_info=object())
        finally:
            module.mesh_view_boxes = original


class TestFrequencyDelight(unittest.TestCase):
    def test_preserves_high_frequency_and_lifts_low_frequency(self):
        h = w = 96
        yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        lighting = (0.3 + 0.6 * xx.float() / w).view(1, h, w, 1)  # strong left-dark shadow ramp
        checker = (((yy // 2) + (xx // 2)) % 2).float().view(1, h, w, 1)  # chainmail-scale detail
        raw = (lighting * (0.75 + 0.2 * checker)).expand(-1, -1, -1, 3).clone()
        marigold = torch.full_like(raw, 0.6)  # flat, washed-out albedo

        out, = M["BP3D_FrequencyDelight"]().delight(raw, marigold, 0.35, 12.0)
        self.assertEqual(out.shape, raw.shape)

        def hf(t):  # fine-detail band (chainmail-scale), independent of the node's own sigma
            return t - gaussian_blur(t, 1.5)

        a, b = hf(raw).flatten(), hf(out).flatten()
        corr = float(torch.dot(a - a.mean(), b - b.mean()) / ((a - a.mean()).norm() * (b - b.mean()).norm()))
        self.assertGreater(corr, 0.999)
        self.assertAlmostEqual(float(b.std() / a.std()), 1.0, delta=0.01)  # no detail washout

        expected_low = 0.35 * gaussian_blur(marigold, 12.0) + 0.65 * gaussian_blur(raw, 12.0)
        interior = (slice(None), slice(36, -36), slice(36, -36))  # away from blur padding at borders
        low_err = (gaussian_blur(out, 12.0) - expected_low)[interior].abs().mean()
        self.assertLess(float(low_err), 1e-3)
        self.assertGreater(float(out[0, :, :10].mean()), float(raw[0, :, :10].mean()))  # shadow lifted

        same, = M["BP3D_FrequencyDelight"]().delight(raw, marigold, 0.0, 12.0)
        self.assertTrue(torch.allclose(same, raw.clamp(0, 1), atol=1e-5))


class TestPBRCalibrator(unittest.TestCase):
    def _scene(self, bg_metal=0.33):
        albedo = solid(64, 64, (0.5, 0.5, 0.5))
        metal = torch.full((1, 64, 64, 1), bg_metal)
        rough = torch.full((1, 64, 64, 1), 0.5)
        mask = torch.zeros(1, 64, 64)
        regions = {
            "red_cloth": ((8, 24, 8, 24), (0.70, 0.10, 0.10), 0.60),
            "blue_cloth": ((8, 24, 40, 56), (0.10, 0.20, 0.70), 0.55),
            "steel": ((40, 56, 8, 24), (0.60, 0.60, 0.62), 0.95),
            "gold": ((40, 56, 40, 56), (0.85, 0.65, 0.20), 0.92),
        }
        for (y0, y1, x0, x1), rgb, m in regions.values():
            albedo[:, y0:y1, x0:x1] = torch.tensor(rgb)
            metal[:, y0:y1, x0:x1] = m
            mask[:, y0:y1, x0:x1] = 1.0
        return albedo, metal.expand(-1, -1, -1, 3), rough.expand(-1, -1, -1, 3), mask

    def _run(self, floor=0.33, protect=True, bg_metal=0.33):
        albedo, metal, rough, mask = self._scene(bg_metal)
        return M["BP3D_PBRCalibrator"]().calibrate(
            albedo, metal, rough, mask, floor, 0.28, protect, 0.70, 0.92, 0.26, 0.56
        )

    def test_metallic_bias_correction(self):
        m, r = self._run()
        self.assertEqual(m.shape, (1, 64, 64, 3))
        self.assertLess(float(m[0, 16, 16, 0]), 0.02)  # red cloth
        self.assertLess(float(m[0, 16, 48, 0]), 0.02)  # blue cloth
        self.assertGreater(float(m[0, 48, 16, 0]), 0.80)  # brushed steel
        self.assertGreater(float(m[0, 48, 48, 0]), 0.80)  # gold
        self.assertEqual(float(m[0, 30, 30, 0]), 0.0)  # background

        cloth_r, steel_r = float(r[0, 16, 16, 0]), float(r[0, 48, 16, 0])
        self.assertTrue(0.70 <= cloth_r <= 0.92, cloth_r)
        self.assertTrue(0.26 <= steel_r <= 0.56, steel_r)
        self.assertAlmostEqual(float(r[0, 30, 30, 0]), 0.92, places=5)

    def test_gold_unprotected_is_attenuated(self):
        m, _ = self._run(protect=False)
        self.assertLess(float(m[0, 48, 48, 0]), 0.1)

    def test_auto_background_floor(self):
        m, _ = self._run(floor=-1.0, bg_metal=0.45)
        self.assertGreater(float(m[0, 48, 16, 0]), 0.80)
        self.assertLess(float(m[0, 16, 16, 0]), 0.02)


class TestEmissionExtractor(unittest.TestCase):
    def test_isolates_bright_saturated_pixels(self):
        img = solid(64, 64, (0.95, 0.95, 0.95))  # studio white background
        mask = torch.zeros(1, 64, 64)
        mask[:, 8:56, 8:56] = 1.0
        img[:, 8:56, 8:56] = torch.tensor([0.35, 0.33, 0.30])  # dull armor
        img[:, 10:20, 10:20] = torch.tensor([0.10, 0.95, 1.00])  # cyan rune
        img[:, 10:20, 40:50] = torch.tensor([1.00, 0.15, 0.05])  # red glowing eye
        img[:, 30:40, 10:20] = torch.tensor([1.00, 1.00, 1.00])  # neutral specular
        img[:, 30:40, 40:50] = torch.tensor([0.50, 0.05, 0.05])  # dark red cloth
        img[:, 0:6, 0:6] = torch.tensor([1.00, 0.20, 0.10])  # saturated bg outside mask

        emission, emask = M["BP3D_EmissionExtractor"]().extract(img, mask, 0.72, 0.45, 1.0)
        self.assertEqual(emission.shape, img.shape)
        self.assertEqual(emask.shape, (1, 64, 64))
        self.assertAlmostEqual(float(emask[0, 15, 15]), 1.0, places=5)
        self.assertAlmostEqual(float(emask[0, 15, 45]), 1.0, places=5)
        self.assertTrue(torch.allclose(emission[0, 15, 15], img[0, 15, 15]))
        for y, x in ((35, 15), (35, 45), (3, 3), (50, 50), (60, 60)):
            self.assertEqual(float(emask[0, y, x]), 0.0, (y, x))
            self.assertEqual(float(emission[0, y, x].abs().sum()), 0.0, (y, x))
        self.assertAlmostEqual(float(emask.sum()), 200.0, places=3)

        boosted, _ = M["BP3D_EmissionExtractor"]().extract(img, mask, 0.72, 0.45, 2.0)
        self.assertLessEqual(float(boosted.max()), 1.0)
        self.assertAlmostEqual(float(boosted[0, 15, 15, 0]), 0.2, places=5)


class TestAssetPacker(unittest.TestCase):
    def _cube_mesh(self):
        import types
        import trimesh

        box = trimesh.creation.box(extents=(1.0, 2.0, 1.0))
        # Center at y=0 initially -> y in [-1, 1]
        v = torch.from_numpy(box.vertices.astype("float32")).unsqueeze(0)
        f = torch.from_numpy(box.faces.astype("int32")).unsqueeze(0)
        uv = torch.zeros((1, len(box.vertices), 2), dtype=torch.float32)
        uv[0, :, 0] = (v[0, :, 0] + 0.5)
        uv[0, :, 1] = (v[0, :, 1] + 1.0) * 0.5
        return types.SimpleNamespace(vertices=v, faces=f, uvs=uv, normals=None, tangents=None)

    def test_packs_full_pbr_glb_unity_maskmap_and_qc(self):
        import json
        import tempfile
        import pygltflib
        import trimesh

        mesh = self._cube_mesh()
        bc = solid(16, 16, (0.8, 0.2, 0.2))
        met = solid(16, 16, (0.9, 0.9, 0.9))
        rgh = solid(16, 16, (0.3, 0.3, 0.3))
        occ = solid(16, 16, (0.7, 0.7, 0.7))
        nrm = solid(16, 16, (0.5, 0.75, 1.0))
        emi = solid(16, 16, (0.0, 0.8, 1.0))

        with tempfile.TemporaryDirectory() as tmp:
            old_cwd = os.getcwd()
            os.chdir(tmp)
            try:
                glb_path, mask_map, qc_str = M["BP3D_AssetPacker"]().pack(
                    mesh=mesh,
                    filename_prefix="test/CubeAsset",
                    normal_convention="OpenGL (+Y, glTF/Unity)",
                    normalize_transform=True,
                    target_height_meters=1.5,
                    emissive_strength=1.0,
                    base_color=bc,
                    metallic=met,
                    roughness=rgh,
                    normal_map=nrm,
                    occlusion=occ,
                    emission=emi,
                )
                self.assertTrue(os.path.isfile(glb_path))
                gltf = pygltflib.GLTF2().load(glb_path)
                mat = gltf.materials[0]
                self.assertIsNotNone(mat.pbrMetallicRoughness.baseColorTexture)
                self.assertIsNotNone(mat.pbrMetallicRoughness.metallicRoughnessTexture)
                self.assertIsNotNone(mat.occlusionTexture)
                self.assertIsNotNone(mat.normalTexture)
                self.assertIsNotNone(mat.emissiveTexture)

                loaded = trimesh.load(glb_path, force="mesh")
                self.assertAlmostEqual(float(loaded.bounds[0][1]), 0.0, places=4)
                self.assertAlmostEqual(float(loaded.bounds[1][1]), 1.5, places=4)

                # Unity MaskMap: R=Metallic(0.9), G=AO(0.7), B=0, A=1-Roughness(0.7)
                self.assertEqual(mask_map.shape, (1, 16, 16, 4))
                self.assertAlmostEqual(float(mask_map[0, 0, 0, 0]), 0.9, places=4)
                self.assertAlmostEqual(float(mask_map[0, 0, 0, 1]), 0.7, places=4)
                self.assertAlmostEqual(float(mask_map[0, 0, 0, 2]), 0.0, places=4)
                self.assertAlmostEqual(float(mask_map[0, 0, 0, 3]), 0.7, places=4)

                qc = json.loads(qc_str)
                self.assertEqual(qc["verdict"], "PASS")
                self.assertTrue(qc["watertight"])
                self.assertTrue(all(qc["embedded_textures"].values()))
            finally:
                os.chdir(old_cwd)

    def test_black_emission_omitted_and_directx_flips_normal_g(self):
        import json
        import tempfile
        import pygltflib
        from PIL import Image
        import io

        mesh = self._cube_mesh()
        nrm = solid(8, 8, (0.5, 0.25, 1.0))
        black_emi = solid(8, 8, (0.0, 0.0, 0.0))

        with tempfile.TemporaryDirectory() as tmp:
            old_cwd = os.getcwd()
            os.chdir(tmp)
            try:
                glb_path, _, qc_str = M["BP3D_AssetPacker"]().pack(
                    mesh=mesh,
                    filename_prefix="test/DXAsset",
                    normal_convention="DirectX (-Y, Unreal)",
                    normalize_transform=False,
                    target_height_meters=0.0,
                    emissive_strength=1.0,
                    base_color=solid(8, 8, (0.5, 0.5, 0.5)),
                    normal_map=nrm,
                    emission=black_emi,
                )
                qc = json.loads(qc_str)
                self.assertFalse(qc["embedded_textures"]["emission"])
                gltf = pygltflib.GLTF2().load(glb_path)
                self.assertIsNone(gltf.materials[0].emissiveTexture)
                # Inspect embedded normal PNG G channel (1.0 - 0.25 = 0.75 -> ~191)
                norm_img_idx = gltf.textures[gltf.materials[0].normalTexture.index].source
                bv = gltf.bufferViews[gltf.images[norm_img_idx].bufferView]
                blob = gltf.binary_blob()[bv.byteOffset : bv.byteOffset + bv.byteLength]
                arr = list(Image.open(io.BytesIO(blob)).getdata())[0]
                self.assertGreater(arr[1], 180)
            finally:
                os.chdir(old_cwd)


if __name__ == "__main__":
    print(f"python {sys.version.split()[0]} | torch {torch.__version__} | {sys.executable}")
    unittest.main(verbosity=2)
