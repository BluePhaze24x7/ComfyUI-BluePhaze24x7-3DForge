import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import validate_workflow as validator


class TestWorkflowValidator(unittest.TestCase):
    def setUp(self):
        self.graph = json.loads(validator.WORKFLOW.read_text(encoding="utf-8"))

    def node(self, kind):
        return next(node for node in self.graph["nodes"] if node["type"] == kind)

    def test_graph_passes_offline(self):
        self.assertEqual(validator.validate(self.graph), [])

    def test_experimental_and_v2_templates_pass_offline(self):
        for fname in (
            "BluePhaze24x7_Commercial3D_PBR_v1_D5_FaceProtection.json",
            "BluePhaze24x7_Commercial3D_PBR_v1_D6_MeshFit.json",
            "BluePhaze24x7_Commercial3D_Direct3DV3_GameReady_v2.json",
            "BluePhaze24x7_Commercial3D_Trellis2_GameReady_v2.json",
        ):
            path = validator.ROOT / "example_workflows" / fname
            graph = json.loads(path.read_text(encoding="utf-8"))
            with self.subTest(fname):
                self.assertEqual(validator.validate(graph), [])

    def test_rejects_dangling_link(self):
        self.graph["links"][0][1] = self.graph["last_node_id"] + 1
        self.assertTrue(any("dangling node reference" in error for error in validator.validate(self.graph)))

    def test_rejects_mismatched_bp3d_socket_and_widget(self):
        node = self.node("BP3D_OrthoViewAlign")
        node["inputs"][0]["name"] = "images"
        node["widgets_values"][0] = 1.5
        errors = "\n".join(validator.validate(self.graph))
        self.assertIn("unknown input socket 'images'", errors)
        self.assertIn("'target_height_fraction' is out of range", errors)

    def test_rejects_missing_loader_metadata_and_banned_selection(self):
        node = self.node("UNETLoader")
        del node["properties"]["models"]
        node["widgets_values"][0] = "Hunyuan3D.safetensors"
        errors = "\n".join(validator.validate(self.graph))
        self.assertIn("missing or unverified properties.models", errors)
        self.assertIn("banned model identifier", errors)

    def test_iid_weights_must_be_listed_by_missing_models_dialog(self):
        node = self.node("BP3D_MarigoldIID")
        node["widgets_values"][1] = "other_vae.safetensors"
        errors = "\n".join(validator.validate(self.graph))
        self.assertIn("'marigold-iid-appearance-v1-1_vae_fp16.safetensors' is not selected by a widget", errors)

    def test_live_reports_uninstalled_declared_weights_without_schema_errors(self):
        live = validator.local_schemas()  # no installed weight files: empty combo choices
        missing = []
        errors = validator.validate(self.graph, live, missing)
        self.assertFalse([error for error in errors if "BP3D_MarigoldIID" in error])
        self.assertEqual([widget for _, widget, _ in missing], ["unet_name", "vae_name", "text_encoder_name"])
        self.node("BP3D_MarigoldIID")["widgets_values"][1] = "undeclared.safetensors"
        errors = "\n".join(validator.validate(self.graph, live))
        self.assertIn("invalid widget 'vae_name': 'undeclared.safetensors'", errors)

    def test_rejects_mismatched_live_output(self):
        schema = {"input": {"required": {
            "image1": ["IMAGE"], "image2": ["IMAGE"],
        }}, "output": ["MASK"], "output_name": ["IMAGE"]}
        errors = "\n".join(validator.validate(self.graph, {"ImageBatch": schema}))
        self.assertIn("ImageBatch: outputs [('IMAGE', 'IMAGE')], expected [('IMAGE', 'MASK')]", errors)
        self.assertNotIn("MarkdownNote: missing from live", errors)

    def test_accepts_live_autogrow_mask_inputs(self):
        schema = {
            "input": {"required": {"masks": ["COMFY_AUTOGROW_V3", {
                "template": {"input": {"required": {"mask": ["MASK", {}]}},
                             "prefix": "mask", "min": 1, "max": 50},
            }]}},
            "output": ["MASK"],
            "output_name": ["MASK"],
        }
        node = {
            "inputs": [
                {"name": "masks.mask0", "type": "MASK", "link": 1},
                {"name": "masks.mask1", "type": "MASK", "link": 2},
            ],
            "outputs": [{"name": "MASK", "type": "MASK", "links": []}],
            "widgets_values": [],
        }
        self.assertEqual(validator.node_schema_errors(node, schema), [])

    def test_rejects_missing_live_autogrow_mask_inputs(self):
        schema = {
            "input": {"required": {"masks": ["COMFY_AUTOGROW_V3", {
                "template": {"input": {"required": {"mask": ["MASK", {}]}},
                             "prefix": "mask", "min": 1, "max": 50},
            }]}},
            "output": ["MASK"],
            "output_name": ["MASK"],
        }
        node = {
            "inputs": [],
            "outputs": [{"name": "MASK", "type": "MASK", "links": []}],
            "widgets_values": [],
        }
        errors = "\n".join(validator.node_schema_errors(node, schema))
        self.assertIn("dynamic socket group 'masks' has 0 inputs", errors)


if __name__ == "__main__":
    unittest.main()
