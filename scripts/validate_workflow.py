"""Validate the BluePhaze frontend workflow without importing ComfyUI or torch."""

import argparse
import ast
import json
import re
import sys
from pathlib import Path, PurePosixPath
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / "example_workflows" / "BluePhaze24x7_Commercial3D_PBR_v1.json"
NOTES = {"Note", "MarkdownNote"}
BANNED = re.compile(r"hunyuan|non[\s_-]*commercial|geo[\s_-]*restricted", re.I)
WIDGET_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO", "COLOR", "COMFY_DYNAMICCOMBO_V3"}
# Mirrors the installed frontend's isModelDownloadable(): only these names get a download button.
DOWNLOADABLE = (".safetensors", ".sft", ".ckpt", ".pth", ".pt")
# Loaders that fetch their own multi-file repository on first run instead of using the dialog.
SELF_PROVISIONED = {"VecShapeModelLoader": "wushuang98/VecShape"}
# Source helpers returning the installed model files; their choices are only known live.
DYNAMIC_CHOICES = {"_weight_files"}


def _literal(node, bindings):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in DYNAMIC_CHOICES:
        return []
    if isinstance(node, ast.Name):
        return bindings[node.id]
    if isinstance(node, ast.Dict):
        values = {}
        for key, value in zip(node.keys, node.values):
            if key is None:
                values.update(_literal(value, bindings))
            else:
                values[_literal(key, bindings)] = _literal(value, bindings)
        return values
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_literal(item, bindings) for item in node.elts]
    return ast.literal_eval(node)


def local_schemas():
    schemas = {}
    for path in sorted((ROOT / "nodes").glob("*.py")):
        for cls in ast.parse(path.read_text(encoding="utf-8"), filename=str(path)).body:
            if not isinstance(cls, ast.ClassDef) or not cls.name.startswith("BP3D_"):
                continue
            attrs = {}
            for item in cls.body:
                if isinstance(item, ast.Assign) and item.targets[0].id in {"RETURN_TYPES", "RETURN_NAMES"}:
                    attrs[item.targets[0].id] = _literal(item.value, {})
                if isinstance(item, ast.FunctionDef) and item.name == "INPUT_TYPES":
                    bindings = {}
                    for stmt in item.body:
                        if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name):
                            bindings[stmt.targets[0].id] = _literal(stmt.value, bindings)
                        elif isinstance(stmt, ast.Return):
                            attrs["input"] = _literal(stmt.value, bindings)
                        else:
                            raise ValueError(f"{cls.name}.INPUT_TYPES is not a literal schema")
            schemas[cls.name] = {
                "input": attrs["input"], "output": attrs["RETURN_TYPES"], "output_name": attrs["RETURN_NAMES"],
            }
    return schemas


def model_files(repo, paths, destination=None, prefix=""):
    return [
        {"name": PurePosixPath(path).name, "url": f"https://huggingface.co/{repo}/resolve/main/{prefix}{path}",
         "directory": "/".join(part for part in (destination, str(PurePosixPath(path).parent)) if part and part != ".")}
        for path in paths
    ]


def model_manifest():
    files = {}
    for kind, path in (
        ("UNETLoader", "diffusion_models/flux-2-klein-base-4b.safetensors"),
        ("CLIPLoader", "text_encoders/qwen_3_4b_fp4_flux2.safetensors"),
        ("VAELoader", "vae/flux2-vae.safetensors"),
    ):
        files.setdefault(kind, []).append(model_files("Comfy-Org/Flux-2-Klein-4B", [path], prefix="split_files/"))
    for path in ("diffusion_models/direct3d_v3_1.1_512_int8_convrot.safetensors",
                 "diffusion_models/direct3d_v3_1.1_1024_int8_convrot.safetensors"):
        files["UNETLoader"].append(model_files("Comfy-Org/Direct3D-v3", [path]))
    files["UNETLoader"].append(model_files("Comfy-Org/TRELLIS.2", ["diffusion_models/trellis_2_int8_convrot.safetensors"]))
    files["UNETLoader"].append(model_files("Comfy-Org/Pixal3D", ["diffusion_models/pixal3d_int8_convrot.safetensors"]))
    files.setdefault("VAELoader", []).append(model_files("Comfy-Org/Pixal3D", ["vae/trellis_2_shape_vae_bf16.safetensors"]))
    files["VAELoader"].append(model_files("Comfy-Org/Pixal3D", ["vae/trellis_2_texture_vae_bf16.safetensors"]))
    files["CLIPVisionLoader"] = [
        model_files("Comfy-Org/Direct3D-v3", ["clip_vision/dino_v3_vit_h_bf16.safetensors"]),
        model_files("Comfy-Org/Pixal3D", ["clip_vision/dino_v3_L_naf_fp32.safetensors"]),
    ]
    files["LoadBackgroundRemovalModel"] = [model_files("Comfy-Org/BiRefNet", ["background_removal/birefnet.safetensors"])]
    files["LoadMoGeModel"] = [model_files("Comfy-Org/MoGe", ["geometry_estimation/moge_2_vitl_normal_fp16.safetensors"])]
    files["VecShapeModelLoader"] = [model_files("wushuang98/VecShape", [
        "config.json", "model_index.json", "dit/config.json", "dit/model.safetensors",
        "vae_decoder/config.json", "vae_decoder/model.safetensors",
    ], "vecshape")]
    iid_source = ast.parse((ROOT / "nodes" / "marigold_iid.py").read_text(encoding="utf-8"))
    iid = {stmt.targets[0].id: ast.literal_eval(stmt.value) for stmt in iid_source.body
           if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name)
           and stmt.targets[0].id in {"MODEL_REPO", "MODEL_FOLDER", "WEIGHT_FILES"}}
    files["BP3D_MarigoldIID"] = [[
        {"name": name, "url": f"https://huggingface.co/{iid['MODEL_REPO']}/resolve/main/{path}",
         "directory": iid["MODEL_FOLDER"]}
        for name, path in iid["WEIGHT_FILES"].values()
    ]]
    return files


def spec_type(spec):
    return "COMBO" if isinstance(spec[0], list) else spec[0]


def is_widget(spec):
    options = spec[1] if len(spec) > 1 else {}
    return spec_type(spec) in WIDGET_TYPES and not options.get("forceInput")


def ordered_inputs(schema):
    for group in ("required", "optional"):
        fields = schema["input"].get(group, {})
        for name in schema.get("input_order", {}).get(group, fields):
            yield group, name, fields[name]


def compatible(left, right):
    a, b = set(left.split(",")), set(right.split(","))
    wild = {"*", "COMFY_MATCHTYPE_V3"}
    return bool(a & wild) or bool(b & wild) or bool(a & b)


def widget_default(spec):
    options = spec[1] if len(spec) > 1 else {}
    if "default" in options:
        return options["default"]
    kind = spec_type(spec)
    if kind == "COMBO":
        choices = spec[0] if isinstance(spec[0], list) else options["options"]
        return choices[0] if choices else None
    if kind == "COMFY_DYNAMICCOMBO_V3":
        return options["options"][0]["key"]
    return {"INT": 0, "FLOAT": 0, "STRING": "", "BOOLEAN": False}.get(kind)


def node_schema_errors(node, schema, missing_models=None):
    downloads = {entry.get("name") for entry in node.get("properties", {}).get("models") or []
                 if isinstance(entry, dict)}
    sockets = {slot["name"]: slot for slot in node.get("inputs", [])}
    expected = {}
    widgets = iter(node.get("widgets_values", []))
    absent = object()
    errors = []

    def field(group, name, spec):
        kind = spec_type(spec)
        flags = spec[1] if len(spec) > 1 else {}
        if kind == "COMFY_AUTOGROW_V3":
            template = flags.get("template", {})
            prefix = template.get("prefix")
            template_fields = template.get("input", {})
            template_group = next(iter(template_fields), None)
            template_inputs = template_fields.get(template_group, {}) if template_group else {}
            if not prefix or len(template_inputs) != 1:
                errors.append(f"unsupported autogrow schema for {name!r}")
                return
            input_name, input_spec = next(iter(template_inputs.items()))
            pattern = re.compile(rf"^{re.escape(name)}\.{re.escape(prefix)}(\d+)$")
            dynamic = []
            for socket_name, socket in sockets.items():
                match = pattern.fullmatch(socket_name)
                if match:
                    dynamic.append((int(match.group(1)), socket_name, socket))
            dynamic.sort()
            minimum = template.get("min", 0)
            maximum = template.get("max", len(dynamic))
            if len(dynamic) < minimum or len(dynamic) > maximum:
                errors.append(
                    f"dynamic socket group {name!r} has {len(dynamic)} inputs; expected {minimum}..{maximum}"
                )
            if [index for index, _, _ in dynamic] != list(range(len(dynamic))):
                errors.append(f"dynamic socket group {name!r} indices must start at zero and be contiguous")
            for _, socket_name, socket in dynamic:
                expected[socket_name] = input_spec
                if socket["type"] != spec_type(input_spec):
                    errors.append(
                        f"input {socket_name!r} is {socket['type']!r}, expected {spec_type(input_spec)!r}"
                    )
                if template_group == "required" and socket.get("link") is None:
                    errors.append(f"required dynamic socket {socket_name!r} is not linked")
            return
        if flags.get("socketless") and not is_widget(spec):
            return
        expected[name] = spec
        if not is_widget(spec):
            if group == "required" and (name not in sockets or sockets[name].get("link") is None):
                errors.append(f"required socket {name!r} is not linked")
            return
        value = next(widgets, absent)
        linked = name in sockets and sockets[name].get("link") is not None
        if value is absent:
            errors.append(f"missing widget {name!r}")
        elif kind == "COMFY_DYNAMICCOMBO_V3":
            branch = next((option for option in flags["options"] if option["key"] == value), None)
            if branch is None:
                errors.append(f"invalid {name!r} branch {value!r}")
            else:
                for subsection, fields in branch["inputs"].items():
                    for subname, subspec in fields.items():
                        field(subsection, f"{name}.{subname}", subspec)
        elif not linked:
            if kind == "COMBO":
                choices = spec[0] if isinstance(spec[0], list) else flags["options"]
                unused_upload = flags.get("image_upload") and value == "" and node["mode"] == 2 and not any(
                    port.get("links") for port in node.get("outputs", [])
                )
                if value not in choices and value in downloads:
                    # Not installed yet; the frontend's Missing Models dialog offers this declared download.
                    if missing_models is not None:
                        missing_models.append((name, value))
                elif value not in choices and not unused_upload:
                    errors.append(f"invalid widget {name!r}: {value!r} is not in the live or source choices")
            else:
                valid_types = {"INT": (int,), "FLOAT": (int, float), "STRING": (str,), "BOOLEAN": (bool,), "COLOR": (str,)}
                if type(value) not in valid_types[kind]:
                    errors.append(f"invalid {kind} widget {name!r}: {value!r}")
                elif kind in {"INT", "FLOAT"} and not flags.get("min", -float("inf")) <= value <= flags.get("max", float("inf")):
                    errors.append(f"widget {name!r} is out of range: {value!r}")
        if flags.get("control_after_generate") or (
            name in {"seed", "noise_seed"} and kind == "INT" and flags.get("control_after_generate", True)
        ):
            if next(widgets, absent) not in {"fixed", "increment", "decrement", "randomize"}:
                errors.append(f"invalid seed control for {name!r}")
        if flags.get("image_upload"):
            if next(widgets, absent) != "image":
                errors.append(f"missing frontend image-upload control for {name!r}")

    for group, name, spec in ordered_inputs(schema):
        field(group, name, spec)
    if next(widgets, absent) is not absent:
        errors.append("unexpected extra widgets")
    for name, socket in sockets.items():
        spec = expected.get(name)
        if spec is None:
            errors.append(f"unknown input socket {name!r}")
        elif not (spec_type(spec) == "COMFY_MATCHTYPE_V3" or socket["type"] == spec_type(spec)):
            errors.append(f"input {name!r} is {socket['type']!r}, expected {spec_type(spec)!r}")
    actual = [(slot["name"], slot["type"]) for slot in node.get("outputs", [])]
    outputs = list(zip(schema["output_name"], schema["output"]))
    if len(actual) != len(outputs) or any(
        a_name != e_name or (e_type != "COMFY_MATCHTYPE_V3" and a_type != e_type)
        for (a_name, a_type), (e_name, e_type) in zip(actual, outputs)
    ):
        errors.append(f"outputs {actual!r}, expected {outputs!r}")
    return errors


def validate(graph, live=None, missing_models=None):
    """Return schema errors; in live mode, append (node, widget, file) for declared models not installed."""
    errors = []
    found_missing = []
    if not isinstance(graph, dict) or graph.get("version") != 0.4 or any(
        not isinstance(graph.get(key), list) for key in ("nodes", "links", "groups")
    ):
        return ["expected a ComfyUI frontend v0.4 graph with nodes, links and groups arrays"]
    actual = {}
    seen_classes = set()
    expected_models = model_manifest()
    local = local_schemas()
    for node in graph["nodes"]:
        identity = node["id"]
        kind = node["type"]
        if type(identity) is not int or identity < 1 or identity in actual:
            errors.append(f"invalid or duplicate node id {identity!r}")
            continue
        actual[identity] = node
        seen_classes.add(kind)
        label = f"{identity} {kind}"
        if BANNED.search(json.dumps(node, ensure_ascii=False)):
            errors.append(f"{label}: banned model identifier")
        for direction in ("inputs", "outputs"):
            names = [slot["name"] for slot in node.get(direction, [])]
            if direction == "inputs" and len(set(names)) != len(names):
                errors.append(f"{label}: duplicate input names")
        models = node.get("properties", {}).get("models")
        primary = next(iter(node.get("widgets_values", [])), None)
        if kind in NOTES:
            if any(node.get(slot) for slot in ("inputs", "outputs")) or models is not None or not (
                len(node.get("widgets_values", [])) == 1 and isinstance(primary, str)
            ):
                errors.append(f"{label}: frontend annotation must contain only one text widget and no sockets or models")
            continue
        live_schema = live.get(kind) if live is not None else None
        if live is not None and live_schema is None:
            errors.append(f"{label}: missing from live /object_info")
        if kind.startswith("BP3D_") and kind not in local:
            errors.append(f"{label}: unrecognized BP3D class")
        not_installed = []
        for schema, found in ((local.get(kind), []), (live_schema, not_installed)):
            if schema is not None:
                failures = node_schema_errors(node, schema, found)
                errors.extend(f"{label}: {error}" for error in failures)
        found_missing.extend((label, widget, name) for widget, name in not_installed)
        if kind in expected_models:
            values = node.get("widgets_values", [])
            if models not in expected_models[kind]:
                errors.append(f"{label}: missing or unverified properties.models bundle")
            elif kind in SELF_PROVISIONED:
                if primary != SELF_PROVISIONED[kind]:
                    errors.append(f"{label}: selected model does not match properties.models")
            else:
                for entry in models:
                    if not entry["name"].endswith(DOWNLOADABLE):
                        errors.append(f"{label}: {entry['name']!r} cannot be downloaded by the Missing Models dialog")
                    elif entry["name"] not in values:
                        errors.append(f"{label}: {entry['name']!r} is not selected by a widget, "
                                      "so the Missing Models dialog cannot list it")
        elif models is not None or kind.endswith("Loader") or ("model" in kind.lower() and "load" in kind.lower()):
            errors.append(f"{label}: loader has no verified model manifest")
    if not any(c.startswith("BP3D_") for c in seen_classes):
        errors.append("workflow does not contain any BP3D_* nodes")

    links = {}
    for link in graph["links"]:
        identifier, source, out_idx, target, in_idx, kind = link
        if type(identifier) is not int or identifier < 1 or identifier in links:
            errors.append(f"invalid or duplicate link id {identifier!r}")
            continue
        links[identifier] = (source, out_idx, target, in_idx)
        if source not in actual or target not in actual:
            errors.append(f"link {identifier}: dangling node reference")
            continue
        outputs, inputs = actual[source].get("outputs", []), actual[target].get("inputs", [])
        if not (type(out_idx) is int and type(in_idx) is int and 0 <= out_idx < len(outputs) and 0 <= in_idx < len(inputs)):
            errors.append(f"link {identifier}: dangling socket index")
            continue
        output, socket = outputs[out_idx], inputs[in_idx]
        if not (compatible(output["type"], kind) and compatible(kind, socket["type"])
                and compatible(output["type"], socket["type"])):
            errors.append(f"link {identifier}: incompatible types {output['type']!r}, {kind!r}, {socket['type']!r}")
    for identity, node in actual.items():
        for slot, port in enumerate(node.get("inputs", [])):
            identifier = port.get("link")
            expected = {key for key, link in links.items() if link[2:] == (identity, slot)}
            if expected != ({identifier} if identifier is not None else set()):
                errors.append(f"{identity} input {port['name']!r}: dangling or conflicting link reference")
        for slot, port in enumerate(node.get("outputs", [])):
            expected = {key for key, link in links.items() if link[:2] == (identity, slot)}
            identifiers = port.get("links") or []
            if expected != set(identifiers) or len(identifiers) != len(expected):
                errors.append(f"{identity} output {port['name']!r}: dangling or conflicting link reference")
    for key, values in (("last_node_id", actual), ("last_link_id", links)):
        if type(graph.get(key)) is not int or graph[key] < max(values, default=0):
            errors.append(f"{key} is missing or lower than an existing id")
    if missing_models is not None:
        missing_models.extend(dict.fromkeys(found_missing))
    return list(dict.fromkeys(errors))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workflow", nargs="?", type=Path, default=WORKFLOW)
    parser.add_argument("--live-url", help="ComfyUI base URL, e.g. http://127.0.0.1:8188")
    args = parser.parse_args(argv)
    missing_models = []
    try:
        with args.workflow.open(encoding="utf-8") as file:
            graph = json.load(file)
        live = None
        if args.live_url:
            with urlopen(f"{args.live_url.rstrip('/')}/object_info", timeout=15) as response:
                live = json.load(response)
            if not isinstance(live, dict) or not live:
                raise ValueError("live /object_info did not return a node registry")
        errors = validate(graph, live, missing_models)
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1
    nodes = sum(node["type"] not in NOTES for node in graph["nodes"])
    mode = "offline + live /object_info" if live is not None else "offline"
    print(f"PASS ({mode}): {nodes} executable nodes, {len(graph['links'])} links, "
          f"{len(graph['nodes']) - nodes} frontend annotations")
    for label, widget, name in missing_models:
        print(f"NOT INSTALLED (offered by the Missing Models dialog): {label} {widget}={name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
