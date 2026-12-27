"""Opt-in preflight & model-setup helper for BluePhaze24x7 3D Forge.

Checks Python packages, optional third-party custom nodes, and commercial-safe
model weights against a ComfyUI installation without modifying startup behavior.
Model downloads only run when --download-models is explicitly passed.
"""

import argparse
import importlib.util
import sys
import urllib.error
import urllib.request
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from validate_workflow import SELF_PROVISIONED, model_manifest  # noqa: E402

TRELLIS2_MODELS = {
    "trellis_2_int8_convrot.safetensors",
    "pixal3d_int8_convrot.safetensors",
    "trellis_2_shape_vae_bf16.safetensors",
    "trellis_2_texture_vae_bf16.safetensors",
    "dino_v3_L_naf_fp32.safetensors",
    "birefnet.safetensors",
    "moge_2_vitl_normal_fp16.safetensors",
}

DIRECT3DV3_MODELS = {
    "flux-2-klein-base-4b.safetensors",
    "qwen_3_4b_fp4_flux2.safetensors",
    "flux2-vae.safetensors",
    "direct3d_v3_1.1_512_int8_convrot.safetensors",
    "direct3d_v3_1.1_1024_int8_convrot.safetensors",
    "dino_v3_vit_h_bf16.safetensors",
    "birefnet.safetensors",
    "marigold-iid-appearance-v1-1_unet_fp16.safetensors",
    "marigold-iid-appearance-v1-1_vae_fp16.safetensors",
    "marigold-iid-appearance-v1-1_text_encoder_fp16.safetensors",
}


def detect_comfy_dir(explicit_dir: str | None) -> Path | None:
    if explicit_dir:
        return Path(explicit_dir).expanduser().resolve()
    for candidate in (ROOT, *ROOT.parents):
        if (candidate / "models").is_dir() and (candidate / "custom_nodes").is_dir():
            return candidate
    return None


def has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def select_models(workflow: str) -> list[dict]:
    allowed = set()
    if workflow in ("trellis2", "all"):
        allowed |= TRELLIS2_MODELS
    if workflow in ("direct3dv3", "all"):
        allowed |= DIRECT3DV3_MODELS

    seen = set()
    selected = []
    for loader, groups in model_manifest().items():
        if loader in SELF_PROVISIONED:
            continue
        for entries in groups:
            for entry in entries:
                key = (entry["directory"], entry["name"])
                if entry["name"] in allowed and key not in seen:
                    seen.add(key)
                    selected.append(entry)
    return selected


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "BluePhaze24x7-3DForge-Preflight/2.0"})
    print(f"  Downloading {dest.name} -> {dest}")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = min(100, int(downloaded * 100 / total))
                    print(f"\r    {pct:3d}% ({downloaded // (1024 * 1024)} / {total // (1024 * 1024)} MiB)", end="", flush=True)
            if total > 0:
                print()
        tmp.replace(dest)
    except (urllib.error.URLError, OSError) as exc:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to download {url}: {exc}") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Preflight check (and optional model download) for BluePhaze24x7 3D Forge v2.0."
    )
    parser.add_argument(
        "--comfy-dir",
        help="Path to your ComfyUI root directory (auto-detected when installed under ComfyUI/custom_nodes).",
    )
    parser.add_argument(
        "--workflow",
        choices=("trellis2", "direct3dv3", "all"),
        default="all",
        help="Which v2.0 workflow dependencies and models to check (default: all).",
    )
    parser.add_argument(
        "--download-models",
        action="store_true",
        help="Opt-in: download missing .safetensors weights into <comfy-dir>/models/.",
    )
    args = parser.parse_args(argv)

    missing_count = 0
    print("== BluePhaze24x7 3D Forge v2.0 — Preflight Check ==")

    py_ok = sys.version_info >= (3, 10)
    print(f"[{'PASS' if py_ok else 'FAIL'}] Python {sys.version.split()[0]} (requires >= 3.10)")
    if not py_ok:
        missing_count += 1

    core_pkgs = ("torch", "numpy", "PIL", "trimesh", "pygltflib")
    opt_pkgs = ("diffusers", "accelerate", "transformers", "safetensors") if args.workflow in ("direct3dv3", "all") else ()

    for pkg in core_pkgs:
        ok = has_module(pkg)
        print(f"[{'PASS' if ok else 'MISS'}] Python package: {pkg}")
        if not ok:
            missing_count += 1

    for pkg in opt_pkgs:
        ok = has_module(pkg)
        print(f"[{'PASS' if ok else 'MISS'}] Direct3D-V3 / Marigold package: {pkg}")
        if not ok:
            missing_count += 1

    comfy_dir = detect_comfy_dir(args.comfy_dir)
    if comfy_dir is None:
        print("[WARN] ComfyUI root not detected. Pass --comfy-dir <path-to-ComfyUI> to verify custom_nodes and models.")
        return 1 if missing_count else 0

    print(f"[INFO] ComfyUI root: {comfy_dir}")

    if args.workflow in ("direct3dv3", "all"):
        vecshape_dir = comfy_dir / "custom_nodes" / "ComfyUI-VecShape"
        ok = vecshape_dir.is_dir()
        print(f"[{'PASS' if ok else 'MISS'}] Custom node: ComfyUI-VecShape ({vecshape_dir})")
        if not ok:
            missing_count += 1
            print("       Install via ComfyUI Manager or: git clone https://github.com/wushuang98/ComfyUI-VecShape")
        print("[INFO] VecShape weights (~17 GB) self-provision into ComfyUI/models/vecshape/ on first run.")

    models = select_models(args.workflow)
    for entry in models:
        dest = comfy_dir / "models" / entry["directory"] / entry["name"]
        if dest.is_file():
            print(f"[PASS] Model: {entry['directory']}/{entry['name']}")
            continue

        if args.download_models:
            try:
                download_file(entry["url"], dest)
                print(f"[PASS] Downloaded: {entry['directory']}/{entry['name']}")
            except RuntimeError as exc:
                print(f"[FAIL] {exc}")
                missing_count += 1
        else:
            print(f"[MISS] Model: {entry['directory']}/{entry['name']}")
            missing_count += 1

    if missing_count:
        print(f"\nPreflight finished with {missing_count} missing item(s).")
        if not args.download_models:
            print(f"Tip: run with --comfy-dir \"{comfy_dir}\" --download-models to fetch missing weights,")
            print("     or open the workflow in ComfyUI and click Download in the Missing Models dialog.")
        return 1

    print("\nAll preflight checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
