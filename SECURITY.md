# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `v2.x` (`main`) | Yes |
| `v1.x` | Security fixes only |

## Supply-Chain & Runtime Guarantees

`ComfyUI-BluePhaze24x7-3DForge` follows ComfyUI and Comfy Registry safety best practices:

- **No import-time side effects:** Importing `__init__.py` never executes `pip`, `git clone`, shell commands, or network requests.
- **Opt-in model downloads only:** All model weights are declared via standard ComfyUI `properties.models` metadata (for ComfyUI's native **Missing Models** dialog) or fetched only when you explicitly run `python scripts/preflight_check.py --download-models`.
- **Commercial-safe model manifest:** Workflow validation (`scripts/validate_workflow.py`) actively blocks `Hunyuan`, `Non-Commercial`, and `Geo-Restricted` model identifiers.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report security issues privately using **GitHub Security Advisories** (**Security → Advisories → Report a vulnerability** on this repository), including:

1. Affected file(s) or workflow template(s)
2. Reproduction steps or proof-of-concept
3. Potential impact
