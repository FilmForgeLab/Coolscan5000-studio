# Third-Party Notices

This distribution package bundles only the first-party Python/HTML source files and the read-only `bin/coolscan-usb.exe` diagnostic binary (statically linking vendored `libusb`). All Python dependencies and optional AI weights are downloaded directly by the user from their official upstream sources via `scripts/setup.ps1` and `scripts/download_lama.ps1`.

| Component | Purpose | License | Upstream Source |
| --- | --- | --- | --- |
| `activexray/nkscan` | L1 Nikon Coolscan USB/SCSI driver & Python bindings (installed by `setup.ps1`) | MIT OR Apache-2.0 | https://github.com/activexray/nkscan |
| `kevihiiin/Nikon-Coolscan-RE` | Protocol reference documentation used during development | Refer to upstream repository | https://github.com/kevihiiin/Nikon-Coolscan-RE |
| `libusb` (via Rust `rusb` vendored feature) | Cross-platform USB backend statically linked inside `bin/coolscan-usb.exe` | LGPL-2.1 | https://github.com/libusb/libusb |
| `PyTorch` | GPU/CPU tensor pipeline (installed by `setup.ps1`) | BSD-3-Clause | https://pytorch.org/ |
| `big-lama.pt` (Simple LaMa Inpainting) | Optional large-scratch/hair AI inpainting weights (downloaded by `scripts/download_lama.ps1`) | Apache-2.0 | https://github.com/enesmsahin/simple-lama-inpainting |
| `uv` | Fast Python environment & package manager | MIT OR Apache-2.0 | https://github.com/astral-sh/uv |
| `Model Context Protocol Python SDK` (`mcp`) | Antigravity MCP server framework | MIT | https://github.com/modelcontextprotocol/python-sdk |
| `Starlette` / `Uvicorn` / `Pydantic` / `NumPy` / `tifffile` | Local Web UI server, schemas & 16-bit TIFF I/O | BSD-3-Clause / MIT | PyPI |
