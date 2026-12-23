from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import tifffile
import torch

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR / "gpu-engine"))

import rgbi_cuda_pipeline as pipe  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic Vision3 5207 RGBI demo roll")
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "scans" / "demo_roll")
    parser.add_argument("--force", action="store_true", help="Overwrite existing demo scan_1.tiff")
    parser.add_argument("--width", type=int, default=0, help="Override width (0 = auto by GPU/CPU)")
    parser.add_argument("--height", type=int, default=0, help="Override height (0 = auto by GPU/CPU)")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rgb_path = out_dir / "scan_1.tiff"
    ir_path = out_dir / "scan_1_IR.tiff"

    if rgb_path.exists() and ir_path.exists() and not args.force:
        print(f"[Demo] 演示样本已存在: {rgb_path}")
        return

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    w = args.width or (5780 if use_cuda else 2400)
    h = args.height or (3900 if use_cuda else 1600)

    print(f"[Demo] 正在 {device} 上生成合成橙色色罩负片 ({w}x{h}, 含点状灰尘 / 斜向划痕 / IR 亚像素偏移)...")
    rgbi = pipe.generate_synthetic_5000ed_negative(h=h, w=w, device=device)
    arr = (
        (rgbi.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0) * 65535.0)
        .round()
        .to(torch.uint16)
        .cpu()
        .numpy()
    )
    rgb = np.ascontiguousarray(arr[:, :, :3])
    ir = np.ascontiguousarray(arr[:, :, 3])

    tifffile.imwrite(str(rgb_path), rgb, photometric="rgb")
    tifffile.imwrite(str(ir_path), ir)
    print(f"[Demo] 已写入: {rgb_path}")
    print(f"[Demo] 已写入: {ir_path}")


if __name__ == "__main__":
    main()
