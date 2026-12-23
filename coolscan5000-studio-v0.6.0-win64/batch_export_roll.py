from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import tifffile
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "gpu-engine"))

import rgbi_cuda_pipeline as pipe  # noqa: E402

DIGITS = {
    "0": ["111", "101", "101", "101", "111"],
    "1": ["010", "110", "010", "010", "111"],
    "2": ["111", "001", "111", "100", "111"],
    "3": ["111", "001", "111", "001", "111"],
    "4": ["101", "101", "111", "001", "001"],
    "5": ["111", "100", "111", "001", "111"],
    "6": ["111", "100", "111", "101", "111"],
    "7": ["111", "001", "001", "010", "010"],
    "8": ["111", "101", "111", "101", "111"],
    "9": ["111", "101", "111", "001", "111"],
}


def draw_label(canvas: np.ndarray, text: str, x0: int, y0: int, scale: int = 3) -> None:
    for ci, ch in enumerate(text):
        pat = DIGITS.get(ch)
        if not pat:
            continue
        for r, row in enumerate(pat):
            for c, bit in enumerate(row):
                if bit == "1":
                    y = y0 + r * scale
                    x = x0 + (ci * 4 + c) * scale
                    canvas[y : y + scale, x : x + scale] = [240, 165, 0]


def _resolve_default_roll_dir() -> Path:
    scans_root = ROOT_DIR / "scans"
    preferred = scans_root / "default_roll"
    if preferred.exists() and any(preferred.glob("scan_*.tif*")):
        return preferred
    if scans_root.exists():
        candidates = [
            d
            for d in scans_root.iterdir()
            if d.is_dir() and any(p.name.startswith("scan_") and p.suffix.lower() in {".tif", ".tiff"} and "_IR" not in p.name for p in d.iterdir() if p.is_file())
        ]
        if candidates:
            candidates.sort(key=lambda d: d.stat().st_mtime, reverse=True)
            return candidates[0]
    return preferred


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-process a scanned roll on GPU/CPU with optional big-lama")
    parser.add_argument("--roll-dir", type=Path, default=None, help="Input roll folder (defaults to latest roll in scans/)")
    parser.add_argument("--export-dir", type=Path, default=None, help="Output folder (defaults to exports/<roll_name>)")
    parser.add_argument("--profile", choices=list(pipe.FILM_PROFILES.keys()), default="vision3_5207")
    parser.add_argument("--mode", choices=["negative", "negative_raw"], default="negative", help="negative_raw = 保留橙罩未反相16-bit线性正扫归档")
    parser.add_argument("--crop-inset", type=int, default=8)
    parser.add_argument("--no-lama", action="store_true")
    parser.add_argument("--defect-threshold", type=float, default=0.30)
    args = parser.parse_args()

    roll_dir: Path = args.roll_dir or _resolve_default_roll_dir()
    export_dir: Path = args.export_dir or (ROOT_DIR / "exports" / roll_dir.name)
    export_dir.mkdir(parents=True, exist_ok=True)

    profile = pipe.FILM_PROFILES[args.profile]
    grade = pipe.GradeParams.from_profile(profile)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Discover all scan_<N>.tiff frames sorted numerically
    frame_ids: list[int] = []
    for p in roll_dir.iterdir():
        if p.name.startswith("scan_") and p.name.endswith(".tiff") and "_IR" not in p.name and "thumb" not in p.name:
            try:
                frame_ids.append(int(p.stem.split("_")[1]))
            except (IndexError, ValueError):
                pass
    frame_ids.sort()
    if not frame_ids:
        raise SystemExit(f"No scan_<N>.tiff frames found in {roll_dir}")

    rotations: dict[int, int] = {}
    state_path = roll_dir / "studio_state.json"
    if state_path.exists():
        try:
            st = json.loads(state_path.read_text(encoding="utf-8"))
            rotations = {int(k): int(v) % 360 for k, v in st.get("rotations", {}).items()}
        except Exception:
            pass

    # Pass 1: compute exposure-invariant roll-median d_black / d_white (each frame uses its own rebate T_base)
    sample_step = max(1, len(frame_ids) // 9)
    sample_ids = frame_ids[::sample_step]
    d_blacks, d_whites = [], []
    for fi in sample_ids:
        rp = roll_dir / f"scan_{fi}.tiff"
        ip = roll_dir / f"scan_{fi}_IR.tiff"
        if not ip.exists():
            continue
        rgbi = pipe.load_rgbi_to_pinned_tensor(rp, ir_path=ip).to(device, non_blocking=True)
        rgb, ir = rgbi[:, :3], rgbi[:, 3:4]
        bounds, rbase = pipe.detect_frame_geometry_cuda(rgb, ir)
        anc = pipe.compute_negative_density_anchors(rgb, profile, bounds, base_rgb_override=rbase)
        d_blacks.append(anc["d_black"])
        d_whites.append(anc["d_white"])
        del rgbi, rgb, ir

    roll_d_black = [round(float(v), 4) for v in np.median(np.array(d_blacks), axis=0)]
    roll_d_white = [round(float(v), 4) for v in np.median(np.array(d_whites), axis=0)]
    print(f"ROLL_ANCHORS ({len(sample_ids)} sampled): d_black={roll_d_black} d_white={roll_d_white}", flush=True)

    t_all = time.perf_counter()
    thumbs: list[np.ndarray] = []
    summary: list[dict] = []

    for fi in frame_ids:
        rp = roll_dir / f"scan_{fi}.tiff"
        ip = roll_dir / f"scan_{fi}_IR.tiff"
        has_ir = ip.exists()

        t0 = time.perf_counter()
        rgbi = pipe.load_rgbi_to_pinned_tensor(rp, ir_path=ip if has_ir else None).to(device, non_blocking=True)
        rgb, ir = rgbi[:, :3], rgbi[:, 3:4]
        bounds, rbase = pipe.detect_frame_geometry_cuda(rgb, ir)
        if has_ir:
            ir_al, shift = pipe.align_ir_subpixel_cuda(rgb, ir, bounds)
            mask, tau, lmeta = pipe.build_dust_mask_cuda(
                rgb, ir_al, bounds, defect_threshold=args.defect_threshold
            )
            rgb_clean, lama_tiles = pipe.inpaint_with_grain_cuda(
                rgb, mask, use_lama=(not args.no_lama)
            )
        else:
            ir_al, shift = ir, (0.0, 0.0)
            mask = torch.zeros_like(ir)
            tau = torch.zeros_like(ir)
            lmeta = {}
            rgb_clean, lama_tiles = rgb, 0

        if rbase is not None:
            t_base = list(rbase)
        else:
            anc_f = pipe.compute_negative_density_anchors(rgb_clean, profile, bounds)
            t_base = anc_f["t_base"]
        if args.mode == "negative_raw":
            anchors = None
            pos_srgb = rgb_clean.clamp(0.0, 1.0)
            out_suffix = "neg_positive_raw_16bit.tif"
        else:
            anchors = {"t_base": t_base, "d_black": roll_d_black, "d_white": roll_d_white}
            pos_srgb, _ = pipe.invert_negative_cuda(
                rgb_clean, profile, bounds, anchors_override=anchors, grade=grade
            )
            out_suffix = "positive_16bit.tif"
        if device.type == "cuda":
            torch.cuda.synchronize()
        gpu_ms = (time.perf_counter() - t0) * 1000.0

        y0, y1, x0, x1 = bounds
        ins = args.crop_inset
        cy0, cy1 = min(y0 + ins, y1 - 64), max(y1 - ins, y0 + ins + 64)
        cx0, cx1 = min(x0 + ins, x1 - 64), max(x1 - ins, x0 + ins + 64)

        out_u16 = (
            (pos_srgb[0, :, cy0:cy1, cx0:cx1].permute(1, 2, 0).clamp(0.0, 1.0) * 65535.0)
            .round()
            .to(torch.uint16)
            .cpu()
            .numpy()
        )
        mask_u8 = (
            (mask[0, 0, cy0:cy1, cx0:cx1].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()
        )

        rot = rotations.get(fi, 0)
        if rot:
            k = -(rot // 90)
            out_u16 = np.ascontiguousarray(np.rot90(out_u16, k=k))
            mask_u8 = np.ascontiguousarray(np.rot90(mask_u8, k=k))

        th_src = pipe.linear_to_srgb(pos_srgb) if args.mode == "negative_raw" else pos_srgb
        th_t = F.interpolate(th_src[:, :, cy0:cy1, cx0:cx1], size=(236, 360), mode="area")
        th_u8 = (th_t.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()
        cell = np.full((240, 364, 3), 18, dtype=np.uint8)
        if rot in (90, 270):
            rot_t = np.rot90(th_u8, k=-(rot // 90))
            rh, rw = rot_t.shape[:2]
            sc = min(232 / rh, 356 / rw)
            nh, nw = int(rh * sc), int(rw * sc)
            rt = F.interpolate(
                torch.from_numpy(rot_t.astype(np.float32)).permute(2, 0, 1).unsqueeze(0),
                size=(nh, nw),
                mode="area",
            )
            yo, xo = (240 - nh) // 2, (364 - nw) // 2
            cell[yo : yo + nh, xo : xo + nw] = rt.squeeze(0).permute(1, 2, 0).round().to(torch.uint8).numpy()
        else:
            cell[2:238, 2:362] = th_u8
        cell[6:28, 6:42] = (cell[6:28, 6:42].astype(np.float32) * 0.35).astype(np.uint8)
        draw_label(cell, f"{fi:02d}", 10, 10, scale=3)
        thumbs.append(cell)

        tif_path = export_dir / f"frame_{fi:02d}_{out_suffix}"
        mask_path = export_dir / f"frame_{fi:02d}_ir_mask.tif"
        meta_path = export_dir / f"frame_{fi:02d}_recipe.json"
        tifffile.imwrite(str(tif_path), out_u16, photometric="rgb")
        tifffile.imwrite(str(mask_path), mask_u8)

        active_cov = float((mask[:, :, y0:y1, x0:x1] > 0.25).float().mean().item() * 100.0)
        r2_val = lmeta.get("r2")
        rec = {
            "frame_index": fi,
            "exported_shape": list(out_u16.shape),
            "active_bounds_xyxy": [x0, y0, x1, y1],
            "rotation": rot,
            "rebate_film_base_rgb": list(rbase) if rbase else None,
            "anchors": anchors,
            "dye_leakage_r2": r2_val,
            "ir_shift_px": {"dx": round(shift[0], 3), "dy": round(shift[1], 3)},
            "dust_pct": round(active_cov, 4),
            "lama_tiles": lama_tiles,
            "process_ms": round(gpu_ms, 1),
        }
        meta_path.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
        summary.append(rec)
        print(
            f"[{fi:02d}/{len(frame_ids)}] {out_u16.shape[1]}x{out_u16.shape[0]} "
            f"dust={active_cov:.2f}% lama={lama_tiles} r2={r2_val} t={gpu_ms:.0f}ms",
            flush=True,
        )
        del rgbi, rgb, ir, ir_al, mask, tau, rgb_clean, pos_srgb

    cols = 6
    rows = (len(thumbs) + cols - 1) // cols
    sheet = np.full((rows * 240, cols * 364, 3), 12, dtype=np.uint8)
    for idx, cell in enumerate(thumbs):
        r, c = divmod(idx, cols)
        sheet[r * 240 : (r + 1) * 240, c * 364 : (c + 1) * 364] = cell
    sheet_path = export_dir / f"roll_contact_sheet_{len(thumbs)}.png"
    pipe._write_png_rgb8(sheet_path, sheet)

    sum_path = export_dir / "roll_summary.json"
    sum_path.write_text(
        json.dumps(
            {
                "count": len(summary),
                "profile": args.profile,
                "roll_d_black": roll_d_black,
                "roll_d_white": roll_d_white,
                "total_elapsed_s": round(time.perf_counter() - t_all, 1),
                "frames": summary,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"ALL_DONE in {time.perf_counter() - t_all:.1f}s | count={len(summary)} | sheet={sheet_path}")


if __name__ == "__main__":
    main()
