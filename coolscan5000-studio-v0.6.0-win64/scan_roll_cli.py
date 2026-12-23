from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import nkscan
import numpy as np
import tifffile

ROOT_DIR = Path(__file__).resolve().parent


def parse_frame_selection(spec: str, total: int) -> list[int]:
    spec = spec.strip().lower()
    if spec in ("", "all", "*"):
        return list(range(1, total + 1))
    result: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a_s, b_s = part.split("-", 1)
            a, b = int(a_s.strip()), int(b_s.strip())
            if a > b:
                a, b = b, a
            for idx in range(a, b + 1):
                if 1 <= idx <= total:
                    result.add(idx)
        else:
            idx = int(part)
            if 1 <= idx <= total:
                result.add(idx)
    if not result:
        raise ValueError(f"帧号范围 '{spec}' 在 1..{total} 内无有效帧")
    return sorted(result)


def make_progress_printer(label: str, min_interval_sec: float = 2.0):
    """Build a throttled nkscan progress callback: (phase, pass_number, bytes_done, bytes_total) -> bool."""
    state: dict[str, object] = {"t_start": time.perf_counter(), "t_last": 0.0, "key": None}

    def on_progress(phase: str, pass_number: int, bytes_done: int, bytes_total: int) -> bool:
        now = time.perf_counter()
        key = (phase, pass_number)
        key_changed = key != state["key"]
        finished = bytes_total > 0 and bytes_done >= bytes_total
        t_last = float(state["t_last"])  # type: ignore[arg-type]
        if not (key_changed or finished or (now - t_last) >= min_interval_sec):
            return True
        state["key"] = key
        state["t_last"] = now
        elapsed = now - float(state["t_start"])  # type: ignore[arg-type]
        mb_done = bytes_done / (1024.0 * 1024.0)
        if bytes_total > 0:
            pct = 100.0 * bytes_done / bytes_total
            mb_total = bytes_total / (1024.0 * 1024.0)
            rate = (mb_done / elapsed) if elapsed > 0.2 else 0.0
            print(
                f"    [{label}] phase={phase} pass={pass_number} | {pct:5.1f}% "
                f"({mb_done:.1f}/{mb_total:.1f} MB) | {rate:.2f} MB/s | {elapsed:.1f}s",
                flush=True,
            )
        else:
            print(
                f"    [{label}] phase={phase} pass={pass_number} | {mb_done:.1f} MB | {elapsed:.1f}s",
                flush=True,
            )
        return True

    return on_progress


def main() -> None:
    parser = argparse.ArgumentParser(description="Coolscan 5000 Studio CLI scanner (via nkscan)")
    parser.add_argument("--roll-name", type=str, default="roll_01", help="Folder name under scans/")
    parser.add_argument("--out-dir", type=Path, default=None, help="Explicit output directory")
    parser.add_argument(
        "--film",
        choices=["negative", "negative_raw", "positive", "mono"],
        default="negative",
        help="negative_raw = 负片正扫 (硬件负片LED模拟增益平衡橙罩 + 保存未反相16-bit线性原片)",
    )
    parser.add_argument(
        "--raw-positive-led",
        action="store_true",
        help="配合 --film negative_raw 使用硬件正片LED测光(不平衡橙罩，类似传统VueScan/SilverFast HDR RAW)",
    )
    parser.add_argument("--format", type=str, default=None, help="Film format: 135, half, etc. (default: auto)")
    parser.add_argument("--frames", type=str, default="all", help="all, 1, 1-5, or 1,3,5")
    parser.add_argument("--dpi", type=int, default=4000)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--no-ir", action="store_true", help="Disable infrared dust channel")
    parser.add_argument("--lock-ae", action="store_true", help="Lock exposures from the first scanned frame")
    parser.add_argument("--no-eject", action="store_true", help="Keep film inside scanner after scanning")
    parser.add_argument("--resume", action="store_true", help="Reuse cached frame discovery if present")
    parser.add_argument("--eject-only", action="store_true", help="Only eject loaded film and exit")
    parser.add_argument(
        "--log-level",
        choices=["off", "error", "warn", "info", "debug", "trace"],
        default="debug",
        help="nkscan diagnostic log level written to <roll_dir>/nkscan_debug.log",
    )
    args = parser.parse_args()

    devices = nkscan.list_devices()
    if not devices:
        raise SystemExit("错误：未检测到 Nikon Coolscan 扫描仪。请检查电源、USB 连接及 WinUSB 驱动（可先运行 check_scanner.bat）。")

    dev = devices[0]
    print(f"[nkscan] 已发现设备: {dev}", flush=True)

    if args.eject_only:
        with nkscan.Session.open(dev) as session:
            did = session.eject()
            print(f"[nkscan] 退片完成 (acted={did})", flush=True)
        return

    roll_dir: Path = args.out_dir or (ROOT_DIR / "scans" / args.roll_name)
    roll_dir.mkdir(parents=True, exist_ok=True)
    log_path = roll_dir / "nkscan_debug.log"
    if args.log_level != "off" and hasattr(nkscan, "init_logging"):
        try:
            nkscan.init_logging(args.log_level, str(log_path))
            print(f"[nkscan] 诊断日志已开启 ({args.log_level}): {log_path}", flush=True)
        except Exception as exc:
            print(f"[nkscan] 警告：开启诊断日志失败: {exc}", flush=True)
    cache_path = roll_dir / "roll_discovery.bin"
    use_ir = (not args.no_ir) and (args.film != "mono")
    samples = max(1, min(16, int(args.samples)))
    if args.film == "negative_raw":
        hw_film = "positive" if args.raw_positive_led else "negative"
        print(
            f"[负片正扫] 存储=未反相 16-bit 线性原片 | 硬件LED测光={hw_film}"
            f"{' (正片均衡灯)' if args.raw_positive_led else ' (负片增益平衡橙罩，暗部噪点最低)'}",
            flush=True,
        )
    else:
        hw_film = args.film

    with nkscan.Session.open(dev) as session:
        caps = session.capabilities
        print(f"[nkscan] {caps.vendor} {caps.product} (fw={getattr(caps, 'revision', '?')}, max_frames={caps.max_frames}, optical_dpi={caps.optical_dpi})", flush=True)
        if not session.media_loaded():
            print("[nkscan] 正在进片…", flush=True)
            session.load()

        disc = None
        if args.resume and cache_path.exists():
            try:
                disc = session.resume_frames(cache_path.read_bytes(), film=hw_film, format=args.format)
                print(f"[nkscan] 已复用帧检测缓存: {len(disc.frames)} 帧", flush=True)
            except Exception:
                disc = None

        if disc is None:
            print(f"[nkscan] 正在预扫识别画幅 (film={args.film}, hw_film={hw_film}, format={args.format or 'auto'})…", flush=True)
            disc = session.discover_frames(
                film=hw_film,
                format=args.format,
                progress=make_progress_printer("预扫"),
            )
            cache_path.write_bytes(disc.cache)
            thumb_w, thumb_h = 0, 0
            if disc.thumbnail is not None:
                th = disc.thumbnail
                thumb_arr = np.stack([th["red"], th["green"], th["blue"]], axis=-1)
                tifffile.imwrite(str(roll_dir / "contact_sheet_thumb.tiff"), thumb_arr, photometric="rgb")
                thumb_h, thumb_w = int(thumb_arr.shape[0]), int(thumb_arr.shape[1])
            try:
                col_addrs = getattr(disc, "column_addresses", None)
                frames_list = [tuple(int(v) for v in f) for f in disc.frames]
                max_b = max((f[2] for f in frames_list), default=1) or 1
                spans = []
                for idx_f, rect_f in enumerate(frames_list, 1):
                    t_f, l_f, b_f, r_f = rect_f
                    if col_addrs and len(col_addrs) >= 2 and thumb_w > 0:
                        x0 = 0
                        while x0 < len(col_addrs) and col_addrs[x0] < t_f:
                            x0 += 1
                        x1 = x0
                        while x1 < len(col_addrs) and col_addrs[x1] < b_f:
                            x1 += 1
                        x0 = max(0, min(thumb_w - 1, x0))
                        x1 = max(x0 + 1, min(thumb_w, x1))
                    else:
                        x0 = max(0, min(max(0, thumb_w - 1), int(round(t_f * thumb_w / max_b)))) if thumb_w else 0
                        x1 = max(x0 + 1, min(thumb_w, int(round(b_f * thumb_w / max_b)))) if thumb_w else 0
                    spans.append({"frame_index": idx_f, "rect": [t_f, l_f, b_f, r_f], "thumb_x0": x0, "thumb_x1": x1})
                meta = {
                    "film": args.film,
                    "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "frame_count": len(frames_list),
                    "base_density": [float(v) for v in disc.base_density] if disc.base_density is not None else None,
                    "thumb_width": thumb_w,
                    "thumb_height": thumb_h,
                    "frames": spans,
                }
                (roll_dir / "prescan_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
            except Exception as exc:
                print(f"[nkscan] 警告：写入 prescan_meta.json 失败: {exc}", flush=True)

        total = len(disc.frames)
        print(f"[nkscan] 共检测到 {total} 帧", flush=True)
        if total == 0:
            raise SystemExit("未检测到有效画幅，请确认底片已正确装入。")

        selected = parse_frame_selection(args.frames, total)
        print(f"[nkscan] 计划扫描帧号: {selected} | DPI={args.dpi} | samples={samples}x | IR={use_ir} | lock_ae={args.lock_ae}", flush=True)

        locked_exposures = None
        t_roll = time.perf_counter()
        for pos, fi in enumerate(selected, 1):
            rect = disc.frames[fi - 1]
            kwargs = {
                "film": hw_film,
                "format": args.format,
                "base_density": disc.base_density,
                "dpi": args.dpi,
                "samples": samples,
                "infrared": use_ir,
            }
            if locked_exposures is not None:
                kwargs["exposures"] = locked_exposures

            t0 = time.perf_counter()
            if samples >= 4:
                print(
                    f"[{pos}/{len(selected)}] 正在扫描第 {fi} 帧 (4000 DPI · {samples}x 采样 · IR={use_ir})…"
                    f"（多采样单帧通常需约 {samples:.0f}~{samples * 1.25:.1f} 分钟，下方将实时刷新进度）",
                    flush=True,
                )
            else:
                print(f"[{pos}/{len(selected)}] 正在扫描第 {fi} 帧 (DPI={args.dpi} · {samples}x · IR={use_ir})…", flush=True)
            kwargs["progress"] = make_progress_printer(f"第{fi}帧")
            result = session.scan_frame(rect, **kwargs)
            colors = result.colors
            rgb_arr = np.stack([colors["red"], colors["green"], colors["blue"]], axis=-1)
            rgb_path = roll_dir / f"scan_{fi}.tiff"
            tifffile.imwrite(str(rgb_path), rgb_arr, photometric="rgb")
            ir_arr = getattr(result, "ir", None)
            if ir_arr is None:
                ir_arr = colors.get("infrared")
            if use_ir and ir_arr is not None:
                ir_path = roll_dir / f"scan_{fi}_IR.tiff"
                tifffile.imwrite(str(ir_path), ir_arr)
            elif use_ir:
                print(f"  [警告] 本帧已请求红外通道，但 nkscan 未返回 IR 平面！", flush=True)

            exp_info = getattr(result, "exposures", None)
            if args.lock_ae and locked_exposures is None and exp_info is not None:
                locked_exposures = exp_info
                print(f"[nkscan] 已锁定整卷曝光参数: {locked_exposures}", flush=True)

            if exp_info is not None:
                try:
                    (roll_dir / f"scan_{fi}_exposures.json").write_text(
                        json.dumps({str(k): v for k, v in exp_info.items()}, indent=2), encoding="utf-8"
                    )
                except Exception:
                    pass

            dt = time.perf_counter() - t0
            ir_status = f"{ir_arr.shape[1]}x{ir_arr.shape[0]}" if (use_ir and ir_arr is not None) else ("OFF" if not use_ir else "MISSING")
            print(
                f"  -> 完成 {rgb_arr.shape[1]}x{rgb_arr.shape[0]} | IR={ir_status} | focus={result.focus_position} | "
                f"complete={result.complete} | 耗时 {dt:.1f}s",
                flush=True,
            )

        if args.film == "negative_raw":
            state_path = roll_dir / "studio_state.json"
            st = json.loads(state_path.read_text(encoding="utf-8-sig")) if state_path.exists() else {}
            st["roll_film_type"] = "negative_raw"
            state_path.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")
            print("[负片正扫] 已写入 studio_state.json (roll_film_type=negative_raw)，打开暗房即可查看线性原片或一键切到实时反相！", flush=True)

        if not args.no_eject:
            print("[nkscan] 正在自动退片…", flush=True)
            session.eject()
        else:
            print("[nkscan] 已按 --no-eject 保留胶卷在机内（退片请运行 eject_film.bat）", flush=True)

        print(f"[nkscan] 全部扫描完成，总耗时 {time.perf_counter() - t_roll:.1f}s | 输出目录: {roll_dir}", flush=True)


if __name__ == "__main__":
    main()
