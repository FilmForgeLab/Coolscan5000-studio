from __future__ import annotations

import json
import math
import os
import re
import struct
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

WORKSPACE_ROOT = Path(__file__).resolve().parent
GPU_ENGINE_DIR = WORKSPACE_ROOT / "gpu-engine"
if str(GPU_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(GPU_ENGINE_DIR))

import rgbi_cuda_pipeline as pipe  # noqa: E402

try:
    import tifffile
except ImportError:
    tifffile = None

try:
    import nkscan
except ImportError:
    nkscan = None


def _resolve_default_roll_dir() -> Path:
    scans_root = WORKSPACE_ROOT / "scans"
    preferred = scans_root / "default_roll"
    if preferred.exists() and any(preferred.glob("scan_*.tif*")):
        return preferred
    if scans_root.exists():
        candidates = [
            d
            for d in scans_root.iterdir()
            if d.is_dir() and any(_FRAME_FILE_RE.match(p.name) for p in d.iterdir() if p.is_file())
        ]
        if candidates:
            candidates.sort(key=lambda d: d.stat().st_mtime, reverse=True)
            return candidates[0]
    return preferred


DEFAULT_ROLL_DIR = WORKSPACE_ROOT / "scans" / "default_roll"
DEFAULT_EXPORT_DIR = WORKSPACE_ROOT / "exports" / "default_roll"
_FRAME_FILE_RE = re.compile(r"^scan_(\d+)\.tiff?$", re.IGNORECASE)


@dataclass
class FrameCache:
    frame_index: int
    rgb_path: Path
    ir_path: Path | None
    profile_key: str
    film_type: str
    defect_threshold: float
    rgbi_cpu_pinned: torch.Tensor
    ir_aligned_gpu: torch.Tensor
    base_mask_gpu: torch.Tensor
    tau_gpu: torch.Tensor
    bounds: tuple[int, int, int, int]
    leak_meta: dict[str, Any]
    ir_shift: tuple[float, float]
    anchors: dict[str, Any]
    raw_quantiles: dict[str, Any]
    rgb_clean_linear_u16: np.ndarray  # HxWx3 uint16 full-res clean linear
    rgb_dirty_linear_u16: np.ndarray  # HxWx3 uint16 full-res dirty linear
    mask_u8: np.ndarray               # HxW uint8 full-res refined mask
    erase_zones: list[dict[str, float]] = field(default_factory=list)
    add_zones: list[dict[str, float]] = field(default_factory=list)
    grade: pipe.GradeParams = field(default_factory=pipe.GradeParams)
    stats: dict[str, Any] = field(default_factory=dict)


@dataclass
class MockFrame:
    frame_index: int
    offset_mm: float
    scene_hint: str
    suggested_focus_xy: tuple[float, float]
    dynamic_range_ev: float


@dataclass
class MockScannerState:
    connected: bool = True
    adapter_model: Literal["SA-21", "MA-21", "SF-210", "NONE"] = "SA-21"
    film_loaded: bool = True
    film_stock_hint: str = "Kodak Vision3 5207 (250D)"
    jammed: bool = False
    frames: list[MockFrame] = field(
        default_factory=lambda: [
            MockFrame(1, 0.0, "日光室外人像，主体偏右", (0.62, 0.34), 8.2),
            MockFrame(2, 0.2, "建筑几何线条，逆光高反差", (0.50, 0.50), 11.4),
            MockFrame(3, -1.4, "夜景霓虹街景（存在 1.4mm 裁切偏移）", (0.48, 0.42), 12.6),
            MockFrame(4, 0.1, "室内特写，浅景深", (0.44, 0.38), 7.8),
        ]
    )


class StudioEngine:
    """Thread-safe shared core for L1 (nkscan), L2 (PyTorch CUDA/CPU), L3 (MCP), and L4 (WebGPU UI)."""

    def __init__(self, roll_dir: Path | None = None, mode: str | None = None, export_dir: Path | None = None) -> None:
        env_roll = os.environ.get("COOLSCAN_ROLL_DIR")
        self.roll_dir = Path(roll_dir) if roll_dir else (Path(env_roll) if env_roll else _resolve_default_roll_dir())
        env_export = os.environ.get("COOLSCAN_EXPORT_DIR")
        self.export_dir = Path(export_dir) if export_dir else (Path(env_export) if env_export else (WORKSPACE_ROOT / "exports" / self.roll_dir.name))
        self.mode = (mode or os.environ.get("COOLSCAN_MODE", "hardware")).strip().lower()
        self.roll_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._cache: dict[int, FrameCache] = {}
        self.grades: dict[int, dict[str, Any]] = {}
        self.roll_anchors: dict[str, Any] | None = None
        self.roll_profile_key: str = "vision3_5207"
        self.roll_film_type: str = "negative"
        self.use_lama: bool = True
        self.auto_crop: bool = True
        self.crop_inset_px: int = 8
        self.rotations: dict[int, int] = {}
        self.frame_offsets_mm: dict[int, float] = {}
        self.mock = MockScannerState()
        self._discovery_cache_bytes: bytes | None = None
        self._discovery_frames: list[tuple[int, int, int, int]] = []
        self._discovery_base_density: Any = None
        self._prescan_png_cache: dict[tuple[str, float, bool], bytes] = {}
        self._scan_job_lock = threading.Lock()
        self._scan_cancel_event = threading.Event()
        self._scan_thread: threading.Thread | None = None
        self._scan_job: dict[str, Any] = {
            "active": False,
            "kind": "idle",
            "roll_name": "",
            "phase": "",
            "pass_number": 0,
            "bytes_done": 0,
            "bytes_total": 0,
            "frame_pct": 0.0,
            "pct": 0.0,
            "rate_mb_s": 0.0,
            "elapsed_sec": 0.0,
            "frame_index": 0,
            "frame_pos": 0,
            "frame_total": 0,
            "samples": 1,
            "dpi": 4000,
            "film": "negative",
            "completed_frames": [],
            "failed_frames": [],
            "cancelled": False,
            "message": "空闲",
            "error": None,
            "updated_at": 0.0,
        }
        self._load_state_file()

    def list_rolls(self) -> list[dict[str, Any]]:
        scans_root = WORKSPACE_ROOT / "scans"
        scans_root.mkdir(parents=True, exist_ok=True)
        dirs = [d for d in scans_root.iterdir() if d.is_dir()]
        if self.roll_dir.exists() and self.roll_dir not in dirs:
            dirs.append(self.roll_dir)
        dirs.sort(key=lambda d: d.stat().st_mtime, reverse=True)
        items: list[dict[str, Any]] = []
        for d in dirs:
            cnt = sum(1 for p in d.iterdir() if p.is_file() and _FRAME_FILE_RE.match(p.name))
            has_pre = (d / "contact_sheet_thumb.tiff").exists()
            items.append({"name": d.name, "path": str(d), "frame_count": cnt, "has_prescan": has_pre, "active": d.resolve() == self.roll_dir.resolve()})
        return items

    def switch_roll(self, roll_name: str, create_if_missing: bool = True) -> dict[str, Any]:
        cleaned = roll_name.strip()
        if not cleaned or cleaned in (".", "..") or any(sep in cleaned for sep in ("/", "\\", ":", "*", "?", '"', "<", ">", "|")):
            return {"ok": False, "error": f"无效胶卷名称: {roll_name!r}（请仅使用字母、数字、下划线或短横线）"}
        target = (WORKSPACE_ROOT / "scans" / cleaned).resolve()
        scans_root = (WORKSPACE_ROOT / "scans").resolve()
        if target.parent != scans_root:
            return {"ok": False, "error": "非法路径"}
        if not target.exists():
            if not create_if_missing:
                return {"ok": False, "error": f"胶卷目录不存在: {target}"}
            target.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self.roll_dir = target
            self.export_dir = WORKSPACE_ROOT / "exports" / cleaned
            self._cache.clear()
            self.grades = {}
            self.roll_anchors = None
            self.roll_profile_key = "vision3_5207"
            self.roll_film_type = "negative"
            self.use_lama = True
            self.auto_crop = True
            self.crop_inset_px = 8
            self.rotations = {}
            self.frame_offsets_mm = {}
            self._discovery_cache_bytes = None
            self._discovery_frames = []
            self._discovery_base_density = None
            self._load_state_file()
            return {
                "ok": True,
                "active_roll": cleaned,
                "roll_dir": str(self.roll_dir),
                "export_dir": str(self.export_dir),
                "frames": self.list_frames(),
                "rolls": self.list_rolls(),
                "has_prescan": (self.roll_dir / "contact_sheet_thumb.tiff").exists(),
            }

    @property
    def state_file(self) -> Path:
        return self.roll_dir / "studio_state.json"

    def _load_state_file(self) -> None:
        if not self.state_file.exists():
            return
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            self.roll_profile_key = data.get("roll_profile_key", self.roll_profile_key)
            self.roll_film_type = data.get("roll_film_type", self.roll_film_type)
            self.roll_anchors = data.get("roll_anchors")
            self.use_lama = bool(data.get("use_lama", True))
            self.auto_crop = bool(data.get("auto_crop", True))
            self.crop_inset_px = int(data.get("crop_inset_px", 8))
            self.rotations = {int(k): int(v) % 360 for k, v in data.get("rotations", {}).items()}
            self.grades = {int(k): v for k, v in data.get("grades", {}).items()}
            self.frame_offsets_mm = {int(k): float(v) for k, v in data.get("frame_offsets_mm", {}).items()}
        except Exception:
            pass

    def _save_state_file(self) -> None:
        payload = {
            "roll_profile_key": self.roll_profile_key,
            "roll_film_type": self.roll_film_type,
            "roll_anchors": self.roll_anchors,
            "use_lama": self.use_lama,
            "auto_crop": self.auto_crop,
            "crop_inset_px": self.crop_inset_px,
            "rotations": {str(k): v for k, v in self.rotations.items()},
            "grades": {str(k): v for k, v in self.grades.items()},
            "frame_offsets_mm": {str(k): v for k, v in self.frame_offsets_mm.items()},
        }
        self.state_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # ------------------------------------------------------------------
    # L1 Scanner operations (nkscan live hardware or mock)
    # ------------------------------------------------------------------
    def scanner_status(self) -> dict[str, Any]:
        if self.mode == "mock":
            if not self.mock.connected:
                return {"ok": False, "mode": "mock", "error": "模拟设备已断开连接"}
            if self.mock.jammed:
                return {
                    "ok": False,
                    "mode": "mock",
                    "adapter_model": self.mock.adapter_model,
                    "error": "HARDWARE_FAULT: SA-21 进片阻力异常（模拟卡片），请中止扫描并人工取出底片",
                }
            return {
                "ok": True,
                "mode": "mock",
                "inquiry": {"vendor": "Nikon", "product": "LS-5000 ED", "revision": "1.03"},
                "adapter": {
                    "adapter_model": self.mock.adapter_model,
                    "film_loaded": self.mock.film_loaded,
                    "frame_count": len(self.mock.frames) if self.mock.film_loaded else 0,
                },
                "gpu": self._gpu_info(),
            }

        if nkscan is None:
            return {"ok": False, "mode": "hardware", "error": "nkscan Python 绑定未安装"}
        try:
            devices = nkscan.list_devices()
        except Exception as exc:
            return {"ok": False, "mode": "hardware", "error": f"枚举扫描仪失败: {exc}", "gpu": self._gpu_info()}
        if not devices:
            return {"ok": False, "mode": "hardware", "error": "未发现 Nikon 扫描仪（检查电源、USB 与 WinUSB）", "gpu": self._gpu_info()}

        dev = devices[0]
        info: dict[str, Any] = {
            "ok": True,
            "mode": "hardware",
            "device": str(dev),
            "gpu": self._gpu_info(),
            "roll_dir": str(self.roll_dir),
            "scanned_frames": [f["frame_index"] for f in self.list_frames()],
        }
        try:
            with nkscan.Session.open(dev) as session:
                caps = session.capabilities
                info["inquiry"] = {
                    "vendor": caps.vendor,
                    "product": caps.product,
                    "revision": getattr(caps, "revision", None),
                    "optical_dpi": caps.optical_dpi,
                }
                film_fmt = getattr(caps, "film_format", None)
                adapter_label = f"{film_fmt} · {caps.max_frames}帧" if film_fmt else f"最大 {caps.max_frames} 帧"
                info["adapter"] = {
                    "adapter_model": adapter_label,
                    "film_format": film_fmt,
                    "film_loaded": session.media_loaded(),
                    "max_frames": caps.max_frames,
                    "focus_range": list(caps.focus_range),
                    "x_dpi_range": list(caps.x_dpi_range),
                    "y_dpi_range": list(caps.y_dpi_range),
                    "framing": caps.framing,
                }
        except Exception as exc:
            info["session_note"] = f"设备在线但暂时独占/忙: {exc}"
        return info

    def _gpu_info(self) -> dict[str, Any]:
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return {
                "cuda": True,
                "name": props.name,
                "vram_total_mb": round(props.total_memory / (1024**2), 1),
                "vram_allocated_mb": round(torch.cuda.memory_allocated(0) / (1024**2), 1),
                "torch": torch.__version__,
            }
        return {"cuda": False, "name": "CPU", "torch": torch.__version__}

    # ------------------------------------------------------------------
    # Scan progress tracking & persistent prescan metadata/previews
    # ------------------------------------------------------------------
    def _update_scan_job(self, **kwargs: Any) -> None:
        with self._scan_job_lock:
            self._scan_job.update(kwargs)
            self._scan_job["updated_at"] = time.time()

    def get_scan_progress(self) -> dict[str, Any]:
        with self._scan_job_lock:
            snap = dict(self._scan_job)
            snap["completed_frames"] = list(snap.get("completed_frames") or [])
            snap["failed_frames"] = list(snap.get("failed_frames") or [])
            return snap

    def request_cancel_scan(self) -> dict[str, Any]:
        self._scan_cancel_event.set()
        with self._scan_job_lock:
            active = bool(self._scan_job.get("active"))
            if active:
                self._scan_job["message"] = "正在请求中止当前扫描…（等待设备当前数据包结束）"
                self._scan_job["updated_at"] = time.time()
        return {"ok": True, "active": active}

    def _make_nkscan_progress_cb(
        self,
        t_roll_start: float,
        frame_index: int = 0,
        frame_pos: int = 1,
        frame_total: int = 1,
    ):
        t_frame_start = time.perf_counter()
        last_key: tuple[str, int] | None = None
        last_push = 0.0

        def _cb(phase: str, pass_number: int, bytes_done: int, bytes_total: int) -> bool:
            nonlocal last_key, last_push
            if self._scan_cancel_event.is_set():
                return False
            now = time.perf_counter()
            key = (str(phase), int(pass_number))
            done = int(bytes_done)
            total = int(bytes_total)
            finished = total > 0 and done >= total
            if key == last_key and not finished and (now - last_push) < 0.25:
                return True
            last_key = key
            last_push = now
            frame_pct = min(100.0, (100.0 * done / total)) if total > 0 else 0.0
            overall_pct = min(100.0, ((max(1, frame_pos) - 1) + frame_pct / 100.0) / max(1, frame_total) * 100.0)
            el_frame = max(0.05, now - t_frame_start)
            rate = (done / (1024.0 * 1024.0)) / el_frame
            msg = (
                f"正在扫描第 {frame_index} 帧 ({frame_pos}/{frame_total}) · {phase} pass={pass_number}"
                if frame_index > 0
                else f"正在预扫识别画幅 · {phase} pass={pass_number}"
            )
            self._update_scan_job(
                phase=str(phase),
                pass_number=int(pass_number),
                bytes_done=done,
                bytes_total=total,
                frame_pct=round(frame_pct, 1),
                pct=round(overall_pct, 1),
                rate_mb_s=round(rate, 2),
                elapsed_sec=round(now - t_roll_start, 1),
                frame_index=frame_index,
                frame_pos=frame_pos,
                frame_total=frame_total,
                message=msg,
            )
            return True

        return _cb

    def _compute_thumb_spans(
        self,
        frames: list[tuple[int, int, int, int]],
        thumb_w: int,
        col_addrs: list[int] | None = None,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if not frames:
            return out
        max_b = max(int(f[2]) for f in frames) or 1
        for i, rect in enumerate(frames, 1):
            t, l, b, r = (int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3]))
            if col_addrs and len(col_addrs) >= 2:
                x0 = 0
                while x0 < len(col_addrs) and col_addrs[x0] < t:
                    x0 += 1
                x1 = x0
                while x1 < len(col_addrs) and col_addrs[x1] < b:
                    x1 += 1
                x0 = max(0, min(thumb_w - 1, x0))
                x1 = max(x0 + 1, min(thumb_w, x1))
            else:
                x0 = max(0, min(thumb_w - 1, int(round(t * thumb_w / max_b))))
                x1 = max(x0 + 1, min(thumb_w, int(round(b * thumb_w / max_b))))
            out.append({"frame_index": i, "rect": [t, l, b, r], "thumb_x0": x0, "thumb_x1": x1})
        return out

    def _save_prescan_artifacts(self, disc: Any, film: str, roll_dir: Path | None = None) -> dict[str, Any]:
        target_dir = roll_dir or self.roll_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / "roll_discovery.bin").write_bytes(disc.cache)
        thumb_w, thumb_h = 0, 0
        if disc.thumbnail is not None and tifffile is not None:
            th = disc.thumbnail
            thumb_arr = np.stack([th["red"], th["green"], th["blue"]], axis=-1)
            tifffile.imwrite(str(target_dir / "contact_sheet_thumb.tiff"), thumb_arr, photometric="rgb")
            thumb_h, thumb_w = int(thumb_arr.shape[0]), int(thumb_arr.shape[1])
        col_addrs = getattr(disc, "column_addresses", None)
        frames_list = [tuple(int(v) for v in f) for f in disc.frames]
        spans = self._compute_thumb_spans(frames_list, thumb_w or 1, list(col_addrs) if col_addrs else None)
        meta = {
            "film": film,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "frame_count": len(frames_list),
            "base_density": [float(v) for v in disc.base_density] if disc.base_density is not None else None,
            "thumb_width": thumb_w,
            "thumb_height": thumb_h,
            "frames": spans,
        }
        (target_dir / "prescan_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        self._prescan_png_cache.clear()
        return meta

    def _infer_frames_from_discovery_bin(self, bin_path: Path) -> list[tuple[int, int, int, int]]:
        """Best-effort offline parser for nkscan 'discovery 1' binary cache (LS-5000 36Strip)."""
        try:
            data = bin_path.read_bytes()
            if not data.startswith(b"nkscan discovery 1"):
                return []
            m = re.search(rb"(?:Negative|Positive|Slide|Kodachrome|Mono)\s+(?:None|Some\([^)]+\))", data[:200])
            if not m:
                return []
            idx = m.end()
            if idx + 11 > len(data):
                return []
            nframes = struct.unpack_from("<I", data, idx + 7)[0]
            if not (1 <= nframes <= 80):
                return []
            cnt_off = idx + 11 + nframes * 8 - 2
            p0 = cnt_off + 4
            if p0 + nframes * 16 > len(data):
                return []
            cnt2 = struct.unpack_from("<I", data, cnt_off)[0]
            if cnt2 != nframes:
                return []
            frames: list[tuple[int, int, int, int]] = []
            for i in range(nframes):
                t, l, b, r = struct.unpack_from("<IIII", data, p0 + i * 16)
                frames.append((int(t), int(l), int(b), int(r)))
            return frames
        except Exception:
            return []

    def _load_or_infer_prescan_meta(self) -> dict[str, Any] | None:
        meta_path = self.roll_dir / "prescan_meta.json"
        thumb_path = self.roll_dir / "contact_sheet_thumb.tiff"
        bin_path = self.roll_dir / "roll_discovery.bin"
        if meta_path.exists():
            try:
                return json.loads(meta_path.read_text(encoding="utf-8-sig"))
            except Exception:
                pass
        if not thumb_path.exists() or tifffile is None:
            return None
        try:
            th = tifffile.imread(str(thumb_path))
            thumb_h, thumb_w = int(th.shape[0]), int(th.shape[1])
            frames_rects = self._infer_frames_from_discovery_bin(bin_path) if bin_path.exists() else []
            if frames_rects:
                spans = self._compute_thumb_spans(frames_rects, thumb_w, None)
            else:
                est = max(len(self.list_frames()), 1)
                spans = [
                    {
                        "frame_index": i,
                        "rect": None,
                        "thumb_x0": int(round((i - 1) * thumb_w / est)),
                        "thumb_x1": int(round(i * thumb_w / est)),
                    }
                    for i in range(1, est + 1)
                ]
            meta = {
                "film": self.roll_film_type,
                "created_at": datetime.fromtimestamp(thumb_path.stat().st_mtime).isoformat(timespec="seconds"),
                "frame_count": len(spans),
                "base_density": None,
                "thumb_width": thumb_w,
                "thumb_height": thumb_h,
                "frames": spans,
            }
            meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
            return meta
        except Exception:
            return None

    def get_prescan_info(self) -> dict[str, Any]:
        thumb_path = self.roll_dir / "contact_sheet_thumb.tiff"
        bin_path = self.roll_dir / "roll_discovery.bin"
        meta = self._load_or_infer_prescan_meta()
        scanned_map = {f["frame_index"]: f for f in self.list_frames()}
        if meta is None:
            return {
                "ok": True,
                "active_roll": self.roll_dir.name,
                "has_prescan": False,
                "has_discovery_cache": bin_path.exists(),
                "frame_count": 0,
                "scanned_count": 0,
                "frames": [],
            }
        items: list[dict[str, Any]] = []
        for fr in meta.get("frames") or []:
            fi = int(fr["frame_index"])
            sc = scanned_map.get(fi)
            items.append(
                {
                    "frame_index": fi,
                    "rect": fr.get("rect"),
                    "thumb_x0": int(fr.get("thumb_x0", 0)),
                    "thumb_x1": int(fr.get("thumb_x1", 0)),
                    "scanned": sc is not None,
                    "has_ir": bool(sc and sc.get("has_ir")),
                    "size_mb": sc.get("size_mb") if sc else None,
                    "rotation": self.rotations.get(fi, 0),
                }
            )
        return {
            "ok": True,
            "active_roll": self.roll_dir.name,
            "has_prescan": thumb_path.exists(),
            "has_discovery_cache": bin_path.exists(),
            "film": meta.get("film", self.roll_film_type),
            "created_at": meta.get("created_at"),
            "thumb_width": int(meta.get("thumb_width", 0)),
            "thumb_height": int(meta.get("thumb_height", 0)),
            "frame_count": len(items),
            "scanned_count": sum(1 for x in items if x["scanned"]),
            "thumb_mtime": thumb_path.stat().st_mtime if thumb_path.exists() else 0.0,
            "frames": items,
        }

    def render_prescan_sheet_png(self, invert: bool = True) -> bytes:
        thumb_path = self.roll_dir / "contact_sheet_thumb.tiff"
        if not thumb_path.exists() or tifffile is None:
            raise FileNotFoundError("当前胶卷没有保存的预扫缩略图 (contact_sheet_thumb.tiff)")
        mtime = thumb_path.stat().st_mtime
        key = (str(self.roll_dir.resolve()), mtime, bool(invert))
        cached = self._prescan_png_cache.get(key)
        if cached is not None:
            return cached
        arr = tifffile.imread(str(thumb_path)).astype(np.float32) / 65535.0
        arr = np.clip(arr, 1e-5, 1.0)
        if invert:
            t_base = np.percentile(arr[:, ::4, :], 99.2, axis=(0, 1)).clip(0.03, 1.0)
            dens = np.clip(-np.log10(arr / t_base), -0.05, 3.2)
            lo = np.percentile(dens[:, ::4, :], 1.5, axis=(0, 1))
            hi = np.percentile(dens[:, ::4, :], 99.2, axis=(0, 1))
            span = np.maximum(hi - lo, 0.35)
            lin = np.clip((dens - lo) / span, 0.0, 1.0)
            srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(np.maximum(lin, 1e-7), 1.0 / 2.4) - 0.055)
        else:
            srgb = np.power(np.clip(arr, 0.0, 1.0), 1.0 / 2.2)
        u8 = np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)
        tmp_path = self.roll_dir / f".tmp_prescan_{int(invert)}.png"
        try:
            pipe._write_png_rgb8(tmp_path, u8)
            png_bytes = tmp_path.read_bytes()
        finally:
            tmp_path.unlink(missing_ok=True)
        self._prescan_png_cache[key] = png_bytes
        return png_bytes

    def _load_discovery_cache_if_needed(self) -> None:
        if self._discovery_cache_bytes is None:
            bp = self.roll_dir / "roll_discovery.bin"
            if bp.exists():
                try:
                    self._discovery_cache_bytes = bp.read_bytes()
                except Exception:
                    pass

    def start_prescan_job(self, film: str = "negative") -> dict[str, Any]:
        if self._scan_thread is not None and self._scan_thread.is_alive():
            return {"ok": False, "error": "当前已有扫描任务在运行中，请先等待完成或点「中止」"}
        self._scan_cancel_event.clear()
        t0 = time.perf_counter()
        self._update_scan_job(
            active=True,
            kind="prescan",
            roll_name=self.roll_dir.name,
            phase="starting",
            pass_number=0,
            bytes_done=0,
            bytes_total=0,
            frame_pct=0.0,
            pct=0.0,
            rate_mb_s=0.0,
            elapsed_sec=0.0,
            frame_index=0,
            frame_pos=1,
            frame_total=1,
            film=film,
            completed_frames=[],
            failed_frames=[],
            cancelled=False,
            message="正在连接扫描仪并启动预扫…",
            error=None,
        )

        def _worker() -> None:
            try:
                res = self.scan_contact_sheet(film=film, _t_start=t0)
                if not res.get("ok"):
                    cancelled = "cancel" in str(res.get("error", "")).lower() or self._scan_cancel_event.is_set()
                    self._update_scan_job(
                        active=False,
                        cancelled=cancelled,
                        error=None if cancelled else res.get("error"),
                        message="预扫已中止" if cancelled else f"预扫失败: {res.get('error')}",
                        elapsed_sec=round(time.perf_counter() - t0, 1),
                    )
                else:
                    self._update_scan_job(
                        active=False,
                        pct=100.0,
                        frame_pct=100.0,
                        elapsed_sec=round(time.perf_counter() - t0, 1),
                        message=f"预扫完成，共识别 {res.get('frame_count', len(res.get('frames') or []))} 帧（已保存可随时选片）",
                    )
            except Exception as exc:
                self._update_scan_job(
                    active=False,
                    error=str(exc),
                    message=f"预扫异常: {exc}",
                    elapsed_sec=round(time.perf_counter() - t0, 1),
                )

        self._scan_thread = threading.Thread(target=_worker, daemon=True)
        self._scan_thread.start()
        return {"ok": True, "started": True, "kind": "prescan"}

    def start_batch_scan_job(
        self,
        frame_indices: list[int],
        dpi: int = 4000,
        samples: int = 4,
        film: str = "negative",
        infrared: bool = True,
        lock_ae: bool = True,
        eject_after: bool = False,
    ) -> dict[str, Any]:
        if self._scan_thread is not None and self._scan_thread.is_alive():
            return {"ok": False, "error": "当前已有扫描任务在运行中，请先等待完成或点「中止」"}
        clean_indices = sorted({int(x) for x in frame_indices if int(x) >= 1})
        if not clean_indices:
            return {"ok": False, "error": "请至少选择 1 帧进行高精度扫描"}
        samples = max(1, min(16, int(samples)))
        dpi = max(100, min(4000, int(dpi)))
        hw_film = "negative" if film == "negative_raw" else film
        use_ir = bool(infrared and hw_film != "mono")
        self._scan_cancel_event.clear()
        t0 = time.perf_counter()
        self._update_scan_job(
            active=True,
            kind="scan",
            roll_name=self.roll_dir.name,
            phase="starting",
            pass_number=0,
            bytes_done=0,
            bytes_total=0,
            frame_pct=0.0,
            pct=0.0,
            rate_mb_s=0.0,
            elapsed_sec=0.0,
            frame_index=clean_indices[0],
            frame_pos=1,
            frame_total=len(clean_indices),
            samples=samples,
            dpi=dpi,
            film=film,
            completed_frames=[],
            failed_frames=[],
            cancelled=False,
            message=f"准备扫描 {len(clean_indices)} 帧 ({dpi} DPI · {samples}x · IR={use_ir})…",
            error=None,
        )

        def _worker() -> None:
            completed: list[int] = []
            failed: list[dict[str, Any]] = []
            try:
                if self.mode == "mock":
                    for pos, fi in enumerate(clean_indices, 1):
                        if self._scan_cancel_event.is_set():
                            break
                        self._update_scan_job(frame_index=fi, frame_pos=pos, phase="mock_scan", message=f"Mock 模拟扫描第 {fi} 帧 ({pos}/{len(clean_indices)})…")
                        for step in range(1, 5):
                            if self._scan_cancel_event.is_set():
                                break
                            time.sleep(0.15)
                            fp = step * 25.0
                            op = ((pos - 1) + fp / 100.0) / len(clean_indices) * 100.0
                            self._update_scan_job(frame_pct=fp, pct=round(op, 1), elapsed_sec=round(time.perf_counter() - t0, 1))
                        if not self._scan_cancel_event.is_set():
                            completed.append(fi)
                            self._update_scan_job(completed_frames=list(completed))
                    self._update_scan_job(active=False, pct=100.0 if not self._scan_cancel_event.is_set() else self.get_scan_progress()["pct"], message=f"Mock 扫描完成 ({len(completed)}/{len(clean_indices)})")
                    return

                if nkscan is None:
                    raise RuntimeError("nkscan 未安装")
                if hasattr(nkscan, "init_logging"):
                    try:
                        nkscan.init_logging("debug", str(self.roll_dir / "nkscan_debug.log"))
                    except Exception:
                        pass

                with self._lock:
                    devices = nkscan.list_devices()
                    if not devices:
                        raise RuntimeError("未发现 Nikon 扫描仪（请检查电源、USB 与 WinUSB 驱动）")
                    self._load_discovery_cache_if_needed()
                    with nkscan.Session.open(devices[0]) as session:
                        if not session.media_loaded():
                            self._update_scan_job(phase="loading", message="正在进片…")
                            session.load()
                        disc = None
                        if self._discovery_cache_bytes is not None:
                            try:
                                disc = session.resume_frames(self._discovery_cache_bytes, film=hw_film)
                            except Exception:
                                disc = None
                        if disc is None:
                            self._update_scan_job(phase="prescan", message="预扫缓存已失效，正在重新识别画幅…")
                            disc = session.discover_frames(
                                film=hw_film,
                                progress=self._make_nkscan_progress_cb(t0, frame_index=0, frame_pos=1, frame_total=1),
                            )
                            self._discovery_cache_bytes = disc.cache
                            self._discovery_frames = list(disc.frames)
                            self._discovery_base_density = disc.base_density
                            self._save_prescan_artifacts(disc, film)
                        else:
                            self._discovery_frames = list(disc.frames)
                            self._discovery_base_density = disc.base_density

                        locked_exp = None
                        for pos, fi in enumerate(clean_indices, 1):
                            if self._scan_cancel_event.is_set():
                                break
                            if fi < 1 or fi > len(disc.frames):
                                failed.append({"frame_index": fi, "error": f"帧号越界 (共 {len(disc.frames)} 帧)"})
                                self._update_scan_job(failed_frames=list(failed))
                                continue
                            rect = disc.frames[fi - 1]
                            off_mm = self.frame_offsets_mm.get(fi, 0.0)
                            if abs(off_mm) > 0.01:
                                shift_px = int(round(off_mm * (4000.0 / 25.4)))
                                top, left, bottom, right = rect
                                rect = (max(0, top + shift_px), left, max(100, bottom + shift_px), right)
                            kwargs: dict[str, Any] = {
                                "film": hw_film,
                                "base_density": disc.base_density,
                                "dpi": dpi,
                                "samples": samples,
                                "infrared": use_ir,
                                "progress": self._make_nkscan_progress_cb(t0, frame_index=fi, frame_pos=pos, frame_total=len(clean_indices)),
                            }
                            if locked_exp is not None:
                                kwargs["exposures"] = locked_exp
                            self._update_scan_job(
                                frame_index=fi,
                                frame_pos=pos,
                                frame_pct=0.0,
                                bytes_done=0,
                                bytes_total=0,
                                phase="focus/meter",
                                message=f"第 {fi} 帧 ({pos}/{len(clean_indices)}) 正在对焦与测光…",
                                elapsed_sec=round(time.perf_counter() - t0, 1),
                            )
                            result = session.scan_frame(rect, **kwargs)
                            colors = result.colors
                            ir_arr = getattr(result, "ir", None)
                            if ir_arr is None:
                                ir_arr = colors.get("infrared")
                            if tifffile is not None:
                                rgb_arr = np.stack([colors["red"], colors["green"], colors["blue"]], axis=-1)
                                tifffile.imwrite(str(self.roll_dir / f"scan_{fi}.tiff"), rgb_arr, photometric="rgb")
                                if use_ir and ir_arr is not None:
                                    tifffile.imwrite(str(self.roll_dir / f"scan_{fi}_IR.tiff"), ir_arr)
                            exp_info = getattr(result, "exposures", None)
                            if lock_ae and locked_exp is None and exp_info is not None:
                                locked_exp = exp_info
                            if exp_info is not None:
                                try:
                                    (self.roll_dir / f"scan_{fi}_exposures.json").write_text(
                                        json.dumps({str(k): v for k, v in exp_info.items()}, indent=2), encoding="utf-8"
                                    )
                                except Exception:
                                    pass
                            completed.append(fi)
                            done_pct = round(pos / len(clean_indices) * 100.0, 1)
                            self._update_scan_job(
                                completed_frames=list(completed),
                                frame_pct=100.0,
                                pct=done_pct,
                                elapsed_sec=round(time.perf_counter() - t0, 1),
                                message=f"第 {fi} 帧完成 ({pos}/{len(clean_indices)})" + (" [IR OK]" if (use_ir and ir_arr is not None) else ""),
                            )

                        if film == "negative_raw" and completed:
                            self.roll_film_type = "negative_raw"
                            self._save_state_file()
                        if eject_after and not self._scan_cancel_event.is_set():
                            self._update_scan_job(phase="eject", message="正在安全退片…")
                            session.eject()

                cancelled = self._scan_cancel_event.is_set()
                self._update_scan_job(
                    active=False,
                    cancelled=cancelled,
                    pct=self.get_scan_progress()["pct"] if cancelled else (100.0 if not failed else self.get_scan_progress()["pct"]),
                    elapsed_sec=round(time.perf_counter() - t0, 1),
                    message=f"已中止（已完成 {len(completed)}/{len(clean_indices)} 帧）" if cancelled else f"扫描完成：成功 {len(completed)}/{len(clean_indices)} 帧",
                )
            except Exception as exc:
                cancelled = self._scan_cancel_event.is_set() or exc.__class__.__name__ == "ScanCancelled"
                self._update_scan_job(
                    active=False,
                    cancelled=cancelled,
                    error=None if cancelled else str(exc),
                    elapsed_sec=round(time.perf_counter() - t0, 1),
                    message=f"已中止扫描（已完成 {len(completed)} 帧）" if cancelled else f"采集失败: {exc}",
                )

        self._scan_thread = threading.Thread(target=_worker, daemon=True)
        self._scan_thread.start()
        return {"ok": True, "started": True, "kind": "scan", "frames": clean_indices}

    def scan_contact_sheet(self, film: str = "negative", _t_start: float | None = None) -> dict[str, Any]:
        if self.mode == "mock":
            if not self.mock.connected or self.mock.jammed or not self.mock.film_loaded:
                return {"ok": False, "mode": "mock", "error": "扫描仪未连接、未装片或存在卡片异常，禁止发起预扫。"}
            return {
                "ok": True,
                "mode": "mock",
                "adapter_model": self.mock.adapter_model,
                "film_stock_hint": self.mock.film_stock_hint,
                "frames": [
                    {
                        "frame_index": f.frame_index,
                        "offset_mm": f.offset_mm,
                        "needs_offset_correction": abs(f.offset_mm) >= 0.5,
                        "scene_hint": f.scene_hint,
                        "suggested_focus_xy": list(f.suggested_focus_xy),
                        "recommended_multisample": 4 if f.dynamic_range_ev >= 11.0 else 1,
                    }
                    for f in self.mock.frames
                ],
            }

        if nkscan is None:
            return {"ok": False, "mode": "hardware", "error": "nkscan 未安装"}
        hw_film = "negative" if film == "negative_raw" else film
        t0 = _t_start if _t_start is not None else time.perf_counter()
        with self._lock:
            try:
                devices = nkscan.list_devices()
                if not devices:
                    return {"ok": False, "mode": "hardware", "error": "未找到扫描仪"}
                if hasattr(nkscan, "init_logging"):
                    try:
                        nkscan.init_logging("debug", str(self.roll_dir / "nkscan_debug.log"))
                    except Exception:
                        pass
                with nkscan.Session.open(devices[0]) as session:
                    if not session.media_loaded():
                        self._update_scan_job(phase="loading", message="正在进片…")
                        session.load()
                    disc = session.discover_frames(
                        film=hw_film,
                        progress=self._make_nkscan_progress_cb(t0, frame_index=0, frame_pos=1, frame_total=1),
                    )
                    self._discovery_cache_bytes = disc.cache
                    self._discovery_frames = list(disc.frames)
                    self._discovery_base_density = disc.base_density
                    meta = self._save_prescan_artifacts(disc, film)
                    thumb_path = self.roll_dir / "contact_sheet_thumb.tiff"
                    return {
                        "ok": True,
                        "mode": "hardware",
                        "frame_count": len(disc.frames),
                        "base_density": list(disc.base_density) if disc.base_density else None,
                        "thumbnail_path": str(thumb_path) if thumb_path.exists() else None,
                        "prescan_meta": meta,
                        "frames": [
                            {"frame_index": i + 1, "rect_tlbr": list(rect), "offset_mm": self.frame_offsets_mm.get(i + 1, 0.0)}
                            for i, rect in enumerate(disc.frames)
                        ],
                    }
            except Exception as exc:
                return {"ok": False, "mode": "hardware", "error": f"预扫失败: {exc}"}

    def adjust_frame_offset(self, frame_index: int, delta_mm: float) -> dict[str, Any]:
        if not math.isfinite(delta_mm) or abs(delta_mm) > 3.0:
            return {"ok": False, "error": "安全拦截：delta_mm 必须为有限数值且单次幅度禁止超过 ±3.0mm"}
        if self.mode == "mock":
            if not self.mock.connected or self.mock.jammed or not self.mock.film_loaded:
                return {"ok": False, "mode": "mock", "error": "扫描仪未连接、未装片或存在卡片异常，禁止调整。"}
            for f in self.mock.frames:
                if f.frame_index == frame_index:
                    f.offset_mm = round(f.offset_mm + delta_mm, 2)
                    return {"ok": True, "mode": "mock", "frame_index": frame_index, "new_offset_mm": f.offset_mm}
            return {"ok": False, "error": f"未找到第 {frame_index} 帧"}

        new_val = round(self.frame_offsets_mm.get(frame_index, 0.0) + delta_mm, 2)
        self.frame_offsets_mm[frame_index] = new_val
        self._save_state_file()
        return {"ok": True, "mode": "hardware", "frame_index": frame_index, "new_offset_mm": new_val}

    def capture_rgbi(
        self,
        frame_index: int,
        focus_xy: tuple[float, float] = (0.5, 0.5),
        dpi: int = 4000,
        samples: int = 1,
        film: str = "negative",
        infrared: bool = True,
        lock_ae_from_exposures: Any = None,
    ) -> dict[str, Any]:
        if self.mode == "mock":
            frames = self.list_frames()
            if frames:
                return {"ok": True, "mode": "mock", "frame_index": frames[0]["frame_index"], "note": "Mock 模式复用本地已扫样本帧"}
            return {"ok": False, "mode": "mock", "error": "Mock 模式下无可用本地帧"}

        if nkscan is None:
            return {"ok": False, "mode": "hardware", "error": "nkscan 未安装"}
        hw_film = "negative" if film == "negative_raw" else film
        samples = max(1, min(16, int(samples)))
        fx = max(0.05, min(0.95, float(focus_xy[0])))
        fy = max(0.05, min(0.95, float(focus_xy[1])))

        with self._lock:
            try:
                devices = nkscan.list_devices()
                if not devices:
                    return {"ok": False, "mode": "hardware", "error": "未找到扫描仪"}
                if hasattr(nkscan, "init_logging"):
                    try:
                        nkscan.init_logging("debug", str(self.roll_dir / "nkscan_debug.log"))
                    except Exception:
                        pass
                self._load_discovery_cache_if_needed()
                with nkscan.Session.open(devices[0]) as session:
                    if not session.media_loaded():
                        session.load()
                    disc = None
                    if self._discovery_cache_bytes is not None:
                        try:
                            disc = session.resume_frames(self._discovery_cache_bytes, film=hw_film)
                        except Exception:
                            disc = None
                    if disc is None:
                        disc = session.discover_frames(
                            film=hw_film,
                            progress=self._make_nkscan_progress_cb(time.perf_counter(), frame_index=0, frame_pos=1, frame_total=1),
                        )
                        self._discovery_cache_bytes = disc.cache
                        self._discovery_frames = list(disc.frames)
                        self._discovery_base_density = disc.base_density
                        self._save_prescan_artifacts(disc, film)
                    if frame_index < 1 or frame_index > len(disc.frames):
                        return {"ok": False, "error": f"帧号越界: {frame_index} (共 {len(disc.frames)} 帧)"}

                    rect = disc.frames[frame_index - 1]
                    # Apply stored frame offset along Y feed axis (4000 dpi ≈ 157.48 px/mm)
                    off_mm = self.frame_offsets_mm.get(frame_index, 0.0)
                    if abs(off_mm) > 0.01:
                        shift_px = int(round(off_mm * (4000.0 / 25.4)))
                        top, left, bottom, right = rect
                        rect = (max(0, top + shift_px), left, max(100, bottom + shift_px), right)

                    kwargs: dict[str, Any] = {
                        "film": hw_film,
                        "base_density": disc.base_density,
                        "dpi": dpi,
                        "samples": samples,
                        "infrared": infrared,
                        "focus": (fx, fy),
                        "progress": self._make_nkscan_progress_cb(time.perf_counter(), frame_index=frame_index, frame_pos=1, frame_total=1),
                    }
                    if lock_ae_from_exposures is not None:
                        kwargs["exposures"] = lock_ae_from_exposures

                    self._scan_cancel_event.clear()
                    t_single = time.perf_counter()
                    self._update_scan_job(
                        active=True, kind="scan", roll_name=self.roll_dir.name, phase="focus/meter",
                        pass_number=0, bytes_done=0, bytes_total=0, frame_pct=0.0, pct=0.0,
                        rate_mb_s=0.0, elapsed_sec=0.0, frame_index=frame_index, frame_pos=1,
                        frame_total=1, samples=samples, dpi=dpi, film=film, cancelled=False, error=None,
                        message=f"第 {frame_index} 帧正在对焦与测光 ({samples}x)…",
                    )
                    try:
                        result = session.scan_frame(rect, **kwargs)
                    finally:
                        self._update_scan_job(active=False, elapsed_sec=round(time.perf_counter() - t_single, 1))
                    colors = result.colors
                    ir_arr = getattr(result, "ir", None)
                    if ir_arr is None:
                        ir_arr = colors.get("infrared")
                    rgb_path = self.roll_dir / f"scan_{frame_index}.tiff"
                    ir_path = self.roll_dir / f"scan_{frame_index}_IR.tiff"
                    if tifffile is not None:
                        rgb_arr = np.stack([colors["red"], colors["green"], colors["blue"]], axis=-1)
                        tifffile.imwrite(str(rgb_path), rgb_arr, photometric="rgb")
                        if infrared and ir_arr is not None:
                            tifffile.imwrite(str(ir_path), ir_arr)

                    # Warm GPU cache immediately from zero-copy numpy planes
                    has_ir = bool(infrared and ir_arr is not None)
                    rgbi_pinned = pipe.from_nkscan_colors(colors, ir=ir_arr if has_ir else None)
                    self._process_tensor_into_cache(
                        frame_index=frame_index,
                        rgb_path=rgb_path,
                        ir_path=ir_path if has_ir else None,
                        rgbi_pinned=rgbi_pinned,
                        profile_key=self.roll_profile_key,
                        film_type=self.roll_film_type,
                    )
                    return {
                        "ok": True,
                        "mode": "hardware",
                        "frame_index": frame_index,
                        "dpi": result.dpi,
                        "focused": result.focused,
                        "focus_position": result.focus_position,
                        "complete": result.complete,
                        "rgb_path": str(rgb_path),
                        "ir_path": str(ir_path) if has_ir else None,
                        "stats": self._cache[frame_index].stats,
                    }
            except Exception as exc:
                return {"ok": False, "mode": "hardware", "error": f"采集失败: {exc}"}

    # ------------------------------------------------------------------
    # L2 RTX 4090 processing, caching, brush refinement & export
    # ------------------------------------------------------------------
    def list_frames(self) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        if not self.roll_dir.exists():
            return found
        for p in sorted(self.roll_dir.iterdir()):
            m = _FRAME_FILE_RE.match(p.name)
            if not m:
                continue
            idx = int(m.group(1))
            ir_cand = self.roll_dir / f"scan_{idx}_IR.tiff"
            cached = self._cache.get(idx)
            found.append(
                {
                    "frame_index": idx,
                    "rgb_path": str(p),
                    "ir_path": str(ir_cand) if ir_cand.exists() else None,
                    "size_mb": round(p.stat().st_size / (1024**2), 2),
                    "has_ir": ir_cand.exists(),
                    "cached": cached is not None,
                    "offset_mm": self.frame_offsets_mm.get(idx, 0.0),
                    "rotation": self.rotations.get(idx, 0),
                    "has_grade": idx in self.grades,
                    "dust_pct": cached.stats.get("dust_mask_coverage_active_pct") if cached else None,
                    "erase_zones": len(cached.erase_zones) if cached else 0,
                    "add_zones": len(cached.add_zones) if cached else 0,
                }
            )
        found.sort(key=lambda x: x["frame_index"])
        return found

    def _frame_paths(self, frame_index: int) -> tuple[Path, Path | None]:
        rgb_path = self.roll_dir / f"scan_{frame_index}.tiff"
        if not rgb_path.exists():
            raise FileNotFoundError(f"Frame {frame_index} not found at {rgb_path}")
        ir_path = self.roll_dir / f"scan_{frame_index}_IR.tiff"
        return rgb_path, (ir_path if ir_path.exists() else None)

    def _get_grade_for_frame(self, frame_index: int, profile_key: str) -> pipe.GradeParams:
        saved = self.grades.get(frame_index)
        if saved:
            base = pipe.GradeParams.from_profile(pipe.FILM_PROFILES[profile_key]).to_dict()
            base.update({k: v for k, v in saved.items() if k in base})
            return pipe.GradeParams(**base)
        return pipe.GradeParams.from_profile(pipe.FILM_PROFILES[profile_key])

    @torch.inference_mode()
    def _process_tensor_into_cache(
        self,
        frame_index: int,
        rgb_path: Path,
        ir_path: Path | None,
        rgbi_pinned: torch.Tensor,
        profile_key: str,
        film_type: str,
        defect_threshold: float = 0.30,
        erase_zones: list[dict[str, float]] | None = None,
        add_zones: list[dict[str, float]] | None = None,
    ) -> FrameCache:
        device = self._device
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        rgbi = rgbi_pinned.to(device, non_blocking=True)
        rgb = rgbi[:, :3]
        ir = rgbi[:, 3:4]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t1 = time.perf_counter()

        bounds, rebate_base = pipe.detect_frame_geometry_cuda(rgb, ir)
        y0, y1, x0, x1 = bounds
        stride = max(1, int(math.sqrt(((y1 - y0) * (x1 - x0)) / 200_000)))
        raw_q = {}
        for ci, cn in enumerate(["R", "G", "B", "IR"]):
            sub = rgbi[0, ci, y0:y1:stride, x0:x1:stride].reshape(-1)
            qs = torch.quantile(
                sub, torch.tensor([0.01, 0.50, 0.99, 0.995], device=device, dtype=sub.dtype)
            ).tolist()
            raw_q[cn] = {k: round(v, 4) for k, v in zip(["p01", "p50", "p99", "p995"], qs)}

        if film_type == "mono":
            ir_aligned = ir.cpu()
            ir_shift = (0.0, 0.0)
            base_mask = torch.zeros_like(ir)
            tau = torch.zeros_like(ir)
            leak_meta: dict[str, Any] = {}
            refined_mask = base_mask
            rgb_clean = rgb
            lama_tiles = 0
            t2 = t3 = t4 = t1
        else:
            ir_aligned_g, ir_shift = pipe.align_ir_subpixel_cuda(rgb, ir, bounds)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t2 = time.perf_counter()

            base_mask, tau, leak_meta = pipe.build_dust_mask_cuda(
                rgb, ir_aligned_g, bounds, defect_threshold=defect_threshold
            )
            refined_mask = pipe.apply_mask_overrides(
                base_mask, erase_zones=erase_zones, add_zones=add_zones
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t3 = time.perf_counter()

            rgb_clean, lama_tiles = pipe.inpaint_with_grain_cuda(
                rgb, refined_mask, use_lama=self.use_lama
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t4 = time.perf_counter()
            ir_aligned = ir_aligned_g.cpu()

        profile = pipe.FILM_PROFILES[profile_key]
        anchors = (
            self.roll_anchors
            if (self.roll_anchors is not None and film_type == "negative")
            else pipe.compute_negative_density_anchors(
                rgb_clean, profile, bounds, base_rgb_override=rebate_base
            )
        )
        grade = self._get_grade_for_frame(frame_index, profile_key)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t5 = time.perf_counter()

        clean_u16 = (
            (rgb_clean.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0) * 65535.0)
            .round()
            .to(torch.uint16)
            .cpu()
            .numpy()
        )
        dirty_u16 = (
            (rgb.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0) * 65535.0)
            .round()
            .to(torch.uint16)
            .cpu()
            .numpy()
        )
        mask_u8 = (
            (refined_mask.squeeze(0).squeeze(0).clamp(0.0, 1.0) * 255.0)
            .round()
            .to(torch.uint8)
            .cpu()
            .numpy()
        )
        active_cov = float((refined_mask[:, :, y0:y1, x0:x1] > 0.25).float().mean().item() * 100.0)
        peak_vram = (
            torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
        )

        stats = {
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
            "frame_index": frame_index,
            "resolution": f"{rgbi.shape[3]}x{rgbi.shape[2]}",
            "active_bounds_xyxy": [x0, y0, x1, y1],
            "rebate_film_base_rgb": list(rebate_base) if rebate_base else None,
            "anchors": anchors,
            "film_type": film_type,
            "profile_key": profile_key,
            "profile_name": profile.name,
            "defect_threshold": defect_threshold,
            "dye_leakage_model": leak_meta,
            "raw_active_quantiles": raw_q,
            "estimated_ir_shift_px": {"dx": round(ir_shift[0], 3), "dy": round(ir_shift[1], 3)},
            "dust_mask_coverage_active_pct": round(active_cov, 4),
            "erase_zones": erase_zones or [],
            "add_zones": add_zones or [],
            "lama_enabled": self.use_lama,
            "lama_tiles": lama_tiles,
            "rotation": self.rotations.get(frame_index, 0),
            "auto_crop": self.auto_crop,
            "crop_inset_px": self.crop_inset_px,
            "grade": grade.to_dict(),
            "crosstalk_matrix": [list(row) for row in profile.crosstalk_matrix],
            "wb_density_shift": list(profile.wb_density_shift),
            "timing_ms": {
                "h2d_transfer": round((t1 - t0) * 1000, 1),
                "subpixel_align": round((t2 - t1) * 1000, 1),
                "dust_mask": round((t3 - t2) * 1000, 1),
                "grain_inpaint": round((t4 - t3) * 1000, 1),
                "anchors": round((t5 - t4) * 1000, 1),
                "total_gpu": round((t5 - t0) * 1000, 1),
            },
            "peak_vram_mb": round(peak_vram, 1),
        }

        fc = FrameCache(
            frame_index=frame_index,
            rgb_path=rgb_path,
            ir_path=ir_path,
            profile_key=profile_key,
            film_type=film_type,
            defect_threshold=defect_threshold,
            rgbi_cpu_pinned=rgbi_pinned,
            ir_aligned_gpu=ir_aligned,
            base_mask_gpu=base_mask.cpu(),
            tau_gpu=tau.cpu(),
            bounds=bounds,
            leak_meta=leak_meta,
            ir_shift=ir_shift,
            anchors=anchors,
            raw_quantiles=raw_q,
            rgb_clean_linear_u16=clean_u16,
            rgb_dirty_linear_u16=dirty_u16,
            mask_u8=mask_u8,
            erase_zones=list(erase_zones or []),
            add_zones=list(add_zones or []),
            grade=grade,
            stats=stats,
        )
        # Keep at most 4 full-res cached frames in host RAM (~4 * 600 MB = 2.4 GB out of 48 GB)
        if len(self._cache) >= 4 and frame_index not in self._cache:
            oldest = next(iter(self._cache))
            if oldest != frame_index:
                del self._cache[oldest]
        self._cache[frame_index] = fc
        return fc

    def ensure_frame_loaded(
        self,
        frame_index: int,
        profile_key: str | None = None,
        film_type: str | None = None,
        defect_threshold: float | None = None,
        force_recompute: bool = False,
    ) -> FrameCache:
        with self._lock:
            pk = profile_key or self.roll_profile_key
            ft = film_type or self.roll_film_type
            dt = defect_threshold if defect_threshold is not None else 0.30
            existing = self._cache.get(frame_index)
            if (
                existing is not None
                and not force_recompute
                and existing.profile_key == pk
                and existing.film_type == ft
                and abs(existing.defect_threshold - dt) < 1e-4
            ):
                if self.roll_anchors is not None and ft == "negative":
                    existing.anchors = self.roll_anchors
                    existing.stats["anchors"] = self.roll_anchors
                existing.grade = self._get_grade_for_frame(frame_index, pk)
                existing.stats["grade"] = existing.grade.to_dict()
                return existing

            rgb_path, ir_path = self._frame_paths(frame_index)
            if existing is not None and not force_recompute and existing.film_type == ft:
                rgbi_pinned = existing.rgbi_cpu_pinned
                erase_z, add_z = existing.erase_zones, existing.add_zones
            else:
                rgbi_pinned = pipe.load_rgbi_to_pinned_tensor(rgb_path, ir_path=ir_path)
                erase_z = existing.erase_zones if existing else []
                add_z = existing.add_zones if existing else []

            return self._process_tensor_into_cache(
                frame_index=frame_index,
                rgb_path=rgb_path,
                ir_path=ir_path,
                rgbi_pinned=rgbi_pinned,
                profile_key=pk,
                film_type=ft,
                defect_threshold=dt,
                erase_zones=erase_z,
                add_zones=add_z,
            )

    @torch.inference_mode()
    def refine_mask(
        self,
        frame_index: int,
        erase_zones: list[dict[str, float]] | None = None,
        add_zones: list[dict[str, float]] | None = None,
        reset: bool = False,
        defect_threshold: float | None = None,
    ) -> FrameCache:
        with self._lock:
            fc = self.ensure_frame_loaded(frame_index)
            if reset:
                fc.erase_zones = []
                fc.add_zones = []
            else:
                if erase_zones is not None:
                    fc.erase_zones.extend(erase_zones)
                if add_zones is not None:
                    fc.add_zones.extend(add_zones)

            t0 = time.perf_counter()
            device = self._device
            rgb = fc.rgbi_cpu_pinned[:, :3].to(device, non_blocking=True)
            if defect_threshold is not None and abs(defect_threshold - fc.defect_threshold) > 1e-4:
                ir_aligned_g = fc.ir_aligned_gpu.to(device, non_blocking=True)
                base_mask, tau, leak_meta = pipe.build_dust_mask_cuda(
                    rgb, ir_aligned_g, fc.bounds, defect_threshold=defect_threshold
                )
                fc.base_mask_gpu = base_mask.cpu()
                fc.tau_gpu = tau.cpu()
                fc.leak_meta = leak_meta
                fc.defect_threshold = defect_threshold
                fc.stats["defect_threshold"] = defect_threshold
                fc.stats["dye_leakage_model"] = leak_meta
            else:
                base_mask = fc.base_mask_gpu.to(device, non_blocking=True)

            refined = pipe.apply_mask_overrides(
                base_mask, erase_zones=fc.erase_zones, add_zones=fc.add_zones
            )
            rgb_clean, lama_tiles = pipe.inpaint_with_grain_cuda(
                rgb, refined, use_lama=self.use_lama
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            fc.rgb_clean_linear_u16 = (
                (rgb_clean.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0) * 65535.0)
                .round()
                .to(torch.uint16)
                .cpu()
                .numpy()
            )
            fc.mask_u8 = (
                (refined.squeeze(0).squeeze(0).clamp(0.0, 1.0) * 255.0)
                .round()
                .to(torch.uint8)
                .cpu()
                .numpy()
            )
            x0, y0, x1, y1 = fc.stats["active_bounds_xyxy"]
            active_cov = float((refined[:, :, y0:y1, x0:x1] > 0.25).float().mean().item() * 100.0)
            fc.stats["dust_mask_coverage_active_pct"] = round(active_cov, 4)
            fc.stats["erase_zones"] = fc.erase_zones
            fc.stats["add_zones"] = fc.add_zones
            fc.stats["lama_enabled"] = self.use_lama
            fc.stats["lama_tiles"] = lama_tiles
            fc.stats["last_refine_ms"] = round(elapsed_ms, 1)
            return fc

    def set_frame_transform(
        self,
        frame_index: int,
        rotation: int | None = None,
        auto_crop: bool | None = None,
        crop_inset_px: int | None = None,
        use_lama: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if rotation is not None:
                rot = (int(rotation) // 90 * 90) % 360
                self.rotations[frame_index] = rot
                if frame_index in self._cache:
                    self._cache[frame_index].stats["rotation"] = rot
            if auto_crop is not None:
                self.auto_crop = bool(auto_crop)
                for fc in self._cache.values():
                    fc.stats["auto_crop"] = self.auto_crop
            if crop_inset_px is not None:
                self.crop_inset_px = max(0, min(120, int(crop_inset_px)))
                for fc in self._cache.values():
                    fc.stats["crop_inset_px"] = self.crop_inset_px
            if use_lama is not None:
                self.use_lama = bool(use_lama)
            self._save_state_file()
            return {
                "ok": True,
                "frame_index": frame_index,
                "rotation": self.rotations.get(frame_index, 0),
                "auto_crop": self.auto_crop,
                "crop_inset_px": self.crop_inset_px,
                "use_lama": self.use_lama,
            }

    def set_grade(
        self, frame_index: int, grade_update: dict[str, Any], apply_to_roll: bool = False
    ) -> dict[str, Any]:
        with self._lock:
            pk = grade_update.get("profile_key", self.roll_profile_key)
            if pk in pipe.FILM_PROFILES:
                if apply_to_roll:
                    self.roll_profile_key = pk
            allowed = {
                "exposure_ev",
                "contrast",
                "temperature",
                "tint",
                "saturation",
                "black_point",
                "white_point",
                "toe_softness",
                "shoulder_rolloff",
                "gamma_contrast",
                "sharpen",
            }
            clean_upd = {k: float(v) for k, v in grade_update.items() if k in allowed and v is not None}
            if apply_to_roll:
                for info in self.list_frames():
                    fi = info["frame_index"]
                    cur = self.grades.get(fi, {})
                    cur.update(clean_upd)
                    self.grades[fi] = cur
                    if fi in self._cache:
                        self._cache[fi].grade = self._get_grade_for_frame(fi, self.roll_profile_key)
                        self._cache[fi].stats["grade"] = self._cache[fi].grade.to_dict()
            else:
                cur = self.grades.get(frame_index, {})
                cur.update(clean_upd)
                self.grades[frame_index] = cur
                if frame_index in self._cache:
                    self._cache[frame_index].grade = self._get_grade_for_frame(frame_index, pk)
                    self._cache[frame_index].stats["grade"] = self._cache[frame_index].grade.to_dict()
            self._save_state_file()
            return {"ok": True, "apply_to_roll": apply_to_roll, "grade": clean_upd}

    def lock_roll_anchors_from_frame(self, frame_index: int) -> dict[str, Any]:
        with self._lock:
            fc = self.ensure_frame_loaded(frame_index)
            self.roll_anchors = dict(fc.anchors)
            self._save_state_file()
            return {"ok": True, "roll_anchors": self.roll_anchors}

    def clear_roll_anchors(self) -> dict[str, Any]:
        with self._lock:
            self.roll_anchors = None
            self._save_state_file()
            return {"ok": True, "roll_anchors": None}

    def _aa_resize_u16_rgba(
        self, rgb_u16: np.ndarray, alpha_u16: np.ndarray | None, max_dim: int
    ) -> tuple[bytes, int, int]:
        h, w = rgb_u16.shape[:2]
        if max_dim >= max(h, w) or max_dim <= 0:
            pw, ph = w, h
            rgba = np.empty((ph, pw, 4), dtype=np.uint16)
            rgba[:, :, :3] = rgb_u16
            rgba[:, :, 3] = alpha_u16 if alpha_u16 is not None else 65535
            return rgba.tobytes(), int(pw), int(ph)

        scale = max_dim / float(max(h, w))
        pw = max(1, int(round(w * scale)))
        ph = max(1, int(round(h * scale)))
        # Area-filtered anti-aliased resize on RTX 4090 (eliminates jagged aliasing of ::step!)
        rgb_t = (
            torch.from_numpy(rgb_u16.astype(np.float32) / 65535.0)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self._device)
        )
        rgb_ds = torch.nn.functional.interpolate(rgb_t, size=(ph, pw), mode="area")
        rgba = np.empty((ph, pw, 4), dtype=np.uint16)
        rgba[:, :, :3] = (
            (rgb_ds.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0) * 65535.0)
            .round()
            .to(torch.uint16)
            .cpu()
            .numpy()
        )
        if alpha_u16 is not None:
            a_t = (
                torch.from_numpy(alpha_u16.astype(np.float32) / 65535.0)
                .unsqueeze(0)
                .unsqueeze(0)
                .to(self._device)
            )
            a_ds = torch.nn.functional.interpolate(a_t, size=(ph, pw), mode="area")
            rgba[:, :, 3] = (
                (a_ds.squeeze(0).squeeze(0).clamp(0.0, 1.0) * 65535.0)
                .round()
                .to(torch.uint16)
                .cpu()
                .numpy()
            )
        else:
            rgba[:, :, 3] = 65535
        return rgba.tobytes(), int(pw), int(ph)

    def get_preview_texture_bytes(self, frame_index: int, max_dim: int = 3000) -> tuple[bytes, dict[str, Any]]:
        """
        Pack clean linear RGB + refined IR mask as uint16 RGBA.
        Uses native 1:1 when max_dim >= full res, otherwise GPU area-filtered anti-aliased downsample.
        """
        fc = self.ensure_frame_loaded(frame_index)
        h, w = fc.rgb_clean_linear_u16.shape[:2]
        raw, pw, ph = self._aa_resize_u16_rgba(
            fc.rgb_clean_linear_u16, fc.mask_u8.astype(np.uint16) * 257, max_dim
        )
        header = {"width": pw, "height": ph, "full_width": int(w), "full_height": int(h)}
        return raw, header

    def get_dirty_texture_bytes(self, frame_index: int, max_dim: int = 3000) -> tuple[bytes, dict[str, Any]]:
        fc = self.ensure_frame_loaded(frame_index)
        raw, pw, ph = self._aa_resize_u16_rgba(fc.rgb_dirty_linear_u16, None, max_dim)
        return raw, {"width": pw, "height": ph}

    @torch.inference_mode()
    def render_preview_png(self, frame_index: int, out_dir: Path | None = None) -> dict[str, Any]:
        fc = self._cache.get(frame_index) or self.ensure_frame_loaded(frame_index)
        device = self._device
        rgb_clean = torch.from_numpy(fc.rgb_clean_linear_u16.astype(np.float32) / 65535.0).permute(2, 0, 1).unsqueeze(0).to(device)
        rgb_dirty = torch.from_numpy(fc.rgb_dirty_linear_u16.astype(np.float32) / 65535.0).permute(2, 0, 1).unsqueeze(0).to(device)
        profile = pipe.FILM_PROFILES[fc.profile_key]
        if fc.film_type == "negative":
            pos_srgb, _ = pipe.invert_negative_cuda(rgb_clean, profile, fc.bounds, anchors_override=fc.anchors, grade=fc.grade)
            dirty_srgb, _ = pipe.invert_negative_cuda(rgb_dirty, profile, fc.bounds, anchors_override=fc.anchors, grade=fc.grade)
        else:
            pos_srgb = pipe.linear_to_srgb(rgb_clean)
            dirty_srgb = pipe.linear_to_srgb(rgb_dirty)
        out_u16 = (pos_srgb.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0) * 65535.0).round().to(torch.uint16).cpu().numpy()
        dirty_u8 = (dirty_srgb.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()
        tau_u8 = ((1.0 - fc.tau_gpu.clamp(0.0, 1.0)).squeeze(0).squeeze(0) * 255.0).round().to(torch.uint8).cpu().numpy()

        pdir = out_dir or (self.roll_dir / f"inspect_frame_{frame_index}")
        pipe._save_preview_bundle(pdir, out_u16, fc.mask_u8, dirty_u8, tau_u8, fc.bounds)
        return {
            "ok": True,
            "preview_dir": str(pdir),
            "files": {
                "positive_clean": str(pdir / "positive_clean.png"),
                "mask_overlay": str(pdir / "mask_overlay.png"),
                "ir_dye_cancelled": str(pdir / "ir_dye_cancelled.png"),
                "crop_compare": str(pdir / "crop_compare_dirty_clean_tau_mask.png"),
            },
            "stats": fc.stats,
        }

    @torch.inference_mode()
    def export_frame(self, frame_index: int, out_dir: Path | None = None) -> dict[str, Any]:
        if tifffile is None:
            return {"ok": False, "error": "tifffile 未安装"}
        fc = self._cache.get(frame_index) or self.ensure_frame_loaded(frame_index)
        target_dir = Path(out_dir or self.export_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        device = self._device
        rgb_clean = torch.from_numpy(fc.rgb_clean_linear_u16.astype(np.float32) / 65535.0).permute(2, 0, 1).unsqueeze(0).to(device)
        profile = pipe.FILM_PROFILES[fc.profile_key]
        if fc.film_type == "negative":
            pos_srgb, _ = pipe.invert_negative_cuda(rgb_clean, profile, fc.bounds, anchors_override=fc.anchors, grade=fc.grade)
            out_suffix = "positive_16bit.tif"
        elif fc.film_type == "negative_raw":
            # 负片正扫归档：严格保留 16-bit 线性透过率（无反相、无 sRGB Gamma 烘培，供 NLP / ColorPerfect / 长期归档）
            pos_srgb = rgb_clean.clamp(0.0, 1.0)
            out_suffix = "neg_positive_raw_16bit.tif"
        else:
            pos_srgb = pipe.linear_to_srgb(rgb_clean)
            out_suffix = "positive_16bit.tif"
        out_u16 = (pos_srgb.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0) * 65535.0).round().to(torch.uint16).cpu().numpy()
        mask_out = fc.mask_u8

        # Apply auto-crop (active bounds + inset) before rotating
        if self.auto_crop:
            y0, y1, x0, x1 = fc.bounds
            ins = self.crop_inset_px
            cy0 = min(y0 + ins, y1 - 64)
            cy1 = max(y1 - ins, cy0 + 64)
            cx0 = min(x0 + ins, x1 - 64)
            cx1 = max(x1 - ins, cx0 + 64)
            out_u16 = np.ascontiguousarray(out_u16[cy0:cy1, cx0:cx1])
            mask_out = np.ascontiguousarray(mask_out[cy0:cy1, cx0:cx1])

        rot_deg = self.rotations.get(frame_index, 0) % 360
        if rot_deg:
            k = -(rot_deg // 90)
            out_u16 = np.ascontiguousarray(np.rot90(out_u16, k=k))
            mask_out = np.ascontiguousarray(np.rot90(mask_out, k=k))

        tif_path = target_dir / f"frame_{frame_index:02d}_{out_suffix}"
        mask_path = target_dir / f"frame_{frame_index:02d}_ir_mask.tif"
        meta_path = target_dir / f"frame_{frame_index:02d}_recipe.json"
        tifffile.imwrite(str(tif_path), out_u16, photometric="rgb")
        tifffile.imwrite(str(mask_path), mask_out)
        recipe = dict(fc.stats)
        recipe["exported_shape"] = list(out_u16.shape)
        recipe["exported_rotation"] = rot_deg
        recipe["exported_auto_crop"] = self.auto_crop
        recipe["exported_crop_inset_px"] = self.crop_inset_px
        meta_path.write_text(json.dumps(recipe, indent=2, ensure_ascii=False), encoding="utf-8")
        return {"ok": True, "frame_index": frame_index, "shape": list(out_u16.shape), "tiff_path": str(tif_path), "mask_path": str(mask_path), "recipe_path": str(meta_path)}

    def export_roll(self, out_dir: Path | None = None) -> dict[str, Any]:
        frames = self.list_frames()
        if not frames:
            return {"ok": False, "error": f"{self.roll_dir} 下没有已扫描帧"}
        exported = []
        for f in frames:
            exported.append(self.export_frame(f["frame_index"], out_dir=out_dir))
        return {"ok": True, "count": len(exported), "out_dir": str(out_dir or self.export_dir), "items": exported}
