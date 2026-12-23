from __future__ import annotations

import asyncio
import gc
import json
import os
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
import uvicorn

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from studio_core import StudioEngine  # noqa: E402
import rgbi_cuda_pipeline as pipe  # noqa: E402
import local_qwen_agent as qwen  # noqa: E402

WEB_UI_DIR = ROOT_DIR / "web-ui"
ENGINE = StudioEngine()
_VRAM_LOCK = threading.Lock()
_STRATA_LOCK = threading.Lock()


def _strata_url_and_key() -> tuple[str, str]:
    base_url = (os.environ.get("STRATA_BASE_URL") or "http://127.0.0.1:8080/v1").strip().rstrip("/")
    after = base_url.split("://", 1)[-1]
    if "/" not in after:
        base_url = f"{base_url}/v1"
    api_key = (os.environ.get("STRATA_API_KEY") or "").strip()
    return base_url, api_key


@contextmanager
def _elastic_vram_guard(target_reserve_mib: int = 7680):
    """Auto-borrow VRAM from Strata --vram-elastic before heavy PyTorch+big-lama work, then restore."""
    with _VRAM_LOCK:
        orig_reserve: int | None = None
        base_url, api_key = _strata_url_and_key()
        try:
            ok_vram, _, _ = qwen.check_vram_for_gpu_processing()
            if not ok_vram:
                cur = qwen.http_json("POST", f"{base_url}/vram", {}, api_key, timeout=5)
                if cur.get("status") == "ok" and "reserve_mib" in cur:
                    orig_reserve = int(cur["reserve_mib"])
                    qwen.http_json("POST", f"{base_url}/vram", {"reserve_mib": target_reserve_mib}, api_key, timeout=20)
                    time.sleep(0.2)
        except Exception:
            orig_reserve = None
        try:
            yield
        finally:
            if orig_reserve is not None:
                try:
                    try:
                        import lama_inpaint
                        lama_inpaint._LAMA_CACHE.clear()
                    except Exception:
                        pass
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    qwen.http_json("POST", f"{base_url}/vram", {"reserve_mib": orig_reserve}, api_key, timeout=20)
                except Exception:
                    pass


def _run_gpu_with_elastic(fn, *args, **kwargs):
    with _elastic_vram_guard():
        return fn(*args, **kwargs)


async def api_status(_: Request) -> JSONResponse:
    data = await asyncio.to_thread(ENGINE.scanner_status)
    data["frames"] = ENGINE.list_frames()
    data["rolls"] = ENGINE.list_rolls()
    data["active_roll"] = ENGINE.roll_dir.name
    data["export_dir"] = str(ENGINE.export_dir)
    data["has_prescan"] = (ENGINE.roll_dir / "contact_sheet_thumb.tiff").exists()
    data["prescan_count"] = ENGINE.get_prescan_info().get("frame_count", 0)
    data["scan_progress"] = ENGINE.get_scan_progress()
    data["roll_anchors"] = ENGINE.roll_anchors
    data["roll_profile_key"] = ENGINE.roll_profile_key
    data["roll_film_type"] = ENGINE.roll_film_type
    data["use_lama"] = ENGINE.use_lama
    data["auto_crop"] = ENGINE.auto_crop
    data["crop_inset_px"] = ENGINE.crop_inset_px
    data["rotations"] = {str(k): v for k, v in ENGINE.rotations.items()}
    data["profiles"] = {
        k: {
            "name": p.name,
            "crosstalk_matrix": [list(r) for r in p.crosstalk_matrix],
            "wb_density_shift": list(p.wb_density_shift),
            "gamma_contrast": p.gamma_contrast,
            "toe_softness": p.toe_softness,
            "shoulder_rolloff": p.shoulder_rolloff,
            "exposure_ev": p.exposure_ev,
            "saturation": p.saturation,
            "category": p.category,
            "process": p.process,
            "iso": p.iso,
            "base_type": p.base_type,
            "film_type_default": p.film_type_default,
            "ir_enabled": p.ir_enabled,
            "recommended_samples": p.recommended_samples,
            "grain_note": p.grain_note,
        }
        for k, p in pipe.FILM_PROFILES.items()
    }
    return JSONResponse(data)


async def api_frames(_: Request) -> JSONResponse:
    return JSONResponse({"ok": True, "frames": ENGINE.list_frames(), "roll_anchors": ENGINE.roll_anchors})


async def api_frame_load(request: Request) -> JSONResponse:
    frame_idx = int(request.path_params["frame_idx"])
    body = await _json_body(request)
    try:
        fc = await asyncio.to_thread(
            _run_gpu_with_elastic,
            ENGINE.ensure_frame_loaded,
            frame_idx,
            body.get("profile_key"),
            body.get("film_type"),
            float(body["defect_threshold"]) if "defect_threshold" in body and body["defect_threshold"] is not None else None,
            bool(body.get("force_recompute", False)),
        )
        return JSONResponse({"ok": True, "stats": fc.stats})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


async def api_frame_clean_texture(request: Request) -> Response:
    frame_idx = int(request.path_params["frame_idx"])
    max_dim = int(request.query_params.get("max_dim", "3000"))
    try:
        raw, meta = await asyncio.to_thread(ENGINE.get_preview_texture_bytes, frame_idx, max_dim)
        return Response(
            content=raw,
            media_type="application/octet-stream",
            headers={
                "X-Width": str(meta["width"]),
                "X-Height": str(meta["height"]),
                "X-Full-Width": str(meta["full_width"]),
                "X-Full-Height": str(meta["full_height"]),
                "Cache-Control": "no-store",
            },
        )
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


async def api_frame_dirty_texture(request: Request) -> Response:
    frame_idx = int(request.path_params["frame_idx"])
    max_dim = int(request.query_params.get("max_dim", "3000"))
    try:
        raw, meta = await asyncio.to_thread(ENGINE.get_dirty_texture_bytes, frame_idx, max_dim)
        return Response(
            content=raw,
            media_type="application/octet-stream",
            headers={
                "X-Width": str(meta["width"]),
                "X-Height": str(meta["height"]),
                "Cache-Control": "no-store",
            },
        )
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


async def api_frame_refine(request: Request) -> JSONResponse:
    frame_idx = int(request.path_params["frame_idx"])
    body = await _json_body(request)
    try:
        fc = await asyncio.to_thread(
            _run_gpu_with_elastic,
            ENGINE.refine_mask,
            frame_idx,
            body.get("erase_zones"),
            body.get("add_zones"),
            bool(body.get("reset", False)),
            float(body["defect_threshold"]) if "defect_threshold" in body and body["defect_threshold"] is not None else None,
        )
        return JSONResponse({"ok": True, "stats": fc.stats})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


async def api_frame_grade(request: Request) -> JSONResponse:
    frame_idx = int(request.path_params["frame_idx"])
    body = await _json_body(request)
    try:
        res = await asyncio.to_thread(
            ENGINE.set_grade, frame_idx, body.get("grade", body), bool(body.get("apply_to_roll", False))
        )
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


async def api_roll_lock_anchors(request: Request) -> JSONResponse:
    frame_idx = int(request.path_params["frame_idx"])
    try:
        res = await asyncio.to_thread(ENGINE.lock_roll_anchors_from_frame, frame_idx)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


async def api_roll_clear_anchors(_: Request) -> JSONResponse:
    return JSONResponse(await asyncio.to_thread(ENGINE.clear_roll_anchors))


async def api_frame_transform(request: Request) -> JSONResponse:
    frame_idx = int(request.path_params["frame_idx"])
    body = await _json_body(request)
    res = await asyncio.to_thread(
        ENGINE.set_frame_transform,
        frame_idx,
        body.get("rotation"),
        body.get("auto_crop"),
        body.get("crop_inset_px"),
        body.get("use_lama"),
    )
    return JSONResponse(res)


async def api_export_frame(request: Request) -> JSONResponse:
    frame_idx = int(request.path_params["frame_idx"])
    try:
        res = await asyncio.to_thread(_run_gpu_with_elastic, ENGINE.export_frame, frame_idx)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


async def api_export_roll(_: Request) -> JSONResponse:
    try:
        res = await asyncio.to_thread(_run_gpu_with_elastic, ENGINE.export_roll)
        return JSONResponse(res)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


async def api_scan_frame(request: Request) -> JSONResponse:
    body = await _json_body(request)
    frame_idx = int(body.get("frame_index", 1))
    fx = float(body.get("focus_x", 0.5))
    fy = float(body.get("focus_y", 0.5))
    samples = int(body.get("samples", 1))
    dpi = int(body.get("dpi", 4000))
    film = str(body.get("film", "negative"))
    hw_film = "negative" if film == "negative_raw" else film
    use_ir = hw_film != "mono"
    res = await asyncio.to_thread(ENGINE.capture_rgbi, frame_idx, (fx, fy), dpi, samples, hw_film, use_ir)
    if res.get("ok") and film == "negative_raw":
        ENGINE.roll_film_type = "negative_raw"
        ENGINE._save_state_file()
    return JSONResponse(res)


async def api_prescan_info(_: Request) -> JSONResponse:
    return JSONResponse(await asyncio.to_thread(ENGINE.get_prescan_info))


async def api_prescan_sheet(request: Request) -> Response:
    invert = request.query_params.get("invert", "1") != "0"
    try:
        png_bytes = await asyncio.to_thread(ENGINE.render_prescan_sheet_png, invert)
        return Response(content=png_bytes, media_type="image/png", headers={"Cache-Control": "no-store"})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)


async def api_prescan_run(request: Request) -> JSONResponse:
    body = await _json_body(request)
    film = str(body.get("film", ENGINE.roll_film_type or "negative"))
    res = await asyncio.to_thread(ENGINE.start_prescan_job, film)
    return JSONResponse(res, status_code=200 if res.get("ok") else 409)


async def api_scan_batch(request: Request) -> JSONResponse:
    body = await _json_body(request)
    frame_indices = body.get("frame_indices") or []
    dpi = int(body.get("dpi", 4000))
    samples = int(body.get("samples", 4))
    film = str(body.get("film", ENGINE.roll_film_type or "negative"))
    infrared = bool(body.get("infrared", True))
    lock_ae = bool(body.get("lock_ae", True))
    eject_after = bool(body.get("eject_after", False))
    res = await asyncio.to_thread(ENGINE.start_batch_scan_job, frame_indices, dpi, samples, film, infrared, lock_ae, eject_after)
    return JSONResponse(res, status_code=200 if res.get("ok") else 409)


async def api_scan_progress(_: Request) -> JSONResponse:
    return JSONResponse(ENGINE.get_scan_progress())


async def api_scan_cancel(_: Request) -> JSONResponse:
    return JSONResponse(ENGINE.request_cancel_scan())


def _frame_positive_u8_cpu(frame_idx: int) -> tuple[np.ndarray, np.ndarray | None]:
    """Build current positive RGB u8 (+ mask u8 if available) purely on CPU (0 VRAM)."""
    fc = ENGINE._cache.get(frame_idx)
    if fc is not None:
        rgb_lin = torch.from_numpy(fc.rgb_clean_linear_u16.astype(np.float32) / 65535.0).permute(2, 0, 1).unsqueeze(0)
        profile = pipe.FILM_PROFILES[fc.profile_key]
        if fc.film_type == "negative":
            pos_srgb, _ = pipe.invert_negative_cuda(rgb_lin, profile, fc.bounds, anchors_override=fc.anchors, grade=fc.grade)
        else:
            pos_srgb = pipe.linear_to_srgb(rgb_lin)
        if ENGINE.auto_crop:
            y0, y1, x0, x1 = fc.bounds
            ins = ENGINE.crop_inset_px
            cy0, cy1 = min(y0 + ins, y1 - 64), max(y1 - ins, y0 + ins + 64)
            cx0, cx1 = min(x0 + ins, x1 - 64), max(x1 - ins, x0 + ins + 64)
            pos_srgb = pos_srgb[:, :, cy0:cy1, cx0:cx1]
            mask_u8 = np.ascontiguousarray(fc.mask_u8[cy0:cy1, cx0:cx1])
        else:
            mask_u8 = fc.mask_u8
        rgb_u8 = (pos_srgb.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).numpy()
        rot = ENGINE.rotations.get(frame_idx, 0) % 360
        if rot:
            k = -(rot // 90)
            rgb_u8 = np.ascontiguousarray(np.rot90(rgb_u8, k=k))
            mask_u8 = np.ascontiguousarray(np.rot90(mask_u8, k=k))
        return rgb_u8, mask_u8

    tp = ENGINE.export_dir / f"frame_{frame_idx:02d}_positive_16bit.tif"
    mp = ENGINE.export_dir / f"frame_{frame_idx:02d}_ir_mask.tif"
    if not tp.exists():
        raise FileNotFoundError(f"第 {frame_idx} 帧尚未载入缓存且无导出 TIFF")
    rgb_u8 = qwen._read_rgb_u8_cpu(tp)
    mask_u8 = None
    if mp.exists():
        import tifffile
        mraw = tifffile.imread(str(mp))
        if mraw.ndim == 3:
            mraw = mraw[:, :, 0]
        mask_u8 = mraw if mraw.dtype == np.uint8 else (mraw.astype(np.float32) * (255.0 / 65535.0)).astype(np.uint8)
    return rgb_u8, mask_u8


async def api_qwen4_status(_: Request) -> JSONResponse:
    def _check() -> dict[str, Any]:
        ok_vram, free_mib, total_mib = qwen.check_vram_for_gpu_processing()
        base_url, api_key = _strata_url_and_key()
        out: dict[str, Any] = {
            "ok": False,
            "base_url": base_url,
            "vram_free_mib": free_mib,
            "vram_total_mib": total_mib,
            "full_gpu_ready": ok_vram,
            "elastic_vram": False,
        }
        try:
            mid = qwen.resolve_model(base_url, "auto", api_key)
            out["ok"] = True
            out["model"] = mid
            try:
                vr = qwen.http_json("POST", f"{base_url}/vram", {}, api_key, timeout=4)
                if vr.get("status") == "ok":
                    out["elastic_vram"] = True
                    out["reserve_mib"] = vr.get("reserve_mib")
                    out["expert_slots"] = vr.get("expert_slots")
                    out["expert_slots_full"] = vr.get("expert_slots_full")
            except Exception:
                pass
        except Exception as exc:
            out["error"] = str(exc)
        return out

    return JSONResponse(await asyncio.to_thread(_check))


async def api_qwen4_inspect(request: Request) -> JSONResponse:
    frame_idx = int(request.path_params["frame_idx"])

    def _run() -> dict[str, Any]:
        with _STRATA_LOCK:
            base_url, api_key = _strata_url_and_key()
            mid = qwen.resolve_model(base_url, "auto", api_key)
            rgb_u8, _ = _frame_positive_u8_cpu(frame_idx)
            h, w = rgb_u8.shape[:2]
            sc = min(1.0, 1024.0 / float(max(h, w)))
            t = torch.from_numpy(rgb_u8.astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
            if sc < 1.0:
                t = F.interpolate(t, size=(max(1, int(round(h * sc))), max(1, int(round(w * sc)))), mode="area")
            small = t.squeeze(0).permute(1, 2, 0).round().clamp(0, 255).to(torch.uint8).numpy()
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                tmp_png = Path(tf.name)
            try:
                pipe._write_png_rgb8(tmp_png, small)
                data_url = "data:image/png;base64," + __import__("base64").b64encode(tmp_png.read_bytes()).decode("ascii")
            finally:
                tmp_png.unlink(missing_ok=True)
            res = qwen.ask_qwen_vision_json(
                base_url,
                mid,
                api_key,
                qwen.INSPECT_SYSTEM,
                f"请按【质量第一】标准检视胶片第 {frame_idx} 帧并返回 JSON 质检结果。",
                [data_url],
            )
            return {"ok": True, "model": mid, "frame_index": frame_idx, "result": res}

    try:
        return JSONResponse(await asyncio.to_thread(_run))
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


async def api_qwen4_verify_crop(request: Request) -> JSONResponse:
    frame_idx = int(request.path_params["frame_idx"])

    def _run() -> dict[str, Any]:
        with _STRATA_LOCK:
            base_url, api_key = _strata_url_and_key()
            mid = qwen.resolve_model(base_url, "auto", api_key)
            rgb_u8, mask_u8 = _frame_positive_u8_cpu(frame_idx)
            if mask_u8 is None:
                raise RuntimeError("当前帧没有 IR 掩码，请先加载该帧。")
            h, w = rgb_u8.shape[:2]
            x0, y0, x1, y1, cov_pct = qwen._find_worst_dust_box(mask_u8, crop_size=512)
            qa_dir = ENGINE.export_dir / "qwen4_crop_qa"
            strip_path = qa_dir / f"frame_{frame_idx:02d}_crop_qa.png"
            data_url = qwen._build_3panel_crop_qa_png(rgb_u8, mask_u8, (x0, y0, x1, y1), strip_path)
            norm_box = [round(x0 / w, 4), round(y0 / h, 4), round(x1 / w, 4), round(y1 / h, 4)]
            verdict = qwen.ask_qwen_vision_json(
                base_url,
                mid,
                api_key,
                qwen.CROP_QA_SYSTEM,
                f"第 {frame_idx:02d} 帧高密缺陷切片（局部 IR 掩码占比 {cov_pct:.2f}%），请检查是否存在误杀、涂抹/白边或漏修。",
                [data_url],
                max_tokens=900,
            )
            verdict["norm_box_xyxy"] = norm_box
            verdict["local_mask_pct"] = round(cov_pct, 2)
            verdict["crop_file"] = str(strip_path)
            return {"ok": True, "model": mid, "frame_index": frame_idx, "result": verdict}

    try:
        return JSONResponse(await asyncio.to_thread(_run))
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


async def api_qwen4_plan_roll(_: Request) -> JSONResponse:
    def _run() -> dict[str, Any]:
        with _STRATA_LOCK:
            base_url, api_key = _strata_url_and_key()
            mid = qwen.resolve_model(base_url, "auto", api_key)
            sheets = sorted(ENGINE.export_dir.glob("roll_contact_sheet_*.png"))
            img = sheets[-1] if sheets else (ENGINE.roll_dir / "contact_sheet_thumb.tiff")
            if not img.exists():
                raise FileNotFoundError(f"未找到整卷总览图（{ENGINE.export_dir}/roll_contact_sheet_*.png）")
            data_url = qwen.image_to_png_data_url_cpu(img, max_side=1280)
            sys_p = (
                "你是 Nikon Coolscan 5000 ED 扫描总监，原则是【质量第一，不惜时间换最高画质】。"
                "请阅读这张整卷预扫缩略图，输出合法 JSON："
                '{"notes":"整体评估","default_dpi":4000,"default_bit_depth":16,"default_ir":true,'
                '"frames":[{"frame_index":1,"subject":"主体","focus_xy":[0.5,0.5],"samples":4,'
                '"disable_auto_crop":false,"reason":"原因"}]}。'
                "普通清晰场景至少 2x 多采样，人像/暗景/大光比/逆光/精细纹理一律 4x 或 8x；深黑背景防误裁设 disable_auto_crop=true。"
            )
            res = qwen.ask_qwen_vision_json(
                base_url,
                mid,
                api_key,
                sys_p,
                "请为这卷胶片制定【质量第一】的 4000 DPI 16-bit RGB+IR 扫描计划。",
                [data_url],
                max_tokens=8192,
            )
            out_path = ENGINE.export_dir / "qwen4_scan_plan_hq.json"
            out_path.write_text(json.dumps({"model": mid, "policy": "quality_first", "plan": res}, indent=2, ensure_ascii=False), encoding="utf-8")
            frames = res.get("frames") or []
            return {"ok": True, "model": mid, "frame_count": len(frames), "notes": res.get("notes", ""), "plan_path": str(out_path)}

    try:
        return JSONResponse(await asyncio.to_thread(_run))
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


async def api_rolls(_: Request) -> JSONResponse:
    return JSONResponse({"ok": True, "active_roll": ENGINE.roll_dir.name, "rolls": ENGINE.list_rolls()})


async def api_rolls_switch(request: Request) -> JSONResponse:
    body = await _json_body(request)
    roll_name = str(body.get("roll_name", ""))
    res = await asyncio.to_thread(ENGINE.switch_roll, roll_name, bool(body.get("create_if_missing", True)))
    return JSONResponse(res, status_code=200 if res.get("ok") else 400)


async def _json_body(request: Request) -> dict[str, Any]:
    raw = await request.body()
    if not raw:
        return {}
    return json.loads(raw.decode("utf-8"))


async def index(_: Request) -> FileResponse:
    return FileResponse(WEB_UI_DIR / "index.html")


routes = [
    Route("/", index),
    Route("/api/status", api_status, methods=["GET"]),
    Route("/api/frames", api_frames, methods=["GET"]),
    Route("/api/frames/{frame_idx:int}/load", api_frame_load, methods=["POST"]),
    Route("/api/frames/{frame_idx:int}/clean_texture", api_frame_clean_texture, methods=["GET"]),
    Route("/api/frames/{frame_idx:int}/dirty_texture", api_frame_dirty_texture, methods=["GET"]),
    Route("/api/frames/{frame_idx:int}/refine", api_frame_refine, methods=["POST"]),
    Route("/api/frames/{frame_idx:int}/grade", api_frame_grade, methods=["POST"]),
    Route("/api/frames/{frame_idx:int}/transform", api_frame_transform, methods=["POST"]),
    Route("/api/frames/{frame_idx:int}/export", api_export_frame, methods=["POST"]),
    Route("/api/roll/lock_anchors/{frame_idx:int}", api_roll_lock_anchors, methods=["POST"]),
    Route("/api/roll/clear_anchors", api_roll_clear_anchors, methods=["POST"]),
    Route("/api/roll/export", api_export_roll, methods=["POST"]),
    Route("/api/rolls", api_rolls, methods=["GET"]),
    Route("/api/rolls/switch", api_rolls_switch, methods=["POST"]),
    Route("/api/prescan", api_prescan_info, methods=["GET"]),
    Route("/api/prescan/sheet.png", api_prescan_sheet, methods=["GET"]),
    Route("/api/prescan/run", api_prescan_run, methods=["POST"]),
    Route("/api/scan/frame", api_scan_frame, methods=["POST"]),
    Route("/api/scan/batch", api_scan_batch, methods=["POST"]),
    Route("/api/scan/progress", api_scan_progress, methods=["GET"]),
    Route("/api/scan/cancel", api_scan_cancel, methods=["POST"]),
    Route("/api/qwen4/status", api_qwen4_status, methods=["GET"]),
    Route("/api/qwen4/inspect/{frame_idx:int}", api_qwen4_inspect, methods=["POST"]),
    Route("/api/qwen4/verify_crop/{frame_idx:int}", api_qwen4_verify_crop, methods=["POST"]),
    Route("/api/qwen4/plan_roll", api_qwen4_plan_roll, methods=["POST"]),
]
if WEB_UI_DIR.exists():
    routes.append(Mount("/static", StaticFiles(directory=str(WEB_UI_DIR)), name="static"))

app = Starlette(routes=routes)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Width", "X-Height", "X-Full-Width", "X-Full-Height"],
)


def _pick_available_port(host: str, preferred: int) -> int:
    import socket

    candidates: list[int] = []
    for p in (preferred, 18765, 18766, 18767, 18768, 28765, 0):
        if p not in candidates:
            candidates.append(p)
    for p in candidates:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind((host, p))
            return int(sock.getsockname()[1])
        except OSError:
            continue
        finally:
            sock.close()
    raise RuntimeError(f"无法在 {host} 上找到任何可用端口（已尝试 {candidates}）")


if __name__ == "__main__":
    host = os.environ.get("STUDIO_HOST", "127.0.0.1")
    preferred_port = int(os.environ.get("STUDIO_PORT", "8765"))
    port = _pick_available_port(host, preferred_port)
    if port != preferred_port:
        print(f"[提示] 端口 {preferred_port} 被系统保留或占用，已自动切换至 {port}")
    print(f"Coolscan 5000 Studio UI -> http://{host}:{port}", flush=True)
    uvicorn.run(app, host=host, port=port, log_level="info")
