from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR / "gpu-engine"))
import rgbi_cuda_pipeline as pipe  # noqa: E402

_THINK_RE = re.compile(r"<think\b[^>]*>.*?</think>", re.IGNORECASE | re.DOTALL)
_FENCE_RE = re.compile(r"```(?:json)?\s*\r?\n?(.*?)\r?\n?```", re.IGNORECASE | re.DOTALL)

# Quality-first constants: never compromise scan resolution, bit depth, or AI repair quality.
MIN_FREE_VRAM_MIB_FOR_FULL_GPU = 6144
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


DEFAULT_ROLL_DIR = _resolve_default_roll_dir()
DEFAULT_EXPORT_DIR = ROOT_DIR / "exports" / DEFAULT_ROLL_DIR.name


def get_strata_cfg(args: argparse.Namespace) -> tuple[str, str, str]:
    base_url = (args.base_url or os.environ.get("STRATA_BASE_URL") or "http://127.0.0.1:8080/v1").strip().rstrip("/")
    after = base_url.split("://", 1)[-1]
    if "/" not in after:
        base_url = f"{base_url}/v1"
    model = (args.model or os.environ.get("STRATA_MODEL") or "auto").strip()
    api_key = (args.api_key or os.environ.get("STRATA_API_KEY") or "").strip()
    return base_url, model, api_key


def http_json(method: str, url: str, body: dict[str, Any] | None, api_key: str, timeout: int = 180) -> dict[str, Any]:
    headers = {"Accept": "application/json"}
    data = None
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url=url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:600]
        except Exception:
            pass
        if exc.code == 401:
            raise RuntimeError(
                f"Strata 返回 401 未经授权 ({url})。请先在 Strata 客户端点击「连接 API 模型」获取本地 API Key，"
                "然后通过环境变量 STRATA_API_KEY 或 --api-key 传入。"
            ) from exc
        raise RuntimeError(f"Strata HTTP {exc.code}: {detail or exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"无法连接本地 Strata ({url}): {exc.reason}") from exc
    return json.loads(raw)


def resolve_model(base_url: str, configured: str, api_key: str) -> str:
    if configured and configured.lower() != "auto":
        return configured
    resp = http_json("GET", f"{base_url}/models", None, api_key, timeout=15)
    entries = resp.get("data") or []
    for item in entries:
        if isinstance(item, dict) and item.get("id"):
            return str(item["id"]).strip()
    raise RuntimeError(f"未在 {base_url}/models 中发现已加载模型")


def extract_json_obj(text: str) -> dict[str, Any]:
    cleaned = _THINK_RE.sub("", text).strip()
    candidates = [cleaned] + [m.strip() for m in reversed(_FENCE_RE.findall(cleaned))]
    decoder = json.JSONDecoder()
    for cand in candidates:
        if not cand:
            continue
        try:
            val = json.loads(cand)
            if isinstance(val, dict):
                return val
        except json.JSONDecodeError:
            pass
        for i, ch in enumerate(cand):
            if ch == "{":
                try:
                    val, _ = decoder.raw_decode(cand, i)
                    if isinstance(val, dict):
                        return val
                except json.JSONDecodeError:
                    continue
    raise ValueError(f"模型未返回有效 JSON 对象，原文片段: {cleaned[:300]}")


def check_vram_for_gpu_processing() -> tuple[bool, float, float]:
    """Never degrade FP32 / big-lama quality silently when Strata occupies GPU VRAM."""
    try:
        import subprocess
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        free_mib, total_mib = [float(x.strip()) for x in out.split(",")[:2]]
        return (free_mib >= MIN_FREE_VRAM_MIB_FOR_FULL_GPU), round(free_mib, 1), round(total_mib, 1)
    except Exception:
        if not torch.cuda.is_available():
            return False, 0.0, 0.0
        free_b, total_b = torch.cuda.mem_get_info(0)
        free_mib = free_b / (1024**2)
        total_mib = total_b / (1024**2)
        return (free_mib >= MIN_FREE_VRAM_MIB_FOR_FULL_GPU), round(free_mib, 1), round(total_mib, 1)


def image_to_png_data_url_cpu(img_path: Path, max_side: int = 1024) -> str:
    """Pure-CPU image loader & area-downsampler (0 bytes VRAM touched while Strata holds GPU)."""
    suf = img_path.suffix.lower()
    if suf == ".png":
        raw = img_path.read_bytes()
        # Return existing PNG directly if already reasonably compact (< 2.5 MB)
        if len(raw) <= 2_500_000:
            return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
        # Pure-CPU resize fallback for large PNGs using built-in Windows System.Drawing (0 VRAM, no pip deps)
        import subprocess
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
            tmp_jpg = Path(tf.name)
        ps_cmd = (
            "Add-Type -AssemblyName System.Drawing; "
            f"$s=[System.Drawing.Bitmap]::FromFile('{str(img_path).replace(chr(39), chr(39)*2)}'); "
            f"$m={int(max_side)}; $sc=[Math]::Min(1.0, $m/[Math]::Max($s.Width,$s.Height)); "
            "$nw=[Math]::Max(1,[int][Math]::Round($s.Width*$sc)); "
            "$nh=[Math]::Max(1,[int][Math]::Round($s.Height*$sc)); "
            "$d=New-Object System.Drawing.Bitmap($nw,$nh); "
            "$g=[System.Drawing.Graphics]::FromImage($d); "
            "$g.InterpolationMode=[System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic; "
            "$g.DrawImage($s,0,0,$nw,$nh); $g.Dispose(); $s.Dispose(); "
            "$enc=[System.Drawing.Imaging.ImageCodecInfo]::GetImageEncoders()|Where-Object{$_.MimeType -eq 'image/jpeg'}; "
            "$ep=New-Object System.Drawing.Imaging.EncoderParameters(1); "
            "$ep.Param[0]=New-Object System.Drawing.Imaging.EncoderParameter([System.Drawing.Imaging.Encoder]::Quality,92L); "
            f"$d.Save('{str(tmp_jpg).replace(chr(39), chr(39)*2)}',$enc,$ep); $d.Dispose()"
        )
        try:
            subprocess.check_call(["powershell", "-NoProfile", "-Command", ps_cmd], timeout=20)
            encoded = base64.b64encode(tmp_jpg.read_bytes()).decode("ascii")
        finally:
            tmp_jpg.unlink(missing_ok=True)
        return "data:image/jpeg;base64," + encoded

    arr = tifffile.imread(str(img_path))
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    arr = arr[:, :, :3]
    if arr.dtype == np.uint16:
        arr_f = arr.astype(np.float32) / 65535.0
    else:
        arr_f = arr.astype(np.float32) / 255.0

    h, w = arr_f.shape[:2]
    sc = min(1.0, max_side / float(max(h, w)))
    t = torch.from_numpy(arr_f).permute(2, 0, 1).unsqueeze(0)  # CPU tensor
    if sc < 1.0:
        nh, nw = max(1, int(round(h * sc))), max(1, int(round(w * sc)))
        t = F.interpolate(t, size=(nh, nw), mode="area")
    u8 = (t.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).numpy()

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp_png = Path(tf.name)
    try:
        pipe._write_png_rgb8(tmp_png, u8)
        encoded = base64.b64encode(tmp_png.read_bytes()).decode("ascii")
    finally:
        tmp_png.unlink(missing_ok=True)
    return "data:image/png;base64," + encoded


def ask_qwen_vision_json(
    base_url: str,
    model: str,
    api_key: str,
    system_prompt: str,
    user_text: str,
    image_data_urls: list[str],
    temperature: float = 0.1,
    max_tokens: int = 1600,
) -> dict[str, Any]:
    content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    for url in image_data_urls:
        content.append({"type": "image_url", "image_url": {"url": url}})
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
        "response_format": {"type": "json_object"},
    }
    resp = http_json("POST", f"{base_url}/chat/completions", payload, api_key, timeout=240)
    choices = resp.get("choices") or []
    if not choices:
        raise RuntimeError(f"Strata 响应缺少 choices: {str(resp)[:500]}")
    msg = choices[0].get("message") or {}
    text = msg.get("content") or msg.get("reasoning_content") or ""
    if not isinstance(text, str):
        text = json.dumps(text, ensure_ascii=False)
    return extract_json_obj(text)


INSPECT_SYSTEM = """你是专业胶片扫描质检总监，原则是【质量第一，一切以照片画质为先】。
请严格只输出一个合法 JSON 对象，字段如下：
{
  "subject": "简短中文主体描述",
  "rotation_needed_deg": 0,
  "focus_xy": [0.5, 0.5],
  "recommended_samples": 4,
  "disable_auto_crop": false,
  "sharpness_ok": true,
  "exposure_issue": "none|underexposed|overexposed|high_contrast",
  "dust_or_artifact_suspect": false,
  "quality_score": 8,
  "action": "keep|rotate|disable_crop_reexport|rescan_multisample|manual_mask_review",
  "reason": "不超过40字的中文原因"
}
规则：
- rotation_needed_deg 仅允许 0/90/180/270（使画面摆正需要顺时针旋转的角度）。
- focus_xy 为归一化坐标 [x, y]（0~1），指向最重要的视觉主体（人像必须指向眼睛）。
- recommended_samples 质量优先：普通清晰日光帧用 2，人像/大光比/暗景/逆光/精细植物猫毛纹理用 4 或 8。
- 若画面存在大面积深黑背景（如黑底花卉/夜景），为防误裁主体，disable_auto_crop 设为 true。"""


def cmd_status(args: argparse.Namespace) -> None:
    ok_vram, free_mib, total_mib = check_vram_for_gpu_processing()
    print(f"[GPU] RTX 可用显存: {free_mib:.0f} / {total_mib:.0f} MiB | 满血 PyTorch+big-lama 就绪: {ok_vram} (要求 >= {MIN_FREE_VRAM_MIB_FOR_FULL_GPU} MiB)")
    if not ok_vram:
        print("  -> 质量第一保护策略：当前显存被占用，严禁降画质并行！请先用纯 CPU 视觉巡检模式 (inspect-roll / verify-crops)，扫片与 GPU 满血处理时再释放显存。")
    base_url, model, api_key = get_strata_cfg(args)
    try:
        mid = resolve_model(base_url, model, api_key)
        print(f"[Strata] 在线 | URL={base_url} | Model={mid}")
    except Exception as exc:
        print(f"[Strata] 暂不可直连: {exc}")


def cmd_inspect_roll(args: argparse.Namespace) -> None:
    base_url, model, api_key = get_strata_cfg(args)
    mid = resolve_model(base_url, model, api_key)
    in_dir: Path = args.images_dir
    if not in_dir.exists():
        raise SystemExit(f"目录不存在: {in_dir}")

    # Prefer PNGs if present (fast, 0 VRAM), otherwise TIFFs read cleanly on CPU.
    files = sorted(
        [
            p
            for p in in_dir.iterdir()
            if p.is_file()
            and (
                (p.suffix.lower() == ".png" and "ui_screenshot" not in p.name and "lama_fence" not in p.name)
                or (p.suffix.lower() in {".tif", ".tiff"} and "positive_16bit" in p.name)
            )
        ]
    )
    if args.limit > 0:
        files = files[: args.limit]
    if not files:
        raise SystemExit(f"未在 {in_dir} 找到可巡检的成片 PNG 或 *_positive_16bit.tif")

    print(f"[Qwen4 Vision 质量第一巡检] 模型={mid} | 共 {len(files)} 张 | 纯 CPU 编码 (0 显存占用)", flush=True)
    report: list[dict[str, Any]] = []
    for i, fp in enumerate(files, 1):
        print(f"[{i}/{len(files)}] 正在检视 {fp.name} ...", flush=True)
        try:
            data_url = image_to_png_data_url_cpu(fp, max_side=args.max_side)
            res = ask_qwen_vision_json(
                base_url,
                mid,
                api_key,
                INSPECT_SYSTEM,
                f"请按【质量第一】标准检视胶片扫描图 `{fp.name}` 并返回 JSON 质检结果。",
                [data_url],
            )
            res["file"] = fp.name
            report.append(res)
            print(
                f"  -> {res.get('quality_score')}/10 | 旋转={res.get('rotation_needed_deg')}° | "
                f"建议采样={res.get('recommended_samples')}x | 动作={res.get('action')} | {res.get('reason')}",
                flush=True,
            )
        except Exception as exc:
            print(f"  -> 跳过 {fp.name}: {exc}", flush=True)
            report.append({"file": fp.name, "error": str(exc)})

    out_path = args.out or (in_dir / "qwen4_quality_report.json")
    out_path.write_text(json.dumps({"model": mid, "mode": "quality_first", "items": report}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[完成] 质检报告已保存: {out_path}")


def cmd_plan_scan(args: argparse.Namespace) -> None:
    """Ask local Qwen4 Vision to inspect a contact sheet & generate a quality-first scan plan."""
    base_url, model, api_key = get_strata_cfg(args)
    mid = resolve_model(base_url, model, api_key)
    img = args.contact_sheet
    if not img.exists():
        raise SystemExit(f"预扫总览图不存在: {img}")

    data_url = image_to_png_data_url_cpu(img, max_side=1280)
    sys_p = (
        "你是 Nikon Coolscan 5000 ED 扫描总监，原则是【质量第一，不惜时间换最高画质】。"
        "请阅读这张整卷预扫缩略图，输出合法 JSON："
        '{"notes":"整体评估","default_dpi":4000,"default_bit_depth":16,"default_ir":true,'
        '"frames":[{"frame_index":1,"subject":"主体","focus_xy":[0.5,0.5],"samples":4,'
        '"disable_auto_crop":false,"reason":"原因"}]}。'
        "普通清晰场景至少 2x 多采样，人像/暗景/大光比/逆光/精细纹理一律 4x 或 8x；深黑背景防误裁设 disable_auto_crop=true。"
    )
    res = ask_qwen_vision_json(
        base_url,
        mid,
        api_key,
        sys_p,
        "请为这卷胶片制定【质量第一】的 4000 DPI 16-bit RGB+IR 扫描计划。",
        [data_url],
        max_tokens=8192,
    )
    out_path = args.out or (img.parent / "qwen4_scan_plan.json")
    out_path.write_text(json.dumps({"model": mid, "policy": "quality_first", "plan": res}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[完成] 质量优先扫描计划已保存: {out_path}")


import shutil
import time
import re as _re_extra

_FRAME_NUM_RE = _re_extra.compile(r"(?:frame|scan)_(\d+)", _re_extra.IGNORECASE)

CROP_QA_SYSTEM = """你是专业胶片扫描红外除尘质检总监，原则是【质量第一，宁可手工复查也绝不误伤眼睛、高光、边缘或纹理】。
你会收到一张 3 联局部放大切片图：
- 左图：除尘修复后的成片 512×512 切片
- 中图：同一区域叠加红外 IR 掩码（半透明珊瑚红 = 被算法判定为灰尘/划痕并修补的区域）
- 右图：中心 256×256 区域的 2× 放大细节

请严格只输出一个合法 JSON 对象：
{
  "mask_false_positive": false,
  "smearing_or_halo": false,
  "residual_defect": false,
  "defect_type": "dust|hair_scratch|highlight_false_positive|dark_structure_false_positive|none",
  "confidence": 0.85,
  "action": "pass|erase_mask_review|increase_threshold|decrease_threshold|rescan_higher_samples",
  "reason": "不超过45字的中文判断依据"
}
规则：
- 若红色掩码明显覆盖了人眼高光、文字、铁丝网真实结构、树叶/猫毛锐利边缘，则 mask_false_positive=true，action="erase_mask_review"。
- 若右图 2× 放大能看到修补痕迹发糊、涂抹感、细白圈/黑边，则 smearing_or_halo=true。
- 若仍有明显白毛/粗划痕未修掉，则 residual_defect=true，action="decrease_threshold"。"""


def _parse_frame_index(filename: str) -> int | None:
    m = _FRAME_NUM_RE.search(filename)
    return int(m.group(1)) if m else None


def _parse_frame_filter(spec: str) -> set[int] | None:
    spec = spec.strip().lower()
    if spec in ("", "all", "*"):
        return None
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a_s, b_s = part.split("-", 1)
            a, b = int(a_s.strip()), int(b_s.strip())
            if a > b:
                a, b = b, a
            out.update(range(a, b + 1))
        else:
            out.add(int(part))
    return out


def _read_rgb_u8_cpu(tif_path: Path) -> np.ndarray:
    arr = tifffile.imread(str(tif_path))
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    arr = arr[:, :, :3]
    if arr.dtype == np.uint16:
        return np.clip(np.round(arr.astype(np.float32) * (255.0 / 65535.0)), 0, 255).astype(np.uint8)
    return np.clip(arr, 0, 255).astype(np.uint8)


def _find_worst_dust_box(mask_u8: np.ndarray, crop_size: int = 512) -> tuple[int, int, int, int, float]:
    h, w = mask_u8.shape[:2]
    cs = min(crop_size, h, w)
    step = max(32, cs // 4)
    best_score = -1.0
    best = (0, 0, cs, cs)
    for y0 in range(0, max(1, h - cs + 1), step):
        for x0 in range(0, max(1, w - cs + 1), step):
            patch = mask_u8[y0 : y0 + cs, x0 : x0 + cs]
            # Favor regions with real dust/scratch coverage AND some structural contrast (not blank border)
            cov = float((patch > 64).mean())
            if 0.005 <= cov <= 0.45:
                score = cov
            else:
                score = cov * 0.1
            if score > best_score:
                best_score = score
                best = (x0, y0, x0 + cs, y0 + cs)
    x0, y0, x1, y1 = best
    return x0, y0, x1, y1, float((mask_u8[y0:y1, x0:x1] > 64).mean() * 100.0)


def _build_3panel_crop_qa_png(rgb_u8: np.ndarray, mask_u8: np.ndarray, box: tuple[int, int, int, int], out_path: Path) -> str:
    x0, y0, x1, y1 = box
    crop_rgb = rgb_u8[y0:y1, x0:x1].astype(np.float32)
    crop_m = (mask_u8[y0:y1, x0:x1].astype(np.float32) / 255.0)[..., None]

    # Panel 1: clean exported patch
    p1 = np.clip(crop_rgb, 0, 255).astype(np.uint8)
    # Panel 2: coral-red translucent IR mask overlay
    red_tint = np.array([255.0, 58.0, 48.0], dtype=np.float32)
    alpha = np.clip(crop_m * 0.72, 0.0, 0.72)
    p2 = np.clip(crop_rgb * (1.0 - alpha) + red_tint * alpha, 0, 255).astype(np.uint8)
    # Panel 3: 2x zoomed center detail (256x256 -> 512x512)
    ch, cw = p1.shape[:2]
    zh, zw = max(16, ch // 2), max(16, cw // 2)
    zy0, zx0 = (ch - zh) // 2, (cw - zw) // 2
    center_t = torch.from_numpy(p1[zy0 : zy0 + zh, zx0 : zx0 + zw]).permute(2, 0, 1).unsqueeze(0).float()
    p3_t = F.interpolate(center_t, size=(ch, cw), mode="nearest")
    p3 = p3_t.squeeze(0).permute(1, 2, 0).clamp(0, 255).to(torch.uint8).numpy()

    sep = np.full((ch, 4, 3), 24, dtype=np.uint8)
    strip = np.concatenate([p1, sep, p2, sep, p3], axis=1)
    # Slight shrink if wider than 1280 so Qwen4 Vision payload stays snappy
    if strip.shape[1] > 1280:
        sc = 1280.0 / float(strip.shape[1])
        sh, sw = max(1, int(round(strip.shape[0] * sc))), 1280
        st_t = torch.from_numpy(strip.astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
        strip = F.interpolate(st_t, size=(sh, sw), mode="area").squeeze(0).permute(1, 2, 0).round().clamp(0, 255).to(torch.uint8).numpy()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pipe._write_png_rgb8(out_path, strip)
    return "data:image/png;base64," + base64.b64encode(out_path.read_bytes()).decode("ascii")


def cmd_apply_rotations(args: argparse.Namespace) -> None:
    """Apply Qwen4-detected clockwise rotations safely to studio_state.json (with .bak backup)."""
    report_path: Path = args.report
    if not report_path.exists():
        raise SystemExit(f"质检报告不存在: {report_path}")
    data = json.loads(report_path.read_text(encoding="utf-8-sig"))
    items = data.get("items") or []

    state_path: Path = args.roll_dir / "studio_state.json"
    state: dict[str, Any] = {}
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8-sig"))
    rotations: dict[str, int] = {str(k): int(v) % 360 for k, v in (state.get("rotations") or {}).items()}
    no_crop_frames: set[int] = {int(x) for x in (state.get("no_crop_frames") or [])}

    changes: list[tuple[int, int, int, str]] = []
    crop_flags: list[int] = []
    for it in items:
        if "error" in it or not it.get("file"):
            continue
        fi = _parse_frame_index(str(it["file"]))
        if fi is None:
            continue
        try:
            delta = int(it.get("rotation_needed_deg", 0))
        except (TypeError, ValueError):
            delta = 0
        if delta not in (0, 90, 180, 270):
            print(f"  [忽略] 第 {fi:02d} 帧非法角度: {delta}")
            continue
        old_rot = rotations.get(str(fi), 0)
        new_rot = (old_rot + delta) % 360
        if new_rot != old_rot:
            changes.append((fi, old_rot, new_rot, str(it.get("reason", ""))))
            rotations[str(fi)] = new_rot
        if args.sync_no_crop and bool(it.get("disable_auto_crop", False)):
            if fi not in no_crop_frames:
                no_crop_frames.add(fi)
                crop_flags.append(fi)

    print(f"[apply-rotations] 报告={report_path} | 状态文件={state_path}")
    if not changes and not crop_flags:
        print("  -> 无需变更（所有帧旋转角度已与报告一致）。")
        return

    for fi, old_r, new_r, reason in changes:
        print(f"  第 {fi:02d} 帧: {old_r}° -> {new_r}° (顺时针) | {reason}")
    if crop_flags:
        print(f"  标记禁用自动裁边 (防误裁黑底主体): {sorted(crop_flags)}")

    if args.dry_run:
        print("  [DRY-RUN] 未写入任何文件。去掉 --dry-run 即可应用到 studio_state.json。")
        return

    args.roll_dir.mkdir(parents=True, exist_ok=True)
    if state_path.exists():
        bak = state_path.with_suffix(".json.bak")
        shutil.copy2(state_path, bak)
        print(f"  已备份原状态至: {bak}")
    state["rotations"] = {str(k): int(v) % 360 for k, v in sorted(rotations.items(), key=lambda kv: int(kv[0]))}
    if crop_flags or "no_crop_frames" in state:
        state["no_crop_frames"] = sorted(no_crop_frames)
    state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[完成] 已更新 {state_path}（刷新暗房 UI 或重新导出即可生效）。")


def cmd_verify_crops(args: argparse.Namespace) -> None:
    """Pure-CPU zoomed 512x512 3-panel ROI QA via local Qwen4 Vision (0 VRAM touched)."""
    export_dir: Path = args.export_dir
    if not export_dir.exists():
        raise SystemExit(f"导出目录不存在: {export_dir}")
    frame_filter = _parse_frame_filter(args.frames)
    tifs = sorted(export_dir.glob("frame_*_positive_16bit.tif"))
    pairs: list[tuple[int, Path, Path]] = []
    for tp in tifs:
        fi = _parse_frame_index(tp.name)
        if fi is None:
            continue
        if frame_filter is not None and fi not in frame_filter:
            continue
        mp = export_dir / f"frame_{fi:02d}_ir_mask.tif"
        if not mp.exists():
            continue
        pairs.append((fi, tp, mp))
    if args.limit > 0:
        pairs = pairs[: args.limit]
    if not pairs:
        raise SystemExit(f"未在 {export_dir} 找到匹配的 positive_16bit.tif + ir_mask.tif")

    mid = "dry-run"
    base_url = model = api_key = ""
    if not args.dry_run:
        base_url, model, api_key = get_strata_cfg(args)
        mid = resolve_model(base_url, model, api_key)

    qa_dir = export_dir / "qwen4_crop_qa"
    qa_dir.mkdir(parents=True, exist_ok=True)
    print(f"[verify-crops] 模型={mid} | 共 {len(pairs)} 帧 | 切片={args.crop_size}px | 纯 CPU 生成 (0 显存占用)", flush=True)

    results: list[dict[str, Any]] = []
    for idx, (fi, tp, mp) in enumerate(pairs, 1):
        print(f"[{idx}/{len(pairs)}] 第 {fi:02d} 帧切片质检 ...", flush=True)
        try:
            rgb_u8 = _read_rgb_u8_cpu(tp)
            mask_raw = tifffile.imread(str(mp))
            if mask_raw.ndim == 3:
                mask_raw = mask_raw[:, :, 0]
            mask_u8 = mask_raw if mask_raw.dtype == np.uint8 else (mask_raw.astype(np.float32) * (255.0 / 65535.0)).astype(np.uint8)
            h, w = rgb_u8.shape[:2]
            if mask_u8.shape[:2] != (h, w):
                raise RuntimeError(f"掩码尺寸 {mask_u8.shape[:2]} 与成片 {(h, w)} 不一致")
            x0, y0, x1, y1, cov_pct = _find_worst_dust_box(mask_u8, crop_size=args.crop_size)
            strip_path = qa_dir / f"frame_{fi:02d}_crop_qa.png"
            data_url = _build_3panel_crop_qa_png(rgb_u8, mask_u8, (x0, y0, x1, y1), strip_path)
            norm_box = [round(x0 / w, 4), round(y0 / h, 4), round(x1 / w, 4), round(y1 / h, 4)]

            if args.dry_run:
                print(f"  -> [DRY-RUN] 已生成切片 {strip_path.name} | box={norm_box} | 局部掩码={cov_pct:.2f}%", flush=True)
                results.append({"frame_index": fi, "crop_file": str(strip_path), "norm_box_xyxy": norm_box, "local_mask_pct": round(cov_pct, 2), "dry_run": True})
                continue

            verdict = ask_qwen_vision_json(
                base_url,
                mid,
                api_key,
                CROP_QA_SYSTEM,
                f"第 {fi:02d} 帧高密缺陷切片（局部 IR 掩码占比 {cov_pct:.2f}%），请检查是否存在误杀、涂抹/白边或漏修。",
                [data_url],
                max_tokens=700,
            )
            verdict["frame_index"] = fi
            verdict["crop_file"] = str(strip_path)
            verdict["norm_box_xyxy"] = norm_box
            verdict["local_mask_pct"] = round(cov_pct, 2)
            results.append(verdict)
            flag = "!" if (verdict.get("mask_false_positive") or verdict.get("smearing_or_halo") or verdict.get("residual_defect")) else "OK"
            print(
                f"  -> [{flag}] 动作={verdict.get('action')} | 类型={verdict.get('defect_type')} | "
                f"置信度={verdict.get('confidence')} | {verdict.get('reason')}",
                flush=True,
            )
        except Exception as exc:
            print(f"  -> 跳过第 {fi:02d} 帧: {exc}", flush=True)
            results.append({"frame_index": fi, "error": str(exc)})

    out_path = args.out or (qa_dir / "qwen4_crop_qa_report.json")
    flagged = [r for r in results if r.get("action") and r.get("action") != "pass"]
    out_path.write_text(
        json.dumps({"model": mid, "mode": "quality_first_crop_qa", "total": len(results), "flagged": len(flagged), "items": results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[完成] 局部切片质检报告已保存: {out_path}（需复查 {len(flagged)}/{len(results)} 帧）")


def _load_plan_frames(plan_path: Path) -> list[dict[str, Any]]:
    raw = json.loads(plan_path.read_text(encoding="utf-8-sig"))
    plan_obj = raw.get("plan", raw)
    frames = plan_obj.get("frames") or []
    out: list[dict[str, Any]] = []
    for item in frames:
        if not isinstance(item, dict) or "frame_index" not in item:
            continue
        fi = int(item["frame_index"])
        fx_raw = item.get("focus_xy") or [0.5, 0.5]
        fx = max(0.05, min(0.95, float(fx_raw[0])))
        fy = max(0.05, min(0.95, float(fx_raw[1])))
        # Quality-first policy: minimum 2x multisampling unless caller explicitly passes --min-samples 1
        samples = max(1, min(16, int(item.get("samples", 4))))
        out.append(
            {
                "frame_index": fi,
                "subject": str(item.get("subject", "")),
                "focus_xy": (fx, fy),
                "samples": samples,
                "disable_auto_crop": bool(item.get("disable_auto_crop", False)),
                "reason": str(item.get("reason", "")),
            }
        )
    out.sort(key=lambda d: d["frame_index"])
    return out


def cmd_execute_plan(args: argparse.Namespace) -> None:
    """Execute a Qwen4 quality-first scan plan with full 4000 DPI 16-bit RGBI + AF + big-lama."""
    plan_path: Path = args.plan
    if not plan_path.exists():
        raise SystemExit(f"扫描计划不存在: {plan_path}（请先运行 plan-scan 生成）")
    planned = _load_plan_frames(plan_path)
    frame_filter = _parse_frame_filter(args.frames)
    if frame_filter is not None:
        planned = [f for f in planned if f["frame_index"] in frame_filter]
    if not planned:
        raise SystemExit("扫描计划中没有可执行的帧。")

    min_samples = max(1, min(16, int(args.min_samples)))
    for fp in planned:
        fp["samples"] = max(min_samples, fp["samples"])

    roll_dir: Path = args.roll_dir
    export_dir: Path = args.export_dir
    roll_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[execute-plan] 质量第一执行 | 计划={plan_path.name} | 帧数={len(planned)} | "
        f"DPI=4000 | 最低采样={min_samples}x | 片种={args.film} | 配置文件={args.profile} | big-lama=ON"
    )
    for fp in planned:
        print(
            f"  第 {fp['frame_index']:02d} 帧: AF=({fp['focus_xy'][0]:.2f},{fp['focus_xy'][1]:.2f}) | "
            f"采样={fp['samples']}x | 自动裁边={'关' if fp['disable_auto_crop'] else '开'} | {fp['subject']}"
        )

    if args.dry_run:
        print("[DRY-RUN] 计划校验完成，未访问 USB 扫描仪或 GPU。")
        return

    # Strict Quality-First VRAM Safety Gate with automatic Strata --vram-elastic borrow/restore!
    orig_reserve_mib: int | None = None
    borrowed_from_strata = False
    base_url, _, api_key = get_strata_cfg(args)
    if not args.skip_gpu:
        ok_vram, free_mib, total_mib = check_vram_for_gpu_processing()
        if not ok_vram and not args.no_elastic_vram:
            try:
                cur_vram = http_json("POST", f"{base_url}/vram", {}, api_key, timeout=15)
                if cur_vram.get("status") == "ok" and "reserve_mib" in cur_vram:
                    orig_reserve_mib = int(cur_vram["reserve_mib"])
                    target_reserve = max(int(args.elastic_reserve_mib), MIN_FREE_VRAM_MIB_FOR_FULL_GPU + 1024)
                    t_b = time.perf_counter()
                    print(
                        f"[弹性显存] 当前空闲 {free_mib:.0f} MiB，正在向 Strata 临时借用至 reserve_mib={target_reserve} MiB（零重启）...",
                        flush=True,
                    )
                    res_b = http_json("POST", f"{base_url}/vram", {"reserve_mib": target_reserve}, api_key, timeout=30)
                    borrowed_from_strata = True
                    # Brief settle for Windows WDDM driver accounting
                    time.sleep(0.25)
                    ok_vram, free_mib, total_mib = check_vram_for_gpu_processing()
                    print(
                        f"[弹性显存] 借用完成 ({(time.perf_counter() - t_b)*1000:.0f} ms) | "
                        f"expert_slots={res_b.get('expert_slots')}/{res_b.get('expert_slots_full')} | "
                        f"nvidia-smi 空闲={free_mib:.0f} MiB",
                        flush=True,
                    )
            except Exception as exc:
                print(f"[弹性显存] 自动借用不可用（将按常规闸门检查）: {exc}", flush=True)

        if not ok_vram:
            if borrowed_from_strata and orig_reserve_mib is not None:
                try:
                    http_json("POST", f"{base_url}/vram", {"reserve_mib": orig_reserve_mib}, api_key, timeout=30)
                except Exception:
                    pass
            raise SystemExit(
                f"安全熔断：RTX 可用显存仅 {free_mib:.0f} / {total_mib:.0f} MiB（要求 >= {MIN_FREE_VRAM_MIB_FOR_FULL_GPU} MiB）。\n"
                "为保证 FP32 + 4000 DPI + big-lama 最高画质，拒绝降画质并行运行！\n"
                "请先启动带 --vram-elastic 的 Photo HQ 配置，或在 Strata 卸载 Qwen4，或仅加 --skip-gpu 先无损采片。"
            )
        print(f"[GPU 闸门通过] 可用显存 {free_mib:.0f} / {total_mib:.0f} MiB，开始满血执行。", flush=True)

    try:
        # Phase 1: Live nkscan 4000 DPI 16-bit RGB+IR capture with per-frame AF & multisampling
        if not args.skip_scan:
            import nkscan

            devices = nkscan.list_devices()
            if not devices:
                raise SystemExit("未检测到 Nikon Coolscan 扫描仪（检查电源、USB 与 WinUSB）。")
            cache_path = roll_dir / "roll_discovery.bin"
            use_ir = args.film != "mono"
            with nkscan.Session.open(devices[0]) as session:
                if not session.media_loaded():
                    session.load()
                disc = None
                if cache_path.exists():
                    try:
                        disc = session.resume_frames(cache_path.read_bytes(), film=args.film)
                        print(f"[nkscan] 已复用帧定位缓存 ({len(disc.frames)} 帧)", flush=True)
                    except Exception:
                        disc = None
                if disc is None:
                    print("[nkscan] 正在预扫定位全部画幅…", flush=True)
                    disc = session.discover_frames(film=args.film)
                    cache_path.write_bytes(disc.cache)

                locked_exp = None
                for idx, fp in enumerate(planned, 1):
                    fi = fp["frame_index"]
                    if fi < 1 or fi > len(disc.frames):
                        print(f"  [跳过] 第 {fi:02d} 帧越界（共 {len(disc.frames)} 帧）", flush=True)
                        continue
                    rect = disc.frames[fi - 1]
                    kwargs: dict[str, Any] = {
                        "film": args.film,
                        "base_density": disc.base_density,
                        "dpi": 4000,
                        "samples": fp["samples"],
                        "infrared": use_ir,
                        "focus": fp["focus_xy"],
                    }
                    if args.lock_ae and locked_exp is not None:
                        kwargs["exposures"] = locked_exp
                    t0 = time.perf_counter()
                    print(
                        f"[采集 {idx}/{len(planned)}] 第 {fi:02d} 帧 | AF={fp['focus_xy']} | {fp['samples']}x 采样 | 4000 DPI …",
                        flush=True,
                    )
                    if hasattr(nkscan, "init_logging"):
                        try:
                            nkscan.init_logging("debug", str(roll_dir / "nkscan_debug.log"))
                        except Exception:
                            pass

                    def _make_cb(frame_no: int):
                        st = {"t_start": time.perf_counter(), "t_last": 0.0, "key": None}
                        def _cb(phase: str, pass_num: int, done: int, total: int) -> bool:
                            now = time.perf_counter()
                            key = (phase, pass_num)
                            if key == st["key"] and not (total > 0 and done >= total) and (now - st["t_last"]) < 2.0:
                                return True
                            st["key"] = key
                            st["t_last"] = now
                            el = now - st["t_start"]
                            pct = (100.0 * done / total) if total > 0 else 0.0
                            print(f"    [第{frame_no:02d}帧] {phase} pass={pass_num} {pct:5.1f}% ({done / 1048576:.1f}/{total / 1048576:.1f} MB) {el:.1f}s", flush=True)
                            return True
                        return _cb

                    kwargs["progress"] = _make_cb(fi)
                    res = session.scan_frame(rect, **kwargs)
                    colors = res.colors
                    rgb_arr = np.stack([colors["red"], colors["green"], colors["blue"]], axis=-1)
                    tifffile.imwrite(str(roll_dir / f"scan_{fi}.tiff"), rgb_arr, photometric="rgb")
                    ir_arr = getattr(res, "ir", None)
                    if ir_arr is None:
                        ir_arr = colors.get("infrared")
                    if use_ir and ir_arr is not None:
                        tifffile.imwrite(str(roll_dir / f"scan_{fi}_IR.tiff"), ir_arr)
                    elif use_ir:
                        print(f"  [警告] 第 {fi:02d} 帧未返回 IR 平面！", flush=True)
                    exp_info = getattr(res, "exposures", None)
                    if args.lock_ae and locked_exp is None and exp_info is not None:
                        locked_exp = exp_info
                    if exp_info is not None:
                        (roll_dir / f"scan_{fi}_exposures.json").write_text(
                            json.dumps({str(k): v for k, v in exp_info.items()}, indent=2), encoding="utf-8"
                        )
                    print(f"  -> 完成 {rgb_arr.shape[1]}x{rgb_arr.shape[0]} | focus={res.focus_position} | {time.perf_counter() - t0:.1f}s", flush=True)

                if args.eject:
                    session.eject()
                    print("[nkscan] 已安全退片。", flush=True)
                else:
                    print("[nkscan] 已保留胶卷在机内（方便复检后按需补扫）。", flush=True)

        # Persist per-frame disable_auto_crop flags into studio_state.json
        state_path = roll_dir / "studio_state.json"
        state = json.loads(state_path.read_text(encoding="utf-8-sig")) if state_path.exists() else {}
        rotations = {int(k): int(v) % 360 for k, v in (state.get("rotations") or {}).items()}
        no_crop = {int(x) for x in (state.get("no_crop_frames") or [])}
        for fp in planned:
            if fp["disable_auto_crop"]:
                no_crop.add(fp["frame_index"])
        state["no_crop_frames"] = sorted(no_crop)
        state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")

        if args.skip_gpu:
            print("[完成] 已跳过 GPU 处理（仅完成无损采集与状态写入）。释放显存后加 --skip-scan 即可满血导出。")
            return

        # Phase 2: Full-power GPU FP32 + big-lama.pt processing
        profile = pipe.FILM_PROFILES[args.profile]
        grade = pipe.GradeParams.from_profile(profile)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_ir = args.film != "mono"

        plan_by_id = {fp["frame_index"]: fp for fp in planned}
        frame_ids = [fp["frame_index"] for fp in planned if (roll_dir / f"scan_{fp['frame_index']}.tiff").exists()]
        if not frame_ids:
            raise SystemExit(f"{roll_dir} 中未找到计划帧对应的 scan_<N>.tiff")

        roll_anchors_override = None
        if args.film == "negative":
            sample_ids = frame_ids[:: max(1, len(frame_ids) // 9)]
            d_blacks, d_whites = [], []
            with torch.inference_mode():
                for fi in sample_ids:
                    rp = roll_dir / f"scan_{fi}.tiff"
                    ip = roll_dir / f"scan_{fi}_IR.tiff"
                    rgbi = pipe.load_rgbi_to_pinned_tensor(rp, ir_path=ip if (use_ir and ip.exists()) else None).to(device, non_blocking=True)
                    rgb, ir = rgbi[:, :3], rgbi[:, 3:4]
                    bounds, rbase = pipe.detect_frame_geometry_cuda(rgb, ir)
                    anc = pipe.compute_negative_density_anchors(rgb, profile, bounds, base_rgb_override=rbase)
                    d_blacks.append(anc["d_black"])
                    d_whites.append(anc["d_white"])
                    del rgbi, rgb, ir
            roll_anchors_override = (
                [round(float(v), 4) for v in np.median(np.array(d_blacks), axis=0)],
                [round(float(v), 4) for v in np.median(np.array(d_whites), axis=0)],
            )
            print(f"[整卷锚点] d_black={roll_anchors_override[0]} d_white={roll_anchors_override[1]}", flush=True)

        with torch.inference_mode():
            for idx, fi in enumerate(frame_ids, 1):
                rp = roll_dir / f"scan_{fi}.tiff"
                ip = roll_dir / f"scan_{fi}_IR.tiff"
                has_ir = use_ir and ip.exists()
                t0 = time.perf_counter()
                rgbi = pipe.load_rgbi_to_pinned_tensor(rp, ir_path=ip if has_ir else None).to(device, non_blocking=True)
                rgb, ir = rgbi[:, :3], rgbi[:, 3:4]
                bounds, rbase = pipe.detect_frame_geometry_cuda(rgb, ir)
                if has_ir:
                    ir_al, shift = pipe.align_ir_subpixel_cuda(rgb, ir, bounds)
                    mask, _, lmeta = pipe.build_dust_mask_cuda(rgb, ir_al, bounds, defect_threshold=args.defect_threshold)
                    rgb_clean, lama_tiles = pipe.inpaint_with_grain_cuda(rgb, mask, use_lama=True)
                else:
                    shift, lmeta = (0.0, 0.0), {}
                    mask = torch.zeros_like(ir)
                    rgb_clean, lama_tiles = rgb, 0

                if args.film == "negative" and roll_anchors_override is not None:
                    t_base = list(rbase) if rbase is not None else pipe.compute_negative_density_anchors(rgb_clean, profile, bounds)["t_base"]
                    anchors = {"t_base": t_base, "d_black": roll_anchors_override[0], "d_white": roll_anchors_override[1]}
                    pos_srgb, _ = pipe.invert_negative_cuda(rgb_clean, profile, bounds, anchors_override=anchors, grade=grade)
                else:
                    anchors = None
                    pos_srgb = pipe.linear_to_srgb(rgb_clean)

                if device.type == "cuda":
                    torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0

                disable_crop = (fi in no_crop) or plan_by_id[fi]["disable_auto_crop"]
                if disable_crop:
                    cy0, cy1, cx0, cx1 = 0, pos_srgb.shape[2], 0, pos_srgb.shape[3]
                else:
                    y0, y1, x0, x1 = bounds
                    ins = args.crop_inset
                    cy0, cy1 = min(y0 + ins, y1 - 64), max(y1 - ins, y0 + ins + 64)
                    cx0, cx1 = min(x0 + ins, x1 - 64), max(x1 - ins, x0 + ins + 64)

                out_u16 = (pos_srgb[0, :, cy0:cy1, cx0:cx1].permute(1, 2, 0).clamp(0.0, 1.0) * 65535.0).round().to(torch.uint16).cpu().numpy()
                mask_u8 = (mask[0, 0, cy0:cy1, cx0:cx1].clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()
                rot = rotations.get(fi, 0)
                if rot:
                    k = -(rot // 90)
                    out_u16 = np.ascontiguousarray(np.rot90(out_u16, k=k))
                    mask_u8 = np.ascontiguousarray(np.rot90(mask_u8, k=k))

                tifffile.imwrite(str(export_dir / f"frame_{fi:02d}_positive_16bit.tif"), out_u16, photometric="rgb")
                tifffile.imwrite(str(export_dir / f"frame_{fi:02d}_ir_mask.tif"), mask_u8)
                rec = {
                    "frame_index": fi,
                    "exported_shape": list(out_u16.shape),
                    "auto_crop_disabled": disable_crop,
                    "rotation": rot,
                    "planned_focus_xy": list(plan_by_id[fi]["focus_xy"]),
                    "planned_samples": plan_by_id[fi]["samples"],
                    "anchors": anchors,
                    "dye_leakage_r2": lmeta.get("r2"),
                    "ir_shift_px": {"dx": round(shift[0], 3), "dy": round(shift[1], 3)},
                    "lama_tiles": lama_tiles,
                    "process_ms": round(dt_ms, 1),
                }
                (export_dir / f"frame_{fi:02d}_recipe.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
                print(
                    f"[GPU {idx}/{len(frame_ids)}] 第 {fi:02d} 帧 {out_u16.shape[1]}x{out_u16.shape[0]} | "
                    f"裁边={'关' if disable_crop else '开'} | lama={lama_tiles} | {dt_ms:.0f}ms",
                    flush=True,
                )
                del rgbi, rgb, ir, mask, rgb_clean, pos_srgb

        if torch.cuda.is_available():
            try:
                import gc
                import lama_inpaint
                lama_inpaint._LAMA_CACHE.clear()
                gc.collect()
            except Exception:
                pass
            torch.cuda.empty_cache()
        print(f"[完成] 满血导出完成: {export_dir}。")
    finally:
        if borrowed_from_strata and orig_reserve_mib is not None:
            try:
                import gc
                try:
                    import lama_inpaint
                    lama_inpaint._LAMA_CACHE.clear()
                except Exception:
                    pass
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                t_r = time.perf_counter()
                res_r = http_json("POST", f"{base_url}/vram", {"reserve_mib": orig_reserve_mib}, api_key, timeout=30)
                print(
                    f"[弹性显存] 已将显存全部归还 Strata ({(time.perf_counter() - t_r)*1000:.0f} ms) | "
                    f"reserve_mib={res_r.get('reserve_mib')} | "
                    f"expert_slots={res_r.get('expert_slots')}/{res_r.get('expert_slots_full')}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[弹性显存警告] 归还显存失败，请手动检查 /v1/vram: {exc}", flush=True)


def cmd_vram(args: argparse.Namespace) -> None:
    """Query or adjust Strata --vram-elastic reserve_mib via POST /v1/vram."""
    base_url, _, api_key = get_strata_cfg(args)
    body = {"reserve_mib": int(args.reserve)} if int(args.reserve) > 0 else {}
    res = http_json("POST", f"{base_url}/vram", body, api_key, timeout=30)
    print(json.dumps(res, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Coolscan 5000 Studio — Local Strata Qwen4 Quality-First Agent")
    parser.add_argument("--base-url", type=str, default="", help="e.g. http://127.0.0.1:8080/v1")
    parser.add_argument("--model", type=str, default="", help="Model ID (default: auto)")
    parser.add_argument("--api-key", type=str, default="", help="Bearer token if required")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Check GPU VRAM safety gate & local Strata API reachability")

    p_ins = sub.add_parser("inspect-roll", help="Run zero-VRAM local Qwen4 Vision QA on exported PNG/TIFF frames")
    p_ins.add_argument("--images-dir", type=Path, default=DEFAULT_EXPORT_DIR)
    p_ins.add_argument("--limit", type=int, default=0, help="0 = inspect all images")
    p_ins.add_argument("--max-side", type=int, default=1024)
    p_ins.add_argument("--out", type=Path, default=None)

    p_plan = sub.add_parser("plan-scan", help="Generate a quality-first scan_plan.json from a contact sheet image")
    p_plan.add_argument("--contact-sheet", type=Path, default=DEFAULT_EXPORT_DIR / "roll_contact_sheet_37.png")
    p_plan.add_argument("--out", type=Path, default=None)

    p_rot = sub.add_parser("apply-rotations", help="Apply Qwen4-detected clockwise rotations to studio_state.json")
    p_rot.add_argument("--report", type=Path, default=DEFAULT_EXPORT_DIR / "qwen4_quality_report.json")
    p_rot.add_argument("--roll-dir", type=Path, default=DEFAULT_ROLL_DIR)
    p_rot.add_argument("--sync-no-crop", action="store_true", help="Also persist disable_auto_crop flags")
    p_rot.add_argument("--dry-run", action="store_true")

    p_crop = sub.add_parser("verify-crops", help="Zero-VRAM zoomed 512x512 3-panel dust/mask QA via local Qwen4 Vision")
    p_crop.add_argument("--export-dir", type=Path, default=DEFAULT_EXPORT_DIR)
    p_crop.add_argument("--frames", type=str, default="all", help="all, 1, 1-5, or 1,14,33")
    p_crop.add_argument("--limit", type=int, default=0)
    p_crop.add_argument("--crop-size", type=int, default=512)
    p_crop.add_argument("--out", type=Path, default=None)
    p_crop.add_argument("--dry-run", action="store_true")

    p_exec = sub.add_parser("execute-plan", help="Execute qwen4_scan_plan.json (4000 DPI 16-bit AF + full RTX big-lama)")
    p_exec.add_argument("--plan", type=Path, default=DEFAULT_EXPORT_DIR / "qwen4_scan_plan.json")
    p_exec.add_argument("--roll-dir", type=Path, default=DEFAULT_ROLL_DIR)
    p_exec.add_argument("--export-dir", type=Path, default=DEFAULT_EXPORT_DIR)
    p_exec.add_argument("--film", choices=["negative", "positive", "mono"], default="negative")
    p_exec.add_argument("--profile", choices=list(pipe.FILM_PROFILES.keys()), default="vision3_5207")
    p_exec.add_argument("--frames", type=str, default="all", help="Filter subset: e.g. 14,33")
    p_exec.add_argument("--min-samples", type=int, default=2, help="Quality floor (default: 2x)")
    p_exec.add_argument("--defect-threshold", type=float, default=0.30)
    p_exec.add_argument("--crop-inset", type=int, default=8)
    p_exec.add_argument("--lock-ae", action="store_true")
    p_exec.add_argument("--eject", action="store_true")
    p_exec.add_argument("--skip-scan", action="store_true", help="Only re-process existing raw scan_*.tiff on GPU")
    p_exec.add_argument("--skip-gpu", action="store_true", help="Only capture raw 16-bit RGBI via nkscan")
    p_exec.add_argument("--elastic-reserve-mib", type=int, default=7680, help="Temporary VRAM reserve requested from Strata during GPU pass")
    p_exec.add_argument("--no-elastic-vram", action="store_true", help="Disable automatic POST /v1/vram borrow/restore")
    p_exec.add_argument("--dry-run", action="store_true")

    p_vram = sub.add_parser("vram", help="Query or adjust Strata elastic VRAM reserve_mib (POST /v1/vram)")
    p_vram.add_argument("--reserve", type=int, default=0, help="0 = query only; >0 = set reserve_mib")

    args = parser.parse_args()
    if args.cmd == "status":
        cmd_status(args)
    elif args.cmd == "inspect-roll":
        cmd_inspect_roll(args)
    elif args.cmd == "plan-scan":
        cmd_plan_scan(args)
    elif args.cmd == "apply-rotations":
        cmd_apply_rotations(args)
    elif args.cmd == "verify-crops":
        cmd_verify_crops(args)
    elif args.cmd == "execute-plan":
        cmd_execute_plan(args)
    elif args.cmd == "vram":
        cmd_vram(args)


if __name__ == "__main__":
    main()
