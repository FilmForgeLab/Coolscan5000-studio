from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from studio_core import StudioEngine  # noqa: E402

mcp = MCPServer("coolscan5000-studio")
ENGINE = StudioEngine()

def _default_rust_cli() -> str:
    bundled = ROOT_DIR / "bin" / "coolscan-usb.exe"
    if bundled.exists():
        return str(bundled)
    return str(ROOT_DIR / "crates" / "coolscan-usb" / "target" / "release" / "coolscan-usb.exe")


RUST_CLI_PATH = os.environ.get("COOLSCAN_CLI_PATH", _default_rust_cli())
_HEX_BYTE_RE = re.compile(r"^(?:0[xX])?([0-9a-fA-F]{1,2})$")


def _normalize_hex_byte(page_hex: str) -> str | None:
    match = _HEX_BYTE_RE.match(page_hex.strip())
    if not match:
        return None
    return match.group(1).upper().zfill(2)


async def run_rust_cli(*args: str, timeout_sec: float = 10.0) -> dict[str, Any]:
    cli = Path(RUST_CLI_PATH)
    if not cli.exists():
        return {"ok": False, "error": f"未找到只读诊断工具: {cli}"}
    proc = await asyncio.create_subprocess_exec(
        str(cli),
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return {"ok": False, "error": f"调用 {cli.name} 超时 ({timeout_sec}s)"}
    text = stdout.decode("utf-8", errors="replace").strip()
    if not text:
        return {"ok": False, "error": stderr.decode("utf-8", errors="replace").strip() or "无输出"}
    try:
        payload = json.loads(text)
        if isinstance(payload, dict):
            payload.setdefault("exit_code", proc.returncode)
            return payload
        return {"ok": False, "error": "非对象 JSON", "raw_stdout": text}
    except json.JSONDecodeError as exc:
        return {"ok": False, "error": f"JSON 解析失败: {exc}", "raw_stdout": text}


# ---------------------------------------------------------------------------
# L3 Core 7 Tools + Diagnostic / Mock Helpers
# ---------------------------------------------------------------------------
@mcp.tool()
async def scanner_get_status() -> dict[str, Any]:
    """查询 Nikon Coolscan 5000 ED 在线状态、适配器信息、已扫帧列表与 GPU 状态。"""
    return await asyncio.to_thread(ENGINE.scanner_status)


@mcp.tool()
async def scanner_query_vpd_hex(page_hex: str = "C1") -> dict[str, Any]:
    """通过只读 coolscan-usb 诊断工具读取指定 VPD 页原始十六进制字节（00..FF）。"""
    normalized = _normalize_hex_byte(page_hex)
    if normalized is None:
        return {"ok": False, "error": f"无效 VPD 页码: {page_hex!r}（仅允许单字节十六进制 00..FF）"}
    if ENGINE.mode == "mock":
        return {
            "ok": True,
            "mode": "mock",
            "page_hex": f"0x{normalized}",
            "supported_pages_hex": ["0x00", "0x01", "0xC1", "0xD1", "0xE1"] if normalized == "00" else None,
        }
    return await run_rust_cli("raw-vpd", "--page", normalized)


@mcp.tool()
async def scanner_scan_contact_sheet(film: str = "negative") -> dict[str, Any]:
    """快速预扫整条/整卷底片，返回各帧物理位置与缩略图路径。"""
    return await asyncio.to_thread(ENGINE.scan_contact_sheet, film)


@mcp.tool()
async def scanner_adjust_frame_offset(frame_index: int, delta_mm: float) -> dict[str, Any]:
    """微调指定帧进片偏移量（毫米，单次限制 ±3.0mm）。"""
    return await asyncio.to_thread(ENGINE.adjust_frame_offset, frame_index, delta_mm)


@mcp.tool()
async def scanner_capture_rgbi(
    frame_index: int,
    focus_x: float = 0.5,
    focus_y: float = 0.5,
    dpi: int = 4000,
    samples: int = 1,
    film: str = "negative",
    infrared: bool = True,
) -> dict[str, Any]:
    """使用 nkscan 执行定点对焦 + 独立 LED 测光 + 16-bit RGB/IR 采集，并立即送入 GPU 缓存。"""
    return await asyncio.to_thread(
        ENGINE.capture_rgbi, frame_index, (focus_x, focus_y), dpi, samples, film, infrared
    )


@mcp.tool()
async def gpu_process_and_inspect(
    frame_index: int,
    profile_key: str = "vision3_5207",
    film_type: Literal["negative", "positive", "mono"] = "negative",
    defect_threshold: float = 0.30,
) -> dict[str, Any]:
    """触发 GPU 执行 IRLS 染料漏光抵消、亚像素光流配准、颗粒保留修补与物理反相，输出检视 PNG 与统计指标。"""
    def _run() -> dict[str, Any]:
        ENGINE.ensure_frame_loaded(
            frame_index,
            profile_key=profile_key,
            film_type=film_type,
            defect_threshold=defect_threshold,
        )
        return ENGINE.render_preview_png(frame_index)

    return await asyncio.to_thread(_run)


@mcp.tool()
async def gpu_refine_dust_mask(
    frame_index: int,
    erase_zones: list[dict[str, float]] | None = None,
    add_zones: list[dict[str, float]] | None = None,
    defect_threshold: float | None = None,
    reset: bool = False,
) -> dict[str, Any]:
    """针对误杀高光/人眼或漏标污点局部擦除/补充 IR 掩码（归一化坐标 {x,y,r,strength}），在 GPU 上重算并刷新预览。"""
    def _run() -> dict[str, Any]:
        ENGINE.refine_mask(
            frame_index,
            erase_zones=erase_zones,
            add_zones=add_zones,
            reset=reset,
            defect_threshold=defect_threshold,
        )
        return ENGINE.render_preview_png(frame_index)

    return await asyncio.to_thread(_run)


@mcp.tool()
async def storage_export_roll(out_dir: str | None = None) -> dict[str, Any]:
    """将当前卷已扫描帧按各自（或整卷锁定）调色与掩码导出为 16-bit 正片 TIFF + IR 掩码 + JSON 配方。"""
    target = Path(out_dir) if out_dir else None
    return await asyncio.to_thread(ENGINE.export_roll, target)


@mcp.tool()
async def scanner_mock_inject_state(
    connected: bool = True,
    adapter_model: Literal["SA-21", "MA-21", "SF-210", "NONE"] = "SA-21",
    film_loaded: bool = True,
    jammed: bool = False,
) -> dict[str, Any]:
    """【仅 Mock 模式调试用】注入断连、换片夹、无片或卡片故障。"""
    if ENGINE.mode != "mock":
        return {"ok": False, "error": "当前处于真实硬件模式，不支持状态注入。"}
    ENGINE.mock.connected = connected
    ENGINE.mock.adapter_model = adapter_model
    ENGINE.mock.film_loaded = film_loaded
    ENGINE.mock.jammed = jammed
    return {
        "ok": True,
        "mode": "mock",
        "state": {
            "connected": connected,
            "adapter_model": adapter_model,
            "film_loaded": film_loaded,
            "jammed": jammed,
        },
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
