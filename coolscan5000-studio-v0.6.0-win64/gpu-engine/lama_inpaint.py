from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_LAMA_MODEL = Path(__file__).resolve().parent.parent / "models" / "big-lama.pt"

_LAMA_CACHE: dict[str, torch.jit.ScriptModule] = {}


def load_lama_model(
    model_path: Path | None = None, device: torch.device | None = None
) -> torch.jit.ScriptModule | None:
    path = Path(model_path or DEFAULT_LAMA_MODEL)
    if not path.exists():
        return None
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    key = f"{path}:{dev}"
    if key not in _LAMA_CACHE:
        model = torch.jit.load(str(path), map_location=dev)
        model.eval()
        _LAMA_CACHE[key] = model
    return _LAMA_CACHE[key]


def find_large_defect_tiles(
    mask_1ch: torch.Tensor,
    tile_size: int = 512,
    downsample: int = 8,
    min_component_px: int = 180,
    min_span_px: int = 36,
    max_tiles: int = 24,
) -> list[Tuple[int, int, int, int]]:
    """
    Find 512x512 tiles covering large scratches, fibers, hairs, and lint clumps.
    Uses a fast downsampled BFS connected-components scan (no scipy/cv2 needed).
    Returns list of (y0, x0, y1, x1) clamped to image bounds.
    """
    _, _, h, w = mask_1ch.shape
    ds_h = max(1, h // downsample)
    ds_w = max(1, w // downsample)
    small = (
        F.interpolate(mask_1ch, size=(ds_h, ds_w), mode="area")
        .squeeze(0)
        .squeeze(0)
        .cpu()
        .numpy()
        > 0.08
    )

    visited = np.zeros_like(small, dtype=bool)
    min_ds_area = max(3, min_component_px // (downsample * downsample))
    min_ds_span = max(3, min_span_px // downsample)
    raw_boxes: list[Tuple[int, int, int, int, int]] = []  # (score, y0, x0, y1, x1)

    ys, xs = np.nonzero(small)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        q = deque([(sy, sx)])
        visited[sy, sx] = True
        area = 0
        y_min = y_max = sy
        x_min = x_max = sx
        while q:
            cy, cx = q.popleft()
            area += 1
            if cy < y_min:
                y_min = cy
            if cy > y_max:
                y_max = cy
            if cx < x_min:
                x_min = cx
            if cx > x_max:
                x_max = cx
            for dy in (-1, 0, 1):
                ny = cy + dy
                if ny < 0 or ny >= ds_h:
                    continue
                for dx in (-1, 0, 1):
                    nx = cx + dx
                    if nx < 0 or nx >= ds_w or visited[ny, nx]:
                        continue
                    if small[ny, nx]:
                        visited[ny, nx] = True
                        q.append((ny, nx))

        span_y = y_max - y_min + 1
        span_x = x_max - x_min + 1
        if area >= min_ds_area or max(span_x, span_y) >= min_ds_span:
            cy_full = int(((y_min + y_max) * 0.5) * downsample)
            cx_full = int(((x_min + x_max) * 0.5) * downsample)
            half = tile_size // 2
            ty0 = max(0, min(h - tile_size, cy_full - half))
            tx0 = max(0, min(w - tile_size, cx_full - half))
            # If the defect is larger than a single 512 tile, tile along its bbox
            full_h = span_y * downsample
            full_w = span_x * downsample
            if full_h > tile_size - 64 or full_w > tile_size - 64:
                step = tile_size - 128
                by0 = max(0, y_min * downsample - 64)
                bx0 = max(0, x_min * downsample - 64)
                by1 = min(h, (y_max + 1) * downsample + 64)
                bx1 = min(w, (x_max + 1) * downsample + 64)
                for y in range(by0, max(by0 + 1, by1 - tile_size + step), step):
                    yy0 = max(0, min(h - tile_size, y))
                    for x in range(bx0, max(bx0 + 1, bx1 - tile_size + step), step):
                        xx0 = max(0, min(w - tile_size, x))
                        raw_boxes.append((area, yy0, xx0, min(h, yy0 + tile_size), min(w, xx0 + tile_size)))
            else:
                raw_boxes.append((area, ty0, tx0, min(h, ty0 + tile_size), min(w, tx0 + tile_size)))

    # Deduplicate overlapping tiles with high IoU / close centers
    raw_boxes.sort(key=lambda t: t[0], reverse=True)
    selected: list[Tuple[int, int, int, int]] = []
    for _, y0, x0, y1, x1 in raw_boxes:
        dup = False
        for sy0, sx0, sy1, sx1 in selected:
            if abs(y0 - sy0) < tile_size // 2 and abs(x0 - sx0) < tile_size // 2:
                dup = True
                break
        if not dup:
            selected.append((y0, x0, y1, x1))
            if len(selected) >= max_tiles:
                break
    return selected


@torch.inference_mode()
def refine_large_defects_with_lama(
    rgb_linear: torch.Tensor,
    rgb_pullpush: torch.Tensor,
    mask_soft: torch.Tensor,
    model_path: Path | None = None,
    tile_size: int = 512,
    max_tiles: int = 24,
) -> Tuple[torch.Tensor, int]:
    """
    Run big-lama.pt on 512x512 tiles containing large scratches / fibers / lint clumps.
    Operates in normalized perceptual log-space (matching natural-image training dynamics)
    and maps cleanly back to linear transmittance, blending strictly inside `mask_soft`.
    Returns (rgb_reconstructed_linear, tiles_processed).
    """
    model = load_lama_model(model_path, device=rgb_linear.device)
    if model is None:
        return rgb_pullpush, 0

    tiles = find_large_defect_tiles(mask_soft, tile_size=tile_size, max_tiles=max_tiles)
    if not tiles:
        return rgb_pullpush, 0

    out = rgb_pullpush.clone()
    # Map linear transmittance to [0, 1] log-density space per frame so orange-mask negatives
    # behave like well-exposed perceptual images for big-lama.pt
    log_ref = torch.log10(rgb_pullpush.clamp_min(1e-4))
    lo = torch.quantile(log_ref[:, :, ::16, ::16].reshape(3, -1), 0.005, dim=1).view(1, 3, 1, 1)
    hi = torch.quantile(log_ref[:, :, ::16, ::16].reshape(3, -1), 0.995, dim=1).view(1, 3, 1, 1)
    span = (hi - lo).clamp_min(0.4)

    for y0, x0, y1, x1 in tiles:
        th, tw = y1 - y0, x1 - x0
        if th < 64 or tw < 64:
            continue
        tile_lin = out[:, :, y0:y1, x0:x1]
        tile_m = mask_soft[:, :, y0:y1, x0:x1]
        # Slightly dilate binary mask so thin scratch halos never bleed into hair/edges
        tile_mb = F.max_pool2d((tile_m > 0.20).float(), kernel_size=3, stride=1, padding=1)
        if float(tile_mb.mean().item()) < 0.001:
            continue

        # Pad to multiple of 8 if frame smaller than tile_size
        pad_h = (8 - th % 8) % 8
        pad_w = (8 - tw % 8) % 8
        tile_norm = ((torch.log10(tile_lin.clamp_min(1e-4)) - lo) / span).clamp(0.0, 1.0)
        if pad_h or pad_w:
            tile_norm = F.pad(tile_norm, (0, pad_w, 0, pad_h), mode="reflect")
            tile_mb = F.pad(tile_mb, (0, pad_w, 0, pad_h), mode="constant", value=0.0)

        pred_norm = model(tile_norm, tile_mb)[:, :, :th, :tw].clamp(0.0, 1.0)
        pred_lin = (10.0 ** (pred_norm * span + lo)).clamp(0.0, 1.0)

        # Blend strictly inside soft IR mask (zero alteration outside defects)
        out[:, :, y0:y1, x0:x1] = tile_lin * (1.0 - tile_m) + pred_lin * tile_m

    return out, len(tiles)
