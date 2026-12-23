from __future__ import annotations

import argparse
import json
import math
import struct
import time
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    from lama_inpaint import refine_large_defects_with_lama
except ImportError:
    refine_large_defects_with_lama = None

try:
    import tifffile
except ImportError:
    tifffile = None


# ---------------------------------------------------------------------------
# Film profiles & interactive grading parameters
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FilmProfile:
    name: str
    # 3x3 spectral crosstalk decoupling matrix for LS-5000 narrowband LEDs vs C/M/Y dye overlap
    crosstalk_matrix: Tuple[Tuple[float, float, float], ...]
    gamma_contrast: float
    toe_softness: float
    shoulder_rolloff: float
    wb_density_shift: Tuple[float, float, float]
    exposure_ev: float = 0.0
    saturation: float = 1.0
    # Datasheet metadata (defaulted for backwards compatibility)
    category: str = "C-41 彩负"
    process: str = "C-41"
    iso: int = 400
    base_type: str = "orange_mask"  # orange_mask | clear_base | slide | silver_bw
    film_type_default: str = "negative"  # negative | positive | mono
    ir_enabled: bool = True
    recommended_samples: int = 2
    grain_note: str = ""
    # Honest basis note: derived from manufacturer datasheet contrast/latitude/base characteristics,
    # starting-point presets rather than per-emulsion ICC scans.


FILM_PROFILES: Dict[str, FilmProfile] = {
    # ==================== 1. 电影卷 (ECN-2 Cinema) ====================
    "vision3_5203": FilmProfile(
        name="Kodak Vision3 5203 (50D · ECN-2)",
        crosstalk_matrix=((1.16, -0.10, -0.06), (-0.07, 1.16, -0.09), (-0.04, -0.10, 1.14)),
        gamma_contrast=1.60, toe_softness=0.048, shoulder_rolloff=1.08,
        wb_density_shift=(0.012, 0.00, -0.008), exposure_ev=-0.28, saturation=1.18,
        category="电影卷 (ECN-2)", process="ECN-2", iso=50, base_type="orange_mask",
        film_type_default="negative", ir_enabled=True, recommended_samples=2,
        grain_note="超细微颗粒 (5500K 日光平衡)，+2档高光余量",
    ),
    "vision3_5213": FilmProfile(
        name="Kodak Vision3 5213 (200T · ECN-2)",
        crosstalk_matrix=((1.16, -0.10, -0.06), (-0.07, 1.16, -0.09), (-0.04, -0.10, 1.14)),
        gamma_contrast=1.55, toe_softness=0.052, shoulder_rolloff=1.08,
        wb_density_shift=(0.020, 0.00, -0.025), exposure_ev=-0.30, saturation=1.15,
        category="电影卷 (ECN-2)", process="ECN-2", iso=200, base_type="orange_mask",
        film_type_default="negative", ir_enabled=True, recommended_samples=4,
        grain_note="接近100度细颗粒 (3200K 灯光平衡)",
    ),
    "vision3_5207": FilmProfile(
        name="Kodak Vision3 5207 (250D · ECN-2)",
        crosstalk_matrix=((1.16, -0.10, -0.06), (-0.07, 1.16, -0.09), (-0.04, -0.10, 1.14)),
        gamma_contrast=1.55, toe_softness=0.055, shoulder_rolloff=1.08,
        wb_density_shift=(0.015, 0.00, -0.010), exposure_ev=-0.35, saturation=1.18,
        category="电影卷 (ECN-2)", process="ECN-2", iso=250, base_type="orange_mask",
        film_type_default="negative", ir_enabled=True, recommended_samples=4,
        grain_note="DLT 暗部抑噪，13+档宽容度 (实测校准基线)",
    ),
    "vision3_5219": FilmProfile(
        name="Kodak Vision3 5219 (500T · ECN-2)",
        crosstalk_matrix=((1.15, -0.09, -0.06), (-0.07, 1.15, -0.08), (-0.04, -0.09, 1.13)),
        gamma_contrast=1.48, toe_softness=0.062, shoulder_rolloff=1.12,
        wb_density_shift=(0.025, 0.00, -0.030), exposure_ev=-0.30, saturation=1.14,
        category="电影卷 (ECN-2)", process="ECN-2", iso=500, base_type="orange_mask",
        film_type_default="negative", ir_enabled=True, recommended_samples=4,
        grain_note="高速灯光主力卷 (3200K)，暗部宽容度极强",
    ),
    # ==================== 2. 彩负卷 (C-41 Color Negative) ====================
    "portra_160": FilmProfile(
        name="Kodak Portra 160 (C-41)",
        crosstalk_matrix=((1.07, -0.04, -0.03), (-0.04, 1.09, -0.05), (-0.02, -0.05, 1.07)),
        gamma_contrast=1.40, toe_softness=0.055, shoulder_rolloff=1.04,
        wb_density_shift=(0.00, 0.00, 0.00), exposure_ev=-0.12, saturation=1.06,
        category="彩负卷 (C-41)", process="C-41", iso=160, base_type="orange_mask",
        film_type_default="negative", ir_enabled=True, recommended_samples=2,
        grain_note="极细颗粒，低反差中性肤色",
    ),
    "portra_400": FilmProfile(
        name="Kodak Portra 400 (C-41)",
        crosstalk_matrix=((1.08, -0.05, -0.03), (-0.04, 1.10, -0.06), (-0.02, -0.06, 1.08)),
        gamma_contrast=1.45, toe_softness=0.050, shoulder_rolloff=1.04,
        wb_density_shift=(0.00, 0.00, 0.00), exposure_ev=-0.15, saturation=1.10,
        category="彩负卷 (C-41)", process="C-41", iso=400, base_type="orange_mask",
        film_type_default="negative", ir_enabled=True, recommended_samples=2,
        grain_note="细颗粒，自然低反差，±2档高宽容度",
    ),
    "portra_800": FilmProfile(
        name="Kodak Portra 800 (C-41)",
        crosstalk_matrix=((1.09, -0.05, -0.04), (-0.04, 1.11, -0.07), (-0.02, -0.06, 1.08)),
        gamma_contrast=1.46, toe_softness=0.058, shoulder_rolloff=1.06,
        wb_density_shift=(-0.008, 0.00, 0.008), exposure_ev=-0.18, saturation=1.12,
        category="彩负卷 (C-41)", process="C-41", iso=800, base_type="orange_mask",
        film_type_default="negative", ir_enabled=True, recommended_samples=4,
        grain_note="细至中等颗粒，低光混合光下肤色稳",
    ),
    "ektar_100": FilmProfile(
        name="Kodak Ektar 100 (C-41)",
        crosstalk_matrix=((1.14, -0.08, -0.06), (-0.06, 1.15, -0.09), (-0.03, -0.09, 1.12)),
        gamma_contrast=1.64, toe_softness=0.038, shoulder_rolloff=0.98,
        wb_density_shift=(0.00, 0.00, 0.00), exposure_ev=-0.20, saturation=1.24,
        category="彩负卷 (C-41)", process="C-41", iso=100, base_type="orange_mask",
        film_type_default="negative", ir_enabled=True, recommended_samples=2,
        grain_note="PGI<25 (4×6\")，最细颗粒彩负，高反差高饱和",
    ),
    "gold_200": FilmProfile(
        name="Kodak Gold 200 (C-41)",
        crosstalk_matrix=((1.11, -0.06, -0.05), (-0.05, 1.12, -0.07), (-0.03, -0.07, 1.10)),
        gamma_contrast=1.56, toe_softness=0.045, shoulder_rolloff=1.00,
        wb_density_shift=(-0.015, 0.00, 0.018), exposure_ev=-0.18, saturation=1.18,
        category="彩负卷 (C-41)", process="C-41", iso=200, base_type="orange_mask",
        film_type_default="negative", ir_enabled=True, recommended_samples=2,
        grain_note="PGI~41，中高反差暖调经典阳光卷",
    ),
    "colorplus_200": FilmProfile(
        name="Kodak ColorPlus 200 (C-41)",
        crosstalk_matrix=((1.10, -0.06, -0.04), (-0.05, 1.11, -0.06), (-0.03, -0.06, 1.09)),
        gamma_contrast=1.48, toe_softness=0.048, shoulder_rolloff=1.02,
        wb_density_shift=(-0.018, 0.002, 0.016), exposure_ev=-0.15, saturation=1.08,
        category="彩负卷 (C-41)", process="C-41", iso=200, base_type="orange_mask",
        film_type_default="negative", ir_enabled=True, recommended_samples=2,
        grain_note="中等颗粒，复古暖黄低饱和质感",
    ),
    "ultramax_400": FilmProfile(
        name="Kodak Ultramax 400 (C-41)",
        crosstalk_matrix=((1.12, -0.07, -0.05), (-0.05, 1.13, -0.08), (-0.03, -0.07, 1.10)),
        gamma_contrast=1.58, toe_softness=0.046, shoulder_rolloff=1.00,
        wb_density_shift=(-0.008, 0.00, 0.008), exposure_ev=-0.20, saturation=1.20,
        category="彩负卷 (C-41)", process="C-41", iso=400, base_type="orange_mask",
        film_type_default="negative", ir_enabled=True, recommended_samples=2,
        grain_note="PGI 46，T颗粒，中高反差浓郁日常卷",
    ),
    "fuji_c200": FilmProfile(
        name="Fujifilm Superia C200 (C-41)",
        crosstalk_matrix=((1.11, -0.06, -0.05), (-0.05, 1.13, -0.08), (-0.03, -0.08, 1.11)),
        gamma_contrast=1.52, toe_softness=0.046, shoulder_rolloff=1.02,
        wb_density_shift=(0.012, -0.008, -0.005), exposure_ev=-0.18, saturation=1.14,
        category="彩负卷 (C-41)", process="C-41", iso=200, base_type="orange_mask",
        film_type_default="negative", ir_enabled=True, recommended_samples=2,
        grain_note="RMS 4，中等反差富士青绿中间调",
    ),
    "cinestill_50d": FilmProfile(
        name="CineStill 50D (C-41 · 无炭黑层)",
        crosstalk_matrix=((1.15, -0.09, -0.06), (-0.06, 1.15, -0.09), (-0.04, -0.09, 1.13)),
        gamma_contrast=1.46, toe_softness=0.050, shoulder_rolloff=1.10,
        wb_density_shift=(0.010, 0.00, -0.008), exposure_ev=-0.22, saturation=1.12,
        category="彩负卷 (C-41)", process="C-41", iso=50, base_type="orange_mask",
        film_type_default="negative", ir_enabled=True, recommended_samples=2,
        grain_note="5203 去炭黑层，极细颗粒、柔和粉彩、强高光微晕",
    ),
    "cinestill_400d": FilmProfile(
        name="CineStill 400D (C-41 · 无炭黑层)",
        crosstalk_matrix=((1.14, -0.08, -0.06), (-0.06, 1.14, -0.08), (-0.04, -0.08, 1.12)),
        gamma_contrast=1.44, toe_softness=0.054, shoulder_rolloff=1.12,
        wb_density_shift=(-0.010, 0.00, 0.010), exposure_ev=-0.22, saturation=1.14,
        category="彩负卷 (C-41)", process="C-41", iso=400, base_type="orange_mask",
        film_type_default="negative", ir_enabled=True, recommended_samples=2,
        grain_note="细颗粒，宽容度高，暖调柔反差与轻微光晕",
    ),
    "cinestill_800t": FilmProfile(
        name="CineStill 800T (C-41 · 无炭黑层)",
        crosstalk_matrix=((1.15, -0.09, -0.06), (-0.07, 1.15, -0.08), (-0.04, -0.09, 1.13)),
        gamma_contrast=1.48, toe_softness=0.060, shoulder_rolloff=1.14,
        wb_density_shift=(0.025, 0.00, -0.028), exposure_ev=-0.25, saturation=1.16,
        category="彩负卷 (C-41)", process="C-41", iso=800, base_type="orange_mask",
        film_type_default="negative", ir_enabled=True, recommended_samples=4,
        grain_note="5219 去炭黑层，3200K 灯光平衡，招牌红光晕",
    ),
    "aerocolor_iv": FilmProfile(
        name="Kodak 2460 Aerocolor IV (透明片基)",
        crosstalk_matrix=((1.18, -0.12, -0.06), (-0.08, 1.16, -0.08), (-0.04, -0.10, 1.14)),
        gamma_contrast=1.58, toe_softness=0.032, shoulder_rolloff=0.98,
        wb_density_shift=(-0.020, 0.00, 0.030), exposure_ev=-0.10, saturation=1.16,
        category="彩负卷 (C-41)", process="C-41", iso=100, base_type="clear_base",
        film_type_default="negative", ir_enabled=True, recommended_samples=2,
        grain_note="航空卷无橙色色罩，原片偏平，适合加反差",
    ),
    "phoenix_200": FilmProfile(
        name="Harman Phoenix 200 (无橙罩实验卷)",
        crosstalk_matrix=((1.22, -0.14, -0.08), (-0.09, 1.18, -0.09), (-0.05, -0.11, 1.16)),
        gamma_contrast=1.70, toe_softness=0.030, shoulder_rolloff=0.94,
        wb_density_shift=(-0.015, 0.005, 0.020), exposure_ev=-0.15, saturation=1.22,
        category="彩负卷 (C-41)", process="C-41", iso=200, base_type="clear_base",
        film_type_default="negative", ir_enabled=True, recommended_samples=4,
        grain_note="明显颗粒、高反差、独特红蓝偏色与光晕",
    ),
    "generic_c41": FilmProfile(
        name="Generic C-41 Color Negative (通用)",
        crosstalk_matrix=((1.10, -0.06, -0.04), (-0.05, 1.12, -0.07), (-0.03, -0.07, 1.10)),
        gamma_contrast=1.50, toe_softness=0.045, shoulder_rolloff=1.02,
        wb_density_shift=(0.00, 0.00, 0.00), exposure_ev=-0.20, saturation=1.12,
        category="彩负卷 (C-41)", process="C-41", iso=400, base_type="orange_mask",
        film_type_default="negative", ir_enabled=True, recommended_samples=2,
        grain_note="通用 C-41 彩负基线",
    ),
    # ==================== 3. 彩色正片 / 反转片 (E-6 Slide) ====================
    "provia_100f": FilmProfile(
        name="Fujifilm Provia 100F (E-6 正片)",
        crosstalk_matrix=((1.00, 0.00, 0.00), (0.00, 1.00, 0.00), (0.00, 0.00, 1.00)),
        gamma_contrast=1.00, toe_softness=0.020, shoulder_rolloff=1.00,
        wb_density_shift=(0.00, 0.00, 0.00), exposure_ev=0.00, saturation=1.04,
        category="反转正片 (E-6)", process="E-6", iso=100, base_type="slide",
        film_type_default="positive", ir_enabled=True, recommended_samples=4,
        grain_note="RMS 8，中性忠实阶调，高 D-max 建议 4x 采样",
    ),
    "velvia_50": FilmProfile(
        name="Fujifilm Velvia 50 (E-6 高反差正片)",
        crosstalk_matrix=((1.00, 0.00, 0.00), (0.00, 1.00, 0.00), (0.00, 0.00, 1.00)),
        gamma_contrast=1.08, toe_softness=0.015, shoulder_rolloff=0.96,
        wb_density_shift=(0.00, 0.00, 0.00), exposure_ev=0.05, saturation=1.16,
        category="反转正片 (E-6)", process="E-6", iso=50, base_type="slide",
        film_type_default="positive", ir_enabled=True, recommended_samples=4,
        grain_note="RMS 9，极高饱和与深黑 D-max，强烈建议 4x/8x",
    ),
    "ektachrome_e100": FilmProfile(
        name="Kodak Ektachrome E100 (E-6 正片)",
        crosstalk_matrix=((1.00, 0.00, 0.00), (0.00, 1.00, 0.00), (0.00, 0.00, 1.00)),
        gamma_contrast=1.00, toe_softness=0.020, shoulder_rolloff=1.00,
        wb_density_shift=(0.00, 0.00, 0.00), exposure_ev=0.00, saturation=1.02,
        category="反转正片 (E-6)", process="E-6", iso=100, base_type="slide",
        film_type_default="positive", ir_enabled=True, recommended_samples=4,
        grain_note="RMS 8，低 D-min 干净白场，中性适合扫描",
    ),
    # ==================== 4. 黑白胶片 (B&W · 传统银盐关闭 IR) ====================
    "trix_400": FilmProfile(
        name="Kodak Tri-X 400 (黑白银盐)",
        crosstalk_matrix=((1.00, 0.00, 0.00), (0.00, 1.00, 0.00), (0.00, 0.00, 1.00)),
        gamma_contrast=1.12, toe_softness=0.025, shoulder_rolloff=0.98,
        wb_density_shift=(0.00, 0.00, 0.00), exposure_ev=0.00, saturation=0.0,
        category="黑白胶片 (B&W)", process="B&W", iso=400, base_type="silver_bw",
        film_type_default="mono", ir_enabled=False, recommended_samples=2,
        grain_note="RMS~17 立方颗粒，中高反差硬朗质感（禁用 IR）",
    ),
    "hp5_plus": FilmProfile(
        name="Ilford HP5 Plus 400 (黑白银盐)",
        crosstalk_matrix=((1.00, 0.00, 0.00), (0.00, 1.00, 0.00), (0.00, 0.00, 1.00)),
        gamma_contrast=0.98, toe_softness=0.035, shoulder_rolloff=1.04,
        wb_density_shift=(0.00, 0.00, 0.00), exposure_ev=0.00, saturation=0.0,
        category="黑白胶片 (B&W)", process="B&W", iso=400, base_type="silver_bw",
        film_type_default="mono", ir_enabled=False, recommended_samples=2,
        grain_note="RMS~16 立方颗粒，宽容度高、过渡柔和（禁用 IR）",
    ),
    "delta_100": FilmProfile(
        name="Ilford Delta 100 (黑白 · T颗粒)",
        crosstalk_matrix=((1.00, 0.00, 0.00), (0.00, 1.00, 0.00), (0.00, 0.00, 1.00)),
        gamma_contrast=1.02, toe_softness=0.028, shoulder_rolloff=1.02,
        wb_density_shift=(0.00, 0.00, 0.00), exposure_ev=0.00, saturation=0.0,
        category="黑白胶片 (B&W)", process="B&W", iso=100, base_type="silver_bw",
        film_type_default="mono", ir_enabled=False, recommended_samples=2,
        grain_note="核壳片状超细颗粒，解析极高（禁用 IR）",
    ),
    "double_x_5222": FilmProfile(
        name="Kodak Double-X 5222 (黑白电影卷)",
        crosstalk_matrix=((1.00, 0.00, 0.00), (0.00, 1.00, 0.00), (0.00, 0.00, 1.00)),
        gamma_contrast=1.16, toe_softness=0.022, shoulder_rolloff=0.96,
        wb_density_shift=(0.00, 0.00, 0.00), exposure_ev=0.00, saturation=0.0,
        category="黑白胶片 (B&W)", process="D-96/B&W", iso=250, base_type="silver_bw",
        film_type_default="mono", ir_enabled=False, recommended_samples=4,
        grain_note="RMS~14–17，陡峭电影灰阶与黑色电影立体感（禁用 IR）",
    ),
}


@dataclass
class GradeParams:
    exposure_ev: float = 0.0
    contrast: float = 1.0
    temperature: float = 0.0  # -1 cool .. +1 warm
    tint: float = 0.0         # -1 green .. +1 magenta
    saturation: float = 1.0
    black_point: float = 0.0  # density shift in normalized units (-0.25 .. +0.25)
    white_point: float = 1.0  # span multiplier (0.6 .. 1.6)
    toe_softness: float | None = None
    shoulder_rolloff: float | None = None
    gamma_contrast: float | None = None
    sharpen: float = 0.25

    @classmethod
    def from_profile(cls, profile: FilmProfile) -> "GradeParams":
        return cls(
            exposure_ev=profile.exposure_ev,
            contrast=1.0,
            temperature=0.0,
            tint=0.0,
            saturation=profile.saturation,
            black_point=0.0,
            white_point=1.0,
            toe_softness=profile.toe_softness,
            shoulder_rolloff=profile.shoulder_rolloff,
            gamma_contrast=profile.gamma_contrast,
            sharpen=0.25,
        )

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Basic GPU tensor operators
# ---------------------------------------------------------------------------
def gaussian_blur_separable(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable reflect-padded Gaussian blur for [B, C, H, W] tensors."""
    if sigma <= 0.1:
        return x
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-0.5 * (coords / sigma) ** 2)
    kernel = kernel / kernel.sum()

    c = x.shape[1]
    kx = kernel.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    ky = kernel.view(1, 1, -1, 1).expand(c, 1, -1, 1)

    x_pad = F.pad(x, (radius, radius, 0, 0), mode="reflect")
    x_blur = F.conv2d(x_pad, kx, groups=c)
    x_pad = F.pad(x_blur, (0, 0, radius, radius), mode="reflect")
    return F.conv2d(x_pad, ky, groups=c)


def sobel_gradients(img_1ch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    kx = (
        torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            device=img_1ch.device,
            dtype=img_1ch.dtype,
        ).view(1, 1, 3, 3)
        / 8.0
    )
    ky = kx.transpose(-1, -2)
    padded = F.pad(img_1ch, (1, 1, 1, 1), mode="reflect")
    return F.conv2d(padded, kx), F.conv2d(padded, ky)


def warp_with_flow(img: torch.Tensor, flow_xy: torch.Tensor) -> torch.Tensor:
    _, _, h, w = img.shape
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=img.device, dtype=img.dtype),
        torch.linspace(-1.0, 1.0, w, device=img.device, dtype=img.dtype),
        indexing="ij",
    )
    dx_norm = flow_xy[:, 0] * (2.0 / max(w - 1, 1))
    dy_norm = flow_xy[:, 1] * (2.0 / max(h - 1, 1))
    grid = torch.stack((xx.unsqueeze(0) + dx_norm, yy.unsqueeze(0) + dy_norm), dim=-1)
    return F.grid_sample(img, grid, mode="bicubic", padding_mode="border", align_corners=True)


# ---------------------------------------------------------------------------
# Stage 0: Active film frame & clear-base rebate detection
# ---------------------------------------------------------------------------
def detect_frame_geometry_cuda(
    rgb: torch.Tensor, ir: torch.Tensor
) -> Tuple[Tuple[int, int, int, int], Tuple[float, float, float] | None]:
    """
    Locate active image bounds (y0, y1, x0, x1) excluding opaque metal holder rails
    and clear unexposed film rebates. Returns median rebate RGB as T_base if found.
    """
    _, _, h, w = ir.shape
    row_ir = ir[0, 0].mean(dim=1)
    col_ir = ir[0, 0].mean(dim=0)

    mid_ir = float(ir[0, 0, h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4].median().item())
    rail_thresh = min(0.08, mid_ir * 0.25)
    rebate_thresh = max(0.60, mid_ir * 1.45)

    def _span(profile: torch.Tensor, size: int) -> Tuple[int, int]:
        lo = 0
        limit = size // 5
        while lo < limit and (profile[lo] < rail_thresh or profile[lo] > rebate_thresh):
            lo += 1
        hi = size
        while hi > size - limit and (
            profile[hi - 1] < rail_thresh or profile[hi - 1] > rebate_thresh
        ):
            hi -= 1
        if lo > 0:
            lo = min(lo + 16, size // 4)
        if hi < size:
            hi = max(hi - 16, (3 * size) // 4)
        return lo, hi

    y0, y1 = _span(row_ir, h)
    x0, x1 = _span(col_ir, w)

    rebate_mask = (ir[0, 0] > rebate_thresh) & (rgb[0, 2] > 0.15)
    inner = torch.zeros_like(rebate_mask)
    inner[y0:y1, x0:x1] = True
    outer_rebate = rebate_mask & (~inner)
    base_rgb: Tuple[float, float, float] | None = None
    if int(outer_rebate.sum().item()) >= 5000:
        vals = rgb[0, :, outer_rebate]
        t_base = vals.median(dim=1).values.clamp(0.05, 0.999)
        base_rgb = tuple(round(float(v), 4) for v in t_base.tolist())

    return (y0, y1, x0, x1), base_rgb


# ---------------------------------------------------------------------------
# Stage 1: Robust log-space RGB->IR dye-leakage cancellation (IRLS)
# ---------------------------------------------------------------------------
def fit_dye_leakage_cuda(
    rgb: torch.Tensor,
    ir: torch.Tensor,
    bounds: Tuple[int, int, int, int],
) -> Tuple[torch.Tensor, dict]:
    y0, y1, x0, x1 = bounds
    stride = max(1, int(math.sqrt(((y1 - y0) * (x1 - x0)) / 120_000)))

    r_sub = rgb[0, :, y0:y1:stride, x0:x1:stride].permute(1, 2, 0).reshape(-1, 3)
    i_sub = ir[0, 0, y0:y1:stride, x0:x1:stride].reshape(-1)

    valid = (
        (r_sub[:, 0] > 0.02)
        & (r_sub[:, 0] < 0.96)
        & (r_sub[:, 1] > 0.02)
        & (r_sub[:, 1] < 0.96)
        & (r_sub[:, 2] > 0.02)
        & (r_sub[:, 2] < 0.96)
        & (i_sub > 0.02)
        & (i_sub < 0.98)
    )
    if int(valid.sum().item()) < 500:
        coef = torch.tensor(
            [0.0, 0.0, 0.0, float(torch.log(ir.clamp_min(1e-3)).median())],
            device=ir.device,
            dtype=ir.dtype,
        )
        return coef, {
            "coeffs_log_rgb_bias": [0.0, 0.0, 0.0, 0.0],
            "r2": 0.0,
            "obs_factor": 1.0,
            "res_robust_std": 0.0,
        }

    lr = torch.log(r_sub[valid])
    li = torch.log(i_sub[valid])
    x_mat = torch.cat([lr, torch.ones((lr.shape[0], 1), device=ir.device, dtype=ir.dtype)], dim=1)

    coef = torch.linalg.lstsq(x_mat, li).solution
    for _ in range(2):
        res = li - x_mat @ coef
        mad = (res - res.median()).abs().median().clamp_min(1e-4) * 1.4826
        delta = 2.0 * mad
        w_irls = torch.clamp(delta / res.abs().clamp_min(1e-6), max=1.0).sqrt()
        coef = torch.linalg.lstsq(x_mat * w_irls.unsqueeze(1), li * w_irls).solution

    rgb_sum = float(coef[:3].sum().item())
    if rgb_sum > 0.85:
        scale = 0.85 / rgb_sum
        coef[:3] *= scale
        coef[3] = (li - lr @ coef[:3]).median()

    res_final = li - x_mat @ coef
    tot_var = ((li - li.mean()) ** 2).mean().clamp_min(1e-8)
    r2 = float((1.0 - (res_final**2).mean() / tot_var).item())
    mad_std = float(((res_final - res_final.median()).abs().median() * 1.4826).item())
    obs_factor = max(0.15, 1.0 - float(coef[:3].sum().item()))

    meta = {
        "coeffs_log_rgb_bias": [round(float(v), 4) for v in coef.tolist()],
        "r2": round(r2, 4),
        "obs_factor": round(obs_factor, 4),
        "res_robust_std": round(mad_std, 4),
    }
    return coef, meta


def compute_dye_cancelled_defect(
    rgb: torch.Tensor, ir: torch.Tensor, coef: torch.Tensor, obs_factor: float
) -> torch.Tensor:
    log_rgb = torch.log(rgb.clamp_min(1e-4))
    log_ir = torch.log(ir.clamp_min(1e-4))
    pred_log_ir = (
        coef[0] * log_rgb[:, 0:1]
        + coef[1] * log_rgb[:, 1:2]
        + coef[2] * log_rgb[:, 2:3]
        + coef[3]
    )
    res = (pred_log_ir - log_ir) / obs_factor
    res_bg = gaussian_blur_separable(res, sigma=18.0)
    return (res - res_bg).clamp(min=-0.5, max=5.0)


# ---------------------------------------------------------------------------
# Stage 2: Sub-pixel RGB-IR alignment on dye-cancelled defect pulses
# ---------------------------------------------------------------------------
def estimate_global_shift_fft(
    rgb_hp: torch.Tensor, ir_hp: torch.Tensor, max_shift: int = 16
) -> Tuple[float, float]:
    _, _, h, w = rgb_hp.shape
    wy = torch.hann_window(h, device=rgb_hp.device, dtype=rgb_hp.dtype).view(1, 1, h, 1)
    wx = torch.hann_window(w, device=rgb_hp.device, dtype=rgb_hp.dtype).view(1, 1, 1, w)
    win = wy * wx

    f_tgt = torch.fft.rfft2(rgb_hp * win)
    f_src = torch.fft.rfft2(ir_hp * win)

    cross = f_src * torch.conj(f_tgt)
    cross = cross / (cross.abs() + 1e-8)
    corr = torch.fft.irfft2(cross, s=(h, w)).squeeze(0).squeeze(0)
    corr_shift = torch.fft.fftshift(corr)

    cy, cx = h // 2, w // 2
    max_s = min(max_shift, cy - 1, cx - 1)
    roi = corr_shift[cy - max_s : cy + max_s + 1, cx - max_s : cx + max_s + 1]
    flat_idx = int(torch.argmax(roi).item())
    ry, rx = divmod(flat_idx, roi.shape[1])

    dy = float(ry - max_s)
    dx = float(rx - max_s)
    if 0 < ry < roi.shape[0] - 1:
        v_m, v_0, v_p = roi[ry - 1, rx].item(), roi[ry, rx].item(), roi[ry + 1, rx].item()
        denom = v_m - 2.0 * v_0 + v_p
        if abs(denom) > 1e-9:
            dy += 0.5 * (v_m - v_p) / denom
    if 0 < rx < roi.shape[1] - 1:
        v_m, v_0, v_p = roi[ry, rx - 1].item(), roi[ry, rx].item(), roi[ry, rx + 1].item()
        denom = v_m - 2.0 * v_0 + v_p
        if abs(denom) > 1e-9:
            dx += 0.5 * (v_m - v_p) / denom

    return dx, dy


def align_ir_subpixel_cuda(
    rgb: torch.Tensor,
    ir: torch.Tensor,
    bounds: Tuple[int, int, int, int],
    max_local_residual: float = 2.0,
) -> Tuple[torch.Tensor, Tuple[float, float]]:
    y0, y1, x0, x1 = bounds
    luma = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]

    coef_coarse, leak_coarse = fit_dye_leakage_cuda(rgb, ir, bounds)
    ir_defect = compute_dye_cancelled_defect(
        rgb, ir, coef_coarse, leak_coarse["obs_factor"]
    ).clamp_min(0.0)
    luma_hp = torch.clamp(gaussian_blur_separable(luma, 4.0) - luma, min=0.0)

    interior_mask = torch.zeros_like(ir_defect)
    interior_mask[:, :, y0:y1, x0:x1] = 1.0
    luma_hp_in = luma_hp * interior_mask
    ir_def_in = ir_defect * interior_mask

    ir_def_strong = torch.clamp(ir_def_in - 0.15, min=0.0)
    if float((ir_def_strong > 0.05).float().mean().item()) > 0.0002:
        dx_global, dy_global = estimate_global_shift_fft(luma_hp_in, ir_def_strong)
    else:
        dx_global, dy_global = estimate_global_shift_fft(luma_hp_in, ir_def_in)

    scales = [0.25, 0.5, 1.0]
    _, _, full_h, full_w = ir.shape
    flow = torch.zeros(
        (1, 2, max(16, int(round(full_h * scales[0]))), max(16, int(round(full_w * scales[0])))),
        device=ir.device,
        dtype=ir.dtype,
    )
    flow[:, 0] = dx_global * scales[0]
    flow[:, 1] = dy_global * scales[0]

    for idx, s in enumerate(scales):
        th, tw = max(16, int(round(full_h * s))), max(16, int(round(full_w * s)))
        if idx > 0:
            prev_s = scales[idx - 1]
            flow = F.interpolate(flow, size=(th, tw), mode="bilinear", align_corners=True) * (
                s / prev_s
            )

        tgt_s = F.interpolate(luma_hp_in, size=(th, tw), mode="area") if s < 1.0 else luma_hp_in
        src_s = F.interpolate(ir_def_strong, size=(th, tw), mode="area") if s < 1.0 else ir_def_strong

        for _ in range(2):
            warped_src = warp_with_flow(src_s, flow)
            ix, iy = sobel_gradients(warped_src)
            it = warped_src - tgt_s

            win_sigma = 14.0 * s + 4.0
            sxx = gaussian_blur_separable(ix * ix, win_sigma) + 2e-4
            syy = gaussian_blur_separable(iy * iy, win_sigma) + 2e-4
            sxy = gaussian_blur_separable(ix * iy, win_sigma)
            sxt = gaussian_blur_separable(ix * it, win_sigma)
            syt = gaussian_blur_separable(iy * it, win_sigma)

            det = (sxx * syy - sxy * sxy).clamp_min(1e-8)
            du = -(syy * sxt - sxy * syt) / det
            dv = -(sxx * syt - sxy * sxt) / det

            flow[:, 0:1] = (flow[:, 0:1] + du.clamp(-0.6, 0.6)).clamp(
                dx_global * s - max_local_residual * s, dx_global * s + max_local_residual * s
            )
            flow[:, 1:2] = (flow[:, 1:2] + dv.clamp(-0.6, 0.6)).clamp(
                dy_global * s - max_local_residual * s, dy_global * s + max_local_residual * s
            )

    ir_aligned = warp_with_flow(ir, flow).clamp(0.0, 1.0)
    return ir_aligned, (dx_global, dy_global)


# ---------------------------------------------------------------------------
# Stage 3: Adaptive dust/scratch mask (catches opaque black dirt blobs too!)
# ---------------------------------------------------------------------------
def build_dust_mask_cuda(
    rgb: torch.Tensor,
    ir_aligned: torch.Tensor,
    bounds: Tuple[int, int, int, int],
    defect_threshold: float = 0.30,
) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    """
    Re-fit exact R/G/B->IR dye leakage on aligned IR, compute physical defect tau,
    and threshold cleanly relative to the measured residual noise floor.
    Note: inside `active_bounds` (already excluding metal holder rails), even
    completely opaque dust specks (IR < 0.035) MUST be masked and repaired.
    """
    coef, leak_meta = fit_dye_leakage_cuda(rgb, ir_aligned, bounds)
    tau = compute_dye_cancelled_defect(rgb, ir_aligned, coef, leak_meta["obs_factor"])

    noise_tau = leak_meta["res_robust_std"] / leak_meta["obs_factor"]
    eff_thresh = max(defect_threshold, 5.5 * noise_tau)
    leak_meta["effective_tau_threshold"] = round(eff_thresh, 4)

    y0, y1, x0, x1 = bounds
    frame_gate = torch.zeros_like(tau)
    frame_gate[:, :, y0:y1, x0:x1] = 1.0

    # Inside active bounds, also catch near-zero opaque dirt blobs whose local IR dropped sharply
    ir_local_bg = gaussian_blur_separable(ir_aligned, sigma=12.0)
    opaque_dirt = ((ir_aligned < 0.04) & (ir_local_bg > 0.12)).float() * 1.5
    raw_score = torch.maximum(tau.clamp_min(0.0), opaque_dirt) * frame_gate

    raw_mask = torch.clamp((raw_score - eff_thresh) / (eff_thresh * 0.45 + 1e-5), 0.0, 1.0)

    # Connected-support filter keeps thin 1px linear scratches & dust blobs while removing isolated noise dots
    support_3x3 = F.avg_pool2d(raw_mask, kernel_size=3, stride=1, padding=1) * 9.0
    connected = raw_mask * torch.clamp((support_3x3 - 1.6) / 1.2, 0.0, 1.0)

    # Keep opaque dirt blobs unconditionally (already solidly multi-pixel)
    connected = torch.maximum(connected, (opaque_dirt > 0.5).float() * frame_gate)

    dilated = F.max_pool2d(connected, kernel_size=5, stride=1, padding=2)
    mask = gaussian_blur_separable(dilated, sigma=1.1).clamp(0.0, 1.0) * frame_gate
    return mask, tau, leak_meta


def apply_mask_overrides(
    base_mask: torch.Tensor,
    erase_zones: list[dict] | None = None,
    add_zones: list[dict] | None = None,
) -> torch.Tensor:
    """
    Apply normalized circular/box mask overrides from WebGPU brush or Antigravity MCP agent.
    Zone format: {"x": 0..1, "y": 0..1, "r": 0..1, "strength": 0..1}
    """
    if not erase_zones and not add_zones:
        return base_mask
    _, _, h, w = base_mask.shape
    mask = base_mask.clone()
    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, h, device=mask.device, dtype=mask.dtype),
        torch.linspace(0.0, 1.0, w, device=mask.device, dtype=mask.dtype),
        indexing="ij",
    )
    aspect = w / max(h, 1)
    for zone in erase_zones or []:
        cx, cy = float(zone["x"]), float(zone["y"])
        rad = max(0.002, float(zone.get("r", 0.025)))
        strength = max(0.0, min(1.0, float(zone.get("strength", 1.0))))
        dist = torch.sqrt(((xx - cx) * aspect) ** 2 + (yy - cy) ** 2)
        brush = torch.clamp((rad - dist) / (rad * 0.35 + 1e-5), 0.0, 1.0)
        mask = mask * (1.0 - brush * strength)
    for zone in add_zones or []:
        cx, cy = float(zone["x"]), float(zone["y"])
        rad = max(0.002, float(zone.get("r", 0.025)))
        strength = max(0.0, min(1.0, float(zone.get("strength", 1.0))))
        dist = torch.sqrt(((xx - cx) * aspect) ** 2 + (yy - cy) ** 2)
        brush = torch.clamp((rad - dist) / (rad * 0.35 + 1e-5), 0.0, 1.0)
        mask = torch.maximum(mask, brush * strength)
    return mask.clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Stage 4: Normalized Pull-Push pyramid inpainting + matched grain injection
# ---------------------------------------------------------------------------
def inpaint_with_grain_cuda(
    rgb: torch.Tensor,
    mask: torch.Tensor,
    levels: int = 6,
    use_lama: bool = False,
) -> Tuple[torch.Tensor, int]:
    valid = (1.0 - mask).clamp(0.0, 1.0)

    pyr_val = [rgb * valid]
    pyr_w = [valid]
    for _ in range(levels - 1):
        v_down = F.avg_pool2d(pyr_val[-1], kernel_size=2, stride=2, ceil_mode=True)
        w_down = F.avg_pool2d(pyr_w[-1], kernel_size=2, stride=2, ceil_mode=True)
        pyr_val.append(v_down)
        pyr_w.append(w_down)

    cur = (pyr_val[-1] / pyr_w[-1].clamp_min(1e-6)).clamp(0.0, 1.0)
    for lvl in range(levels - 2, -1, -1):
        h, w = pyr_val[lvl].shape[-2:]
        up = F.interpolate(cur, size=(h, w), mode="bilinear", align_corners=False)
        w_lvl = pyr_w[lvl]
        cur = (pyr_val[lvl] + up * (1.0 - w_lvl)).clamp(0.0, 1.0)

    lama_tiles = 0
    if use_lama and refine_large_defects_with_lama is not None:
        cur, lama_tiles = refine_large_defects_with_lama(rgb, cur, mask)

    rgb_smooth = gaussian_blur_separable(cur, sigma=1.2)
    grain_res = (rgb - rgb_smooth) * valid
    local_var = gaussian_blur_separable(grain_res * grain_res, sigma=7.0) / gaussian_blur_separable(
        valid, sigma=7.0
    ).clamp_min(1e-3)
    local_std = torch.sqrt(local_var.clamp_min(1e-8))

    white_noise = torch.randn_like(rgb)
    shaped_grain = gaussian_blur_separable(white_noise, sigma=0.55)
    shaped_grain = shaped_grain / shaped_grain.std(dim=(-2, -1), keepdim=True).clamp_min(1e-5)

    repaired = cur + shaped_grain * local_std * mask
    return (rgb * (1.0 - mask) + repaired * mask).clamp(0.0, 1.0), lama_tiles


# ---------------------------------------------------------------------------
# Stage 5: Physical optical density inversion (negative) + interactive grading
# ---------------------------------------------------------------------------
def linear_to_srgb(y_linear: torch.Tensor) -> torch.Tensor:
    y = y_linear.clamp(0.0, 1.0)
    return torch.where(
        y <= 0.0031308,
        12.92 * y,
        1.055 * (y.clamp_min(1e-7) ** (1.0 / 2.4)) - 0.055,
    ).clamp(0.0, 1.0)


def compute_negative_density_anchors(
    rgb_clean: torch.Tensor,
    profile: FilmProfile,
    bounds: Tuple[int, int, int, int],
    base_rgb_override: Tuple[float, float, float] | None = None,
) -> dict:
    """Measure T_base, d_black, d_white strictly inside active image bounds (reusable for roll lock!)."""
    y0, y1, x0, x1 = bounds
    stride = max(1, int(math.sqrt(((y1 - y0) * (x1 - x0)) / 200_000)))

    if base_rgb_override is not None:
        t_base = torch.tensor(
            base_rgb_override, device=rgb_clean.device, dtype=rgb_clean.dtype
        ).view(1, 3, 1, 1)
    else:
        sub = rgb_clean[:, :, y0:y1:stride, x0:x1:stride].reshape(3, -1)
        t_base = torch.quantile(sub, 0.992, dim=1).view(1, 3, 1, 1).clamp_min(0.05)

    sub_in = rgb_clean[:, :, y0:y1:stride, x0:x1:stride]
    density = (-torch.log10(sub_in.clamp_min(1e-5) / t_base)).clamp(min=-0.05, max=3.8)
    mat = torch.tensor(profile.crosstalk_matrix, device=rgb_clean.device, dtype=rgb_clean.dtype)
    wb = torch.tensor(
        profile.wb_density_shift, device=rgb_clean.device, dtype=rgb_clean.dtype
    ).view(1, 3, 1, 1)
    d_corr = (mat @ density.reshape(3, -1)).reshape(3, -1) + wb.reshape(3, 1)

    d_black = torch.quantile(d_corr, 0.004, dim=1)
    d_white = torch.quantile(d_corr, 0.998, dim=1)
    d_span = (d_white - d_black).clamp_min(0.35)
    return {
        "t_base": [round(float(v), 4) for v in t_base.view(3).tolist()],
        "d_black": [round(float(v), 4) for v in d_black.tolist()],
        "d_white": [round(float(v), 4) for v in (d_black + d_span).tolist()],
    }


def invert_negative_cuda(
    rgb_clean: torch.Tensor,
    profile: FilmProfile,
    bounds: Tuple[int, int, int, int],
    base_rgb_override: Tuple[float, float, float] | None = None,
    anchors_override: dict | None = None,
    grade: GradeParams | None = None,
) -> Tuple[torch.Tensor, dict]:
    _, _, h, w = rgb_clean.shape
    anchors = anchors_override or compute_negative_density_anchors(
        rgb_clean, profile, bounds, base_rgb_override=base_rgb_override
    )
    g = grade or GradeParams.from_profile(profile)

    t_base = torch.tensor(anchors["t_base"], device=rgb_clean.device, dtype=rgb_clean.dtype).view(
        1, 3, 1, 1
    )
    d_black = torch.tensor(anchors["d_black"], device=rgb_clean.device, dtype=rgb_clean.dtype).view(
        1, 3, 1, 1
    )
    d_white = torch.tensor(anchors["d_white"], device=rgb_clean.device, dtype=rgb_clean.dtype).view(
        1, 3, 1, 1
    )
    d_span = (d_white - d_black).clamp_min(0.35)

    density = (-torch.log10(rgb_clean.clamp_min(1e-5) / t_base)).clamp(min=-0.05, max=3.8)
    mat = torch.tensor(profile.crosstalk_matrix, device=rgb_clean.device, dtype=rgb_clean.dtype)
    wb = torch.tensor(
        profile.wb_density_shift, device=rgb_clean.device, dtype=rgb_clean.dtype
    ).view(1, 3, 1, 1)
    d_corr = (mat @ density.view(3, -1)).view(1, 3, h, w) + wb

    # Temperature / tint density offsets
    tt_shift = torch.tensor(
        [
            0.08 * g.temperature + 0.04 * g.tint,
            -0.06 * g.tint,
            -0.08 * g.temperature + 0.04 * g.tint,
        ],
        device=rgb_clean.device,
        dtype=rgb_clean.dtype,
    ).view(1, 3, 1, 1)

    x_norm = (d_corr + tt_shift - d_black) / (d_span * max(0.4, g.white_point)) - g.black_point
    # Apply exposure EV around midtone
    x_pos = (x_norm * (2.0 ** (g.exposure_ev * 0.55))).clamp(0.0, 1.35)

    gamma = (g.gamma_contrast if g.gamma_contrast is not None else profile.gamma_contrast) * max(
        0.5, g.contrast
    )
    toe = g.toe_softness if g.toe_softness is not None else profile.toe_softness
    shoulder = g.shoulder_rolloff if g.shoulder_rolloff is not None else profile.shoulder_rolloff

    y_linear = (x_pos**gamma) / (
        x_pos**gamma + (shoulder * (1.0 - x_pos).clamp_min(0.0) + toe) ** gamma + 1e-6
    )

    if abs(g.saturation - 1.0) > 1e-3:
        lum = 0.2126 * y_linear[:, 0:1] + 0.7152 * y_linear[:, 1:2] + 0.0722 * y_linear[:, 2:3]
        y_linear = (lum + (y_linear - lum) * g.saturation).clamp(0.0, 1.0)

    srgb = linear_to_srgb(y_linear)
    if g.sharpen > 1e-3:
        blur = gaussian_blur_separable(srgb, sigma=0.85)
        srgb = (srgb + (srgb - blur) * g.sharpen).clamp(0.0, 1.0)
    return srgb, anchors


# ---------------------------------------------------------------------------
# I/O helpers (nkscan zero-copy NumPy, .rgbi memmap, TIFF, stdlib PNG)
# ---------------------------------------------------------------------------
def _write_png_rgb8(path: Path, img: np.ndarray) -> None:
    arr = np.ascontiguousarray(img, dtype=np.uint8)
    h, w, c = arr.shape
    if c == 1:
        arr = np.repeat(arr, 3, axis=2)
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def _resize_preview_u8(img: np.ndarray, max_dim: int = 1600) -> np.ndarray:
    h, w = img.shape[:2]
    step = max(1, math.ceil(max(h, w) / max_dim))
    return img[::step, ::step]


def from_nkscan_colors(
    colors: dict[str, np.ndarray],
    ir: np.ndarray | None = None,
) -> torch.Tensor:
    """Pack zero-copy nkscan uint16 plane dict (red, green, blue) + optional ScanResult.ir into pinned FP32 RGBI."""
    r = colors["red"]
    g = colors["green"]
    b = colors["blue"]
    if ir is None:
        ir = colors.get("infrared")
    h, w = r.shape
    arr = np.empty((4, h, w), dtype=np.float32)
    inv = np.float32(1.0 / 65535.0)
    arr[0] = r.astype(np.float32) * inv
    arr[1] = g.astype(np.float32) * inv
    arr[2] = b.astype(np.float32) * inv
    arr[3] = (ir.astype(np.float32) * inv) if ir is not None else 1.0
    tensor_cpu = torch.from_numpy(arr).unsqueeze(0)
    return tensor_cpu.pin_memory() if torch.cuda.is_available() else tensor_cpu


def load_rgbi_to_pinned_tensor(input_path: Path, ir_path: Path | None = None) -> torch.Tensor:
    suffix = input_path.suffix.lower()
    if suffix == ".rgbi":
        meta_path = input_path.with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        arr = np.memmap(
            input_path, dtype=np.uint16, mode="r", shape=(meta["height"], meta["width"], 4)
        )
        host_copy = np.array(arr, copy=True)
    elif suffix in {".tif", ".tiff"}:
        if tifffile is None:
            raise RuntimeError("Reading TIFF requires tifffile.")
        img = tifffile.imread(str(input_path))
        if ir_path is not None:
            if img.ndim != 3 or img.shape[2] < 3:
                raise ValueError(f"Expected 3-channel RGB TIFF, got shape {img.shape}")
            ir_img = tifffile.imread(str(ir_path))
            if ir_img.ndim == 3:
                ir_img = ir_img[:, :, 0]
            if ir_img.shape[:2] != img.shape[:2]:
                raise ValueError(f"RGB shape {img.shape[:2]} != IR shape {ir_img.shape[:2]}")
            host_copy = np.empty((img.shape[0], img.shape[1], 4), dtype=np.uint16)
            host_copy[:, :, :3] = img[:, :, :3]
            host_copy[:, :, 3] = ir_img
        else:
            if img.ndim != 3 or img.shape[2] < 4:
                raise ValueError(
                    f"Expected 4-channel RGBI TIFF (or pass --ir), got shape {img.shape}"
                )
            host_copy = np.ascontiguousarray(img[:, :, :4], dtype=np.uint16)
    else:
        raise ValueError(f"Unsupported input format: {input_path.suffix}")

    tensor_cpu = (
        torch.from_numpy(host_copy.astype(np.float32) / 65535.0).permute(2, 0, 1).unsqueeze(0)
    )
    return tensor_cpu.pin_memory() if torch.cuda.is_available() else tensor_cpu


def generate_synthetic_5000ed_negative(
    h: int = 3900, w: int = 5780, device: torch.device = torch.device("cuda")
) -> torch.Tensor:
    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, h, device=device),
        torch.linspace(0.0, 1.0, w, device=device),
        indexing="ij",
    )

    scene_r = 0.25 + 0.55 * (1.0 - yy) + 0.15 * torch.sin(xx * 18.0) * torch.cos(yy * 12.0)
    scene_g = 0.20 + 0.45 * (1.0 - yy) + 0.12 * torch.cos(xx * 14.0 + 0.8)
    scene_b = 0.35 + 0.50 * (1.0 - yy) + 0.10 * torch.sin(yy * 20.0)
    scene = torch.stack([scene_r, scene_g, scene_b], dim=0).unsqueeze(0).clamp(0.02, 0.98)

    t_base = torch.tensor([0.88, 0.46, 0.24], device=device).view(1, 3, 1, 1)
    rgb_neg = t_base * (10.0 ** (-(0.15 + 1.15 * scene)))

    grain = gaussian_blur_separable(torch.randn_like(rgb_neg), sigma=0.55) * 0.012
    rgb_neg = (rgb_neg + grain).clamp(0.005, 0.99)

    defect = torch.zeros((1, 1, h, w), device=device)
    rng = torch.Generator(device=device).manual_seed(42)
    cy = torch.randint(100, h - 100, (250,), generator=rng, device=device)
    cx = torch.randint(100, w - 100, (250,), generator=rng, device=device)
    for y0, x0 in zip(cy.tolist(), cx.tolist()):
        defect[:, :, y0 - 3 : y0 + 4, x0 - 3 : x0 + 4] = 0.78

    scratch_dist = torch.abs((yy - 0.35) - 0.42 * (xx - 0.20))
    defect = torch.maximum(defect, (scratch_dist < 0.0008).float() * 0.72)
    defect = gaussian_blur_separable(defect, sigma=1.2)

    rgb_dirty = rgb_neg * (1.0 - 0.85 * defect)
    ir_clean = 0.82 * (rgb_neg[:, 0:1].clamp_min(1e-3) ** 0.38) + torch.randn(
        (1, 1, h, w), device=device
    ) * 0.004
    ir_aligned_truth = (ir_clean * (1.0 - 0.90 * defect)).clamp(0.01, 0.99)

    flow_misalign = torch.zeros((1, 2, h, w), device=device)
    flow_misalign[:, 0] = -1.35 - 0.35 * (xx - 0.5)
    flow_misalign[:, 1] = 0.85 + 0.25 * (yy - 0.5)
    ir_raw = warp_with_flow(ir_aligned_truth, flow_misalign)

    return torch.cat([rgb_dirty, ir_raw], dim=1)


# ---------------------------------------------------------------------------
# Pipeline entry point
# ---------------------------------------------------------------------------
@torch.inference_mode()
def run_pipeline(
    rgbi_tensor: torch.Tensor,
    profile_key: str = "vision3_5207",
    film_type: str = "negative",
    defect_threshold: float = 0.30,
    base_rgb_override: Tuple[float, float, float] | None = None,
    anchors_override: dict | None = None,
    grade: GradeParams | None = None,
    erase_zones: list[dict] | None = None,
    add_zones: list[dict] | None = None,
    return_intermediates: bool = False,
) -> Tuple[np.ndarray, np.ndarray, dict] | Tuple[np.ndarray, np.ndarray, dict, dict]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    rgbi = rgbi_tensor.to(device, non_blocking=True)
    rgb = rgbi[:, :3]
    ir = rgbi[:, 3:4]

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t1 = time.perf_counter()

    bounds, rebate_base = detect_frame_geometry_cuda(rgb, ir)
    effective_base_override = base_rgb_override if base_rgb_override is not None else rebate_base

    y0, y1, x0, x1 = bounds
    stride = max(1, int(math.sqrt(((y1 - y0) * (x1 - x0)) / 200_000)))
    raw_stats = {}
    for idx, ch_name in enumerate(["R", "G", "B", "IR"]):
        sub = rgbi[0, idx, y0:y1:stride, x0:x1:stride].reshape(-1)
        qs = torch.quantile(
            sub, torch.tensor([0.01, 0.50, 0.99, 0.995], device=device, dtype=sub.dtype)
        ).tolist()
        raw_stats[ch_name] = {
            "p01": round(qs[0], 4),
            "p50": round(qs[1], 4),
            "p99": round(qs[2], 4),
            "p995": round(qs[3], 4),
        }

    leak_meta: dict = {}
    if film_type == "mono":
        ir_aligned, global_shift = ir, (0.0, 0.0)
        mask = torch.zeros_like(ir)
        tau = torch.zeros_like(ir)
        t2 = t3 = t4 = t1
        rgb_clean = rgb
    else:
        ir_aligned, global_shift = align_ir_subpixel_cuda(rgb, ir, bounds)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t2 = time.perf_counter()

        mask, tau, leak_meta = build_dust_mask_cuda(
            rgb, ir_aligned, bounds, defect_threshold=defect_threshold
        )
        mask = apply_mask_overrides(mask, erase_zones=erase_zones, add_zones=add_zones)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t3 = time.perf_counter()

        rgb_clean, lama_tiles = inpaint_with_grain_cuda(rgb, mask, use_lama=False)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t4 = time.perf_counter()

    profile = FILM_PROFILES[profile_key]
    eff_grade = grade or GradeParams.from_profile(profile)
    if film_type == "negative":
        positive_srgb, anchors = invert_negative_cuda(
            rgb_clean,
            profile,
            bounds,
            base_rgb_override=effective_base_override,
            anchors_override=anchors_override,
            grade=eff_grade,
        )
    else:
        positive_srgb = linear_to_srgb(rgb_clean)
        anchors = {"t_base": [1.0, 1.0, 1.0], "d_black": [0.0, 0.0, 0.0], "d_white": [1.0, 1.0, 1.0]}
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t5 = time.perf_counter()

    out_16bit = (
        (positive_srgb.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0) * 65535.0)
        .round()
        .to(torch.uint16)
        .cpu()
        .numpy()
    )
    mask_8bit = (
        (mask.squeeze(0).squeeze(0).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).cpu().numpy()
    )

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    )
    active_cov = float((mask[:, :, y0:y1, x0:x1] > 0.25).float().mean().item() * 100.0)
    stats = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "resolution": f"{rgbi.shape[3]}x{rgbi.shape[2]}",
        "active_bounds_xyxy": [x0, y0, x1, y1],
        "rebate_film_base_rgb": list(rebate_base) if rebate_base else None,
        "anchors": anchors,
        "film_type": film_type,
        "profile": profile.name,
        "profile_key": profile_key,
        "grade": eff_grade.to_dict(),
        "ir_dust_removal_enabled": film_type != "mono",
        "dye_leakage_model": leak_meta,
        "raw_active_quantiles": raw_stats,
        "estimated_ir_shift_px": {
            "dx": round(global_shift[0], 3),
            "dy": round(global_shift[1], 3),
        },
        "used_film_base_rgb": anchors["t_base"],
        "dust_mask_coverage_active_pct": round(active_cov, 4),
        "timing_ms": {
            "h2d_transfer": round((t1 - t0) * 1000, 1),
            "subpixel_align": round((t2 - t1) * 1000, 1),
            "dust_mask": round((t3 - t2) * 1000, 1),
            "grain_inpaint": round((t4 - t3) * 1000, 1),
            "density_invert": round((t5 - t4) * 1000, 1),
            "total_gpu": round((t5 - t0) * 1000, 1),
        },
        "peak_vram_mb": round(peak_vram_mb, 1),
    }
    if not return_intermediates:
        return out_16bit, mask_8bit, stats

    if film_type == "negative":
        dirty_srgb, _ = invert_negative_cuda(
            rgb, profile, bounds, anchors_override=anchors, grade=eff_grade
        )
    else:
        dirty_srgb = linear_to_srgb(rgb)
    dirty_u8 = (
        (dirty_srgb.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0) * 255.0)
        .round()
        .to(torch.uint8)
        .cpu()
        .numpy()
    )
    tau_vis = (1.0 - tau.clamp(0.0, 1.0)).squeeze(0).squeeze(0)
    tau_u8 = (tau_vis * 255.0).round().to(torch.uint8).cpu().numpy()
    return (
        out_16bit,
        mask_8bit,
        stats,
        {
            "dirty_u8": dirty_u8,
            "tau_u8": tau_u8,
            "bounds": bounds,
            "rgb_clean_linear": rgb_clean.squeeze(0).permute(1, 2, 0).cpu().numpy(),
            "rgb_dirty_linear": rgb.squeeze(0).permute(1, 2, 0).cpu().numpy(),
            "mask_f32": mask.squeeze(0).squeeze(0).cpu().numpy(),
        },
    )


def _save_preview_bundle(
    preview_dir: Path,
    out_16bit: np.ndarray,
    mask_8bit: np.ndarray,
    dirty_u8: np.ndarray,
    tau_u8: np.ndarray,
    bounds: Tuple[int, int, int, int],
) -> None:
    preview_dir.mkdir(parents=True, exist_ok=True)
    y0, y1, x0, x1 = bounds
    clean_u8 = (out_16bit >> 8).astype(np.uint8)

    _write_png_rgb8(preview_dir / "positive_clean.png", _resize_preview_u8(clean_u8, 1600))
    _write_png_rgb8(preview_dir / "ir_dye_cancelled.png", _resize_preview_u8(tau_u8[:, :, None], 1600))

    overlay = clean_u8.copy().astype(np.float32)
    alpha = (mask_8bit.astype(np.float32) / 255.0)[:, :, None] * 0.90
    red = np.array([255.0, 25.0, 25.0], dtype=np.float32)
    overlay = np.clip(overlay * (1.0 - alpha) + red * alpha, 0, 255).astype(np.uint8)
    _write_png_rgb8(preview_dir / "mask_overlay.png", _resize_preview_u8(overlay, 1600))

    crop = min(512, y1 - y0, x1 - x0)
    tile = 64
    best_score = -1.0
    by, bx = y0, x0
    for y in range(y0, max(y0 + 1, y1 - crop + 1), tile):
        for x in range(x0, max(x0 + 1, x1 - crop + 1), tile):
            sc = float(mask_8bit[y : y + crop, x : x + crop].mean())
            if sc > best_score:
                best_score = sc
                by, bx = y, x

    grid = np.concatenate(
        [
            np.concatenate([dirty_u8[by : by + crop, bx : bx + crop], clean_u8[by : by + crop, bx : bx + crop]], axis=1),
            np.concatenate(
                [
                    np.repeat(tau_u8[by : by + crop, bx : bx + crop, None], 3, axis=2),
                    np.repeat(mask_8bit[by : by + crop, bx : bx + crop, None], 3, axis=2),
                ],
                axis=1,
            ),
        ],
        axis=0,
    )
    _write_png_rgb8(preview_dir / "crop_compare_dirty_clean_tau_mask.png", grid)
    print(f"Saved previews to {preview_dir} (worst-dust active crop at x={bx}, y={by}, mean_mask={best_score:.2f})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Coolscan 5000 ED GPU/CPU RGBI dust-removal & physical inversion"
    )
    parser.add_argument("--input", type=Path, help="Input .rgbi, 64-bit RGBI .tif, or RGB .tiff (with --ir)")
    parser.add_argument("--ir", type=Path, help="Separate 16-bit grayscale IR .tiff (nkscan output)")
    parser.add_argument("--output", type=Path, default=Path("output_positive.tif"))
    parser.add_argument("--preview-dir", type=Path, help="Write 8-bit PNG inspection previews here")
    parser.add_argument("--profile", choices=list(FILM_PROFILES.keys()), default="vision3_5207")
    parser.add_argument(
        "--film-type",
        choices=["negative", "positive", "mono"],
        default="negative",
    )
    parser.add_argument("--defect-threshold", type=float, default=0.30)
    parser.add_argument("--base-rgb", type=str, help="Override unexposed film base R,G,B in [0,1]")
    parser.add_argument("--exposure-ev", type=float, default=None)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()

    base_override = None
    if args.base_rgb:
        vals = [float(v.strip()) for v in args.base_rgb.split(",")]
        if len(vals) != 3:
            raise SystemExit("--base-rgb requires 3 comma-separated floats in (0, 1]")
        base_override = (vals[0], vals[1], vals[2])

    grade = GradeParams.from_profile(FILM_PROFILES[args.profile])
    if args.exposure_ev is not None:
        grade.exposure_ev = args.exposure_ev

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    want_prev = args.preview_dir is not None
    if args.demo:
        print(f"[Demo] Generating 5780x3900 synthetic negative on {device} (warmup + timed run)...")
        rgbi = generate_synthetic_5000ed_negative(3900, 5780, device=device)
        _ = run_pipeline(
            rgbi,
            profile_key=args.profile,
            film_type=args.film_type,
            defect_threshold=args.defect_threshold,
            base_rgb_override=base_override,
            grade=grade,
        )
        res = run_pipeline(
            rgbi,
            profile_key=args.profile,
            film_type=args.film_type,
            defect_threshold=args.defect_threshold,
            base_rgb_override=base_override,
            grade=grade,
            return_intermediates=want_prev,
        )
    else:
        if not args.input:
            raise SystemExit("Pass --input <file> or --demo.")
        rgbi = load_rgbi_to_pinned_tensor(args.input, ir_path=args.ir)
        res = run_pipeline(
            rgbi,
            profile_key=args.profile,
            film_type=args.film_type,
            defect_threshold=args.defect_threshold,
            base_rgb_override=base_override,
            grade=grade,
            return_intermediates=want_prev,
        )

    if want_prev:
        out_img, mask_img, stats, inter = res
        _save_preview_bundle(
            args.preview_dir, out_img, mask_img, inter["dirty_u8"], inter["tau_u8"], inter["bounds"]
        )
    else:
        out_img, mask_img, stats = res

    print(json.dumps(stats, indent=2, ensure_ascii=False))

    if not args.no_write and tifffile is not None:
        tifffile.imwrite(str(args.output), out_img, photometric="rgb")
        mask_out = args.output.with_name(args.output.stem + "_ir_mask.tif")
        tifffile.imwrite(str(mask_out), mask_img)
        print(f"Saved 16-bit TIFF: {args.output} | IR mask: {mask_out}")


if __name__ == "__main__":
    main()
