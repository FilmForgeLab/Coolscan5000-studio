# Coolscan 5000 Studio

**现代化 Nikon Coolscan 胶片扫描与 WebGPU 实时暗房工作站（Windows x64）**  
A modern, standalone Windows x64 scanning workflow and WebGPU 16-bit darkroom for **Nikon Coolscan** film scanners — replacing legacy SilverFast / NikonScan.

- **100% 本地独立运行**：无需虚拟机、无需老旧 32 位驱动、无需任何云端 API 或外部 AI 客户端
- **开箱即用**：仅 `474.74 KB`（依赖由 `setup.bat` 通过 `uv` 自动托管安装；无扫描仪也自带合成底片 Demo）
- **当前版本**：`v0.6.0`（公开发布测试版）

---

## 核心特性 / Features (`v0.6.0`)

- **WebGPU 6K 16-bit 实时暗房**：`rgba16uint` 原生纹理直传浏览器 GPU，支持 3K / 6K 原生（23.5MP）预览、实时 RGB 直方图、无损 90° 旋转、自动片门裁边、A/B 对比、左右分屏与手工 IR 掩码精修笔刷。
- **物理光学密度反相 & 25 款胶卷预设**：按官方 datasheet 特征梳理 4 大分组：
  - **电影卷 ECN-2（4 款）**：Vision3 `5203` / `5213` / `5207`（实扫校准基线） / `5219`
  - **彩负与特种片基 C-41（14 款）**：Portra `160` / `400` / `800`、Ektar `100`、Gold `200`、ColorPlus `200`、Ultramax `400`、Fuji `C200`、CineStill `50D` / `400D` / `800T`、Aerocolor IV、Phoenix `200`、Generic C-41
  - **反转正片 E-6（3 款）**：Provia `100F`、Velvia `50`、Ektachrome `E100`
  - **黑白银盐 B&W（4 款，选中自动关闭 IR）**：Tri-X `400`、HP5 Plus `400`、Delta `100`、Double-X `5222`
- **「负片正扫」16-bit 线性归档（`negative_raw`）**：保留未烘焙反相/Gamma 的 16-bit 线性 TIFF（已含亚像素 IR 配准 + `big-lama` 除尘），默认用硬件负片 LED 模拟增益平衡橙罩（暗部信噪比最优），也支持 `--raw-positive-led` 传统正片均衡灯模式，可直导 Negative Lab Pro / ColorPerfect / DaVinci。
- **永久留存「预扫选片工作台」**：保存 `roll_discovery.bin` + `contact_sheet_thumb.tiff` + `prescan_meta.json`，跨重启/切卷离线正像预览、Shift 连选、挑帧高精度批量扫描（默认 `4x`）并实时估算预计总耗时。
- **全局实时扫描进度百分比 & 安全中止**：预扫、批量与单帧采集全程显示 `XX.X%`、`(i/N)`、`phase / pass`、`MB / MB`、`MB/s` 与已耗时，支持刷新重连与回调安全中止，并全程输出 `<roll_dir>\nkscan_debug.log`。
- **可选：本地 Strata + Qwen4 `Photo HQ` 视觉质检（0 云端费用）**：`2025` 视觉 token + GPU BF16 视觉塔 + 无损 `fp16` KV；网页右侧一键 **质检当前帧 / 应用旋转 / `512×512` 切片抓误杀 / 整卷规划**；配合 `--vram-elastic` 实现 `~0.3s` 弹性显存自动借还（24GB 单卡零重启零降画质）。
- **端口自动顺延防撞车**：启动器与服务端自动跳过被系统保留（`WinError 10013`）或占用的 `8765`，顺延至 `18765` 等空闲端口，并等待 `/api/status` 就绪后再弹出浏览器。

---

## 扫描仪兼容性 / Scanner Compatibility

底层基于开源 [`activexray/nkscan`](https://github.com/activexray/nkscan) `0.21.1` 协议栈：

| 类别 | 机型 | 实测 / 兼容状态 | 说明 |
| --- | --- | --- | --- |
| 135mm | **Nikon LS-5000 ED** | **本机实测 ✅ (`SA-30` / 36Strip)** | `SA-21` / `MA-20/21` 为上游实测；`IA-20/21` / `SF-210` 理论支持 |
| 135mm | Nikon Coolscan V (LS-50 ED) | 上游实测 ✅（待本工具内测） | `SA-21` / `IA-20/21` / `MA-20/21` / `SA-30` / `SF-210` |
| 135mm | Nikon LS-4000 ED *(FireWire)* | 上游实测 ✅（`SA-21` / `SA-30`） | 需电脑具备 FireWire 及对应驱动 |
| 135mm | Nikon Coolscan IV (LS-40 ED) | 上游实测 ✅（`SA-21` / `MA-20/21`） | 其他片夹理论支持 |
| 120 | Nikon LS-9000 ED *(FireWire)* | 上游实测 ✅（`835S` / `869S`） | `869G` 等其余片夹理论支持 |
| 120 | Nikon LS-8000 ED *(FireWire)* | 上游实测 ✅（`835S` / `869S` / `869G`） | 其余片夹理论支持 |
| 平板透扫 | **Epson V600 / V800 / V850** | **未来规划中（Roadmap）** | 暂未支持硬件直连，欢迎在 Issues 投票报机型 |

> 本项目目前为个人业余开源/内测项目，**作者本人仅持有 `LS-5000 ED + SA-30`**。欢迎其他 Coolscan 机型用户提交 Issue 与 `nkscan_debug.log` 一起验证！

---

## 硬件多采样「几x」耗时参考（4000 DPI + IR）

| 采样倍率 | 理论降噪 | 单帧预计耗时 | 36 帧整卷 | 推荐场景 |
| --- | --- | --- | --- | --- |
| `1x` | 基线 | 约 `55–65s`（实测 `56.5s`） | ~35 min | 日光正常曝光、快速整卷扫 |
| `2x` | ≈ `-3 dB` | 约 `1.8–2.2 min` | ~70 min | 日常高质量兼顾速度 |
| **`4x`（默认）** | ≈ `-6 dB` | 约 `3.5–4.5 min` | ~2.5 h | 人像、逆光、重要成片精扫 |
| `8x` | ≈ `-9 dB` | 约 `7–9 min` | ~5 h | 极暗夜景、高密度反转片单帧 |
| `16x` | ≈ `-12 dB` | 约 `14–18 min` | ~9.5 h | 极端欠曝单张抢救 |

---

## 快速上手 / Quick Start (Windows 10/11 x64)

1. 前往右侧 **[Releases](../../releases)** 下载 `coolscan5000-studio-v0.6.0-win64.zip`，核对 `SHA-256` 后解压到**纯英文、无空格路径**（例如 `D:\Coolscan5000Studio\`）。
2. 双击 **`setup.bat`**：自动托管安装 `uv`、Python 3.13、PyTorch（有 NVIDIA 显卡装 CUDA 12.8，无独显自动装 CPU 版）及可选 `models\big-lama.pt` 大划痕模型（约 196 MB）。
3. **无真机先体验**：双击 **`start_demo.bat`**（自动生成模拟 Vision3 5207 负片并打开 WebGPU 实时暗房）。
4. **连接真机**（仅首次需要）：使用 [Zadig](https://zadig.akeo.ie/) 将 `LS-5000 ED` (`04B0:4002`) 替换为 **`WinUSB`** → 双击 `check_scanner.bat` 只读体检 → 双击 **`scan_roll.bat`** 引导扫描 / **`start_studio.bat`** 打开暗房（含「预扫选片」）。
   - **随时无损回滚原厂**：在「设备管理器」右键卸载 `LS-5000 ED`（勾选删除驱动），拔插 USB 重装 SilverFast / NikonScan 即可。

完整图文说明与可选本地 Strata Qwen4 `Photo HQ` 配置教程请见压缩包内 **`使用说明.md`** 与 **`strata_photo_hq.example.json`**。

---

## 问题反馈 / Bug Reports

提交 Issue 时请使用 **Bug Report 模板**，尽量附上：
1. 扫描仪型号 & 片夹（如 `LS-50 / SA-21`）
2. Windows 版本 & 显卡型号
3. 出错步骤（安装 / 预扫 / 采样扫描 / 导出 / 暗房网页）
4. 截图 + 对应胶卷目录下的 **`nkscan_debug.log` 最后 30–50 行**

> 测试新机型或新功能前，请先用普通卷/废片跑第 1 帧验证，珍贵底片请做好物理保护。

---

## 致谢与协议 / Credits & License

- 本项目自有代码采用 **MIT License**（见 `LICENSE`）。
- 底层驱动、AI 模型及依赖归属详见 `THIRD_PARTY_NOTICES.md`：感谢 [`activexray/nkscan`](https://github.com/activexray/nkscan)、[`kevihiiin/Nikon-Coolscan-RE`](https://github.com/kevihiiin/Nikon-Coolscan-RE)、`libusb` / `rusb`、`PyTorch`、`simple-lama-inpainting` (`big-lama.pt`)、`uv` 与 `Starlette`。
