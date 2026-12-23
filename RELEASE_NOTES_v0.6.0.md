## Coolscan 5000 Studio `v0.6.0` (Windows x64)

这是面向 **Nikon Coolscan** 胶片扫描仪的现代化 WebGPU 16-bit 实时暗房与本地 AI 质检工作站，本次 `v0.6.0` 一次性整合了此前所有核心更新与实机修复。

### 资产校验 / Asset & Checksum

| 文件 | 大小 | SHA-256 |
| --- | --- | --- |
| `coolscan5000-studio-v0.6.0-win64.zip` | `474.74 KB` (`486,132` bytes, `36` files) | `289D015FED1CB3592A77534A21A7844074DD14A5981DCEE4C5EADF9D9539AB70` |

Windows PowerShell 校验命令：
```powershell
Get-FileHash .\coolscan5000-studio-v0.6.0-win64.zip -Algorithm SHA256
```

> **提示**：安装包仅含自有源代码、启动脚本、配置模板与只读体检器 `bin\coolscan-usb.exe`，不含任何模型权重或私人扫描数据。

---

### 核心更新 / Highlights

- **永久留存「预扫选片工作台」**：预扫自动保存 `roll_discovery.bin` + `contact_sheet_thumb.tiff` + `prescan_meta.json`，跨重启/切卷离线预览正像缩略图、Shift 连选、`全选未扫 / 全选全部 / 清空`、预计耗时计算，同一 USB 会话连续精扫所选帧。
- **全局实时扫描进度百分比 & 安全中止**：预扫、批量精扫与单帧采集顶部实时显示 `XX.X%`、`(i/N)`、`phase / pass`、`MB / MB`、`MB/s` 与已耗时；刷新网页自动接管后台任务，点 **`中止`** 安全退出，并全程输出 `<roll_dir>\nkscan_debug.log`。
- **25 款官方手册参数胶卷预设**：按 4 大分组内置 **ECN-2 电影卷（4）/ C-41 与特种片基（14）/ E-6 正片（3）/ 黑白银盐（4，自动关闭 IR）**；Vision3 5207 为实扫校准基线，其余为基于官方 datasheet 的高质量起点。
- **「负片正扫」16-bit 线性归档（`negative_raw`）**：保留未烘焙反相/Gamma 的线性透过率 TIFF（已带亚像素 IR + `big-lama` 除尘），默认用硬件负片 LED 模拟增益平衡橙罩，亦支持 `--raw-positive-led` 传统均衡灯模式。
- **可选：本地 Strata + Qwen4 `Photo HQ` 视觉质检（0 云端费用）**：附带 `strata_photo_hq.example.json` 模板与 `start_strata_photo_hq.bat`；支持网页一键质检/应用旋转/`512×512` 切片查误杀/整卷规划，并通过 `--vram-elastic`（`POST /v1/vram`）自动借还显存（24GB 单卡零重启零降画质）。
- **网页端「切换胶卷」+ `＋ 新卷`**：多卷隔离不串盘，100% 脱离外部 AI 客户端独立运行。
- **关键修复**：
  - 修复 `nkscan 0.21.1` 红外通道放在 **`result.ir`** 而非 `colors["infrared"]` 导致的静音漏存 IR Bug（已实机验证 `LS-5000 ED + SA-30` `1x` 正常输出 `scan_1.tiff` + `scan_1_IR.tiff`）；
  - 修复网页端单帧扫描在 `negative_raw` 模式下未传 `hw_film` 的 Bug；
  - 修复部分 Win10/11 重启后系统保留端口段吞掉 `8765` 导致的 **`WinError 10013`**：启动器与服务端自动探测并顺延至 `18765` 等可用端口，且等待 `/api/status` 返回 200 后才弹出浏览器；
  - 采样倍率扩展至 `1x / 2x / 4x / 8x / 16x`（默认 `4x`），附耗时与降噪参考。

---

### 兼容范围 & 诚实说明

- **本机全链路实测**：`Nikon LS-5000 ED + SA-30 (36Strip)`（Windows 11 x64）。
- **上游 `nkscan 0.21.1` 覆盖**：`LS-5000` / `LS-50` / `LS-4000` / `LS-40` / `LS-8000` / `LS-9000`（欢迎持有这些机型的朋友在 Issues 反馈测试日志！）。
- **未来规划**：`Epson V600 / V800 / V850` 等透扫平板适配（筹备中，暂未支持硬件直连）。

### 安装步骤

1. 解压到**纯英文、无空格路径**（如 `D:\Coolscan5000Studio\`）。
2. 双击 `setup.bat` 自动安装依赖（无 N 卡自动安装 CPU 版）。
3. 没扫描仪可先双击 `start_demo.bat` 体验；接真机请先看 `使用说明.md` 配置 WinUSB（可随时无损回滚原厂驱动）。
