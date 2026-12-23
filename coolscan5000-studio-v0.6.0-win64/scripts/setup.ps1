param(
    [switch]$CpuOnly,
    [switch]$SkipLama,
    [switch]$Yes
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$VenvDir = Join-Path $Root "gpu-engine\.venv"
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  Coolscan 5000 Studio v0.5.0 - 一键环境安装" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "安装目录: $Root"

function Refresh-Path {
    $machine = [System.Environment]::GetEnvironmentVariable("Path", "Machine")
    $user = [System.Environment]::GetEnvironmentVariable("Path", "User")
    $env:Path = "$machine;$user"
}

# 1. Check / install uv
Refresh-Path
$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uvCmd) {
    Write-Host "`n[1/4] 未检测到 uv，正在自动安装..." -ForegroundColor Yellow
    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if ($winget) {
        winget install --id astral-sh.uv -e --source winget --accept-package-agreements --accept-source-agreements
        Refresh-Path
        $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
    }
    if (-not $uvCmd) {
        Write-Host "尝试使用 Astral 官方脚本安装 uv..." -ForegroundColor Yellow
        powershell -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
        Refresh-Path
        $env:Path = "$env:USERPROFILE\.local\bin;$env:USERPROFILE\.cargo\bin;$env:Path"
        $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
    }
    if (-not $uvCmd) {
        throw "自动安装 uv 失败，请手动访问 https://docs.astral.sh/uv/ 安装后重试。"
    }
}
Write-Host "`n[1/4] uv 就绪: $(uv --version)" -ForegroundColor Green

# 2. Detect NVIDIA GPU
$hasNvidia = $false
if (-not $CpuOnly) {
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($smi) {
        $gpuName = (& nvidia-smi --query-gpu=name --format=csv,noheader 2>$null | Select-Object -First 1)
        if ($LASTEXITCODE -eq 0 -and $gpuName) {
            $hasNvidia = $true
            Write-Host "[2/4] 检测到 NVIDIA GPU: $gpuName (将安装 PyTorch CUDA 12.8)" -ForegroundColor Green
        }
    }
}
if (-not $hasNvidia) {
    if ($CpuOnly) {
        Write-Host "[2/4] 已指定 -CpuOnly，将安装 PyTorch CPU 版本。" -ForegroundColor Yellow
    } else {
        Write-Host "[2/4] 未检测到 NVIDIA GPU，将安装 PyTorch CPU 版本（速度较慢，仍可完整使用）。" -ForegroundColor Yellow
    }
}

# 3. Install Python 3.13 + dependencies via uv
Write-Host "`n[3/4] 正在创建 Python 3.13 虚拟环境并安装依赖（首次下载约 2~3 GB，请保持网络畅通）..." -ForegroundColor Cyan
$env:UV_PROJECT_ENVIRONMENT = $VenvDir
if ($hasNvidia) {
    uv sync --project (Join-Path $Root "gpu-engine") --no-install-project --python 3.13
    if ($LASTEXITCODE -ne 0) {
        throw "CUDA 依赖安装失败（退出码 $LASTEXITCODE）。请检查网络或尝试 -CpuOnly。"
    }
} else {
    $tmpProj = Join-Path $env:TEMP "coolscan5000-cpu-sync"
    New-Item -ItemType Directory -Force -Path $tmpProj | Out-Null
    Copy-Item (Join-Path $Root "gpu-engine\pyproject-cpu.toml") (Join-Path $tmpProj "pyproject.toml") -Force
    try {
        uv sync --project $tmpProj --no-install-project --python 3.13
        if ($LASTEXITCODE -ne 0) {
            throw "CPU 依赖安装失败（退出码 $LASTEXITCODE）。"
        }
    } finally {
        Remove-Item -Recurse -Force $tmpProj -ErrorAction SilentlyContinue
    }
}

Write-Host "`n[验证] 正在校验核心模块..." -ForegroundColor Cyan
& $VenvPy -c "import torch, nkscan, mcp, starlette, uvicorn, tifffile; print('OK | Python:', __import__('sys').version.split()[0], '| PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| nkscan:', nkscan.__version__ if hasattr(nkscan, '__version__') else 'installed')"
if ($LASTEXITCODE -ne 0) {
    throw "依赖校验失败，请检查上方报错。"
}

# 4. Optional big-lama.pt download
$lamaPath = Join-Path $Root "models\big-lama.pt"
Write-Host "`n[4/4] 大划痕 AI 修复模型 (big-lama.pt, ~196 MB, Apache-2.0)" -ForegroundColor Cyan
if (Test-Path $lamaPath) {
    Write-Host "已存在: $lamaPath" -ForegroundColor Green
} elseif ($SkipLama) {
    Write-Host "已跳过下载（稍后可手动运行 scripts\download_lama.ps1）。" -ForegroundColor Yellow
} else {
    $ans = "Y"
    if (-not $Yes) {
        $ans = Read-Host "是否现在下载 big-lama.pt？(Y/n)"
    }
    if ([string]::IsNullOrWhiteSpace($ans) -or $ans -match "^[Yy]") {
        try {
            & (Join-Path $PSScriptRoot "download_lama.ps1")
        } catch {
            Write-Host "警告: big-lama.pt 下载失败（不影响基础扫描与 Pull-Push 除尘）。稍后可重试 scripts\download_lama.ps1。" -ForegroundColor Yellow
        }
    } else {
        Write-Host "已跳过（基础除尘仍可正常工作，随时可运行 scripts\download_lama.ps1 补充）。" -ForegroundColor Yellow
    }
}

Write-Host "`n==========================================================" -ForegroundColor Green
Write-Host "  安装完成！后续快捷入口：" -ForegroundColor Green
Write-Host "  - 无扫描仪先体验:   双击 start_demo.bat"
Write-Host "  - 检测硬件与驱动:   双击 check_scanner.bat"
Write-Host "  - 扫描整卷底片:     双击 scan_roll.bat"
Write-Host "  - 启动实时暗房 UI:  双击 start_studio.bat"
Write-Host "  - 详细图文说明:     打开 使用说明.md"
Write-Host "==========================================================" -ForegroundColor Green
