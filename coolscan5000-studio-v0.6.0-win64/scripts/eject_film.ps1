$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$VenvPy = Join-Path $Root "gpu-engine\.venv\Scripts\python.exe"

if (-not (Test-Path $VenvPy)) {
    throw "未找到运行环境 ($VenvPy)。请先双击运行 setup.bat 完成安装。"
}

Write-Host "正在请求扫描仪退片..." -ForegroundColor Cyan
& $VenvPy (Join-Path $Root "scan_roll_cli.py") --eject-only
