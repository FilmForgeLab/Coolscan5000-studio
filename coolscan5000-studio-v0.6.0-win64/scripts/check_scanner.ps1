$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
$CliExe = Join-Path $Root "bin\coolscan-usb.exe"
$VenvPy = Join-Path $Root "gpu-engine\.venv\Scripts\python.exe"
$LamaPath = Join-Path $Root "models\big-lama.pt"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  Coolscan 5000 Studio - 只读硬件与环境体检" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

Write-Host "`n[1/4] 检查 GPU / PyTorch / big-lama" -ForegroundColor Yellow
if (Test-Path $VenvPy) {
    & $VenvPy -c "import torch, nkscan; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'); print('nkscan devices:', [str(d) for d in nkscan.list_devices()])"
} else {
    Write-Host "尚未创建虚拟环境，请先运行 setup.bat" -ForegroundColor Red
}

if (Test-Path $LamaPath) {
    $mb = (Get-Item $LamaPath).Length / 1MB
    Write-Host ("big-lama.pt: 已就绪 ({0:N1} MB)" -f $mb) -ForegroundColor Green
} else {
    Write-Host "big-lama.pt: 未下载（可选，运行 scripts\download_lama.ps1 获取）" -ForegroundColor Yellow
}

Write-Host "`n[2/4] USB 描述符检查 (coolscan-usb usb-info，零 SCSI 指令)" -ForegroundColor Yellow
if (Test-Path $CliExe) {
    & $CliExe usb-info
} else {
    Write-Host "未找到 $CliExe" -ForegroundColor Red
}

Write-Host "`n[3/4] 只读 SCSI 握手探测 (coolscan-usb probe)" -ForegroundColor Yellow
if (Test-Path $CliExe) {
    & $CliExe probe
}

Write-Host "`n[4/4] 提示" -ForegroundColor Yellow
Write-Host "如果提示找不到设备或打开失败，请确认扫描仪已通电，并用 Zadig 将 04B0:4002 驱动替换为 WinUSB。"
Write-Host "详见 使用说明.md。"
