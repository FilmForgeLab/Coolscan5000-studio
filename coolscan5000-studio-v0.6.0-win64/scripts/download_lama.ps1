param(
    [string]$Url = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$ModelsDir = Join-Path $Root "models"
$Target = Join-Path $ModelsDir "big-lama.pt"
$TempFile = "$Target.downloading"

New-Item -ItemType Directory -Force -Path $ModelsDir | Out-Null

if (Test-Path $Target) {
    $len = (Get-Item $Target).Length
    if ($len -gt 100MB) {
        Write-Host ("已存在有效模型: {0} ({1:N1} MB)" -f $Target, ($len / 1MB)) -ForegroundColor Green
        exit 0
    }
    Write-Host "检测到不完整的 big-lama.pt，将重新下载..." -ForegroundColor Yellow
    Remove-Item -Force $Target
}

Write-Host "正在下载 big-lama.pt (~196 MB)..." -ForegroundColor Cyan
Write-Host "来源: $Url"
curl.exe -L --fail --retry 3 --retry-delay 2 -o $TempFile $Url
if ($LASTEXITCODE -ne 0 -or -not (Test-Path $TempFile)) {
    Write-Host "`n下载失败。若网络无法直连 GitHub，可手动下载并放到:" -ForegroundColor Red
    Write-Host "  $Target" -ForegroundColor Yellow
    Write-Host "  下载地址: $Url" -ForegroundColor Yellow
    exit 1
}

$downloadedLen = (Get-Item $TempFile).Length
if ($downloadedLen -lt 100MB) {
    Remove-Item -Force $TempFile -ErrorAction SilentlyContinue
    throw ("下载文件体积异常 ({0:N1} MB)，已中止。" -f ($downloadedLen / 1MB))
}

Move-Item -Force $TempFile $Target
Write-Host ("下载完成: {0} ({1:N1} MB)" -f $Target, ($downloadedLen / 1MB)) -ForegroundColor Green
