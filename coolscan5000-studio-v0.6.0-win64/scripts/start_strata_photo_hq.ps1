param(
    [string]$Profile = "",
    [int]$Port = 8080,
    [string]$HostAddr = "127.0.0.1",
    [switch]$PlanOnly
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

# Auto-locate strata.cmd on PATH or default LocalAppData install
$StrataCmd = Join-Path $env:LOCALAPPDATA "Strata\terminal\current\bin\strata.cmd"
if (-not (Test-Path -LiteralPath $StrataCmd)) {
    $cmdInfo = Get-Command strata.cmd -ErrorAction SilentlyContinue
    if (-not $cmdInfo) { $cmdInfo = Get-Command strata -ErrorAction SilentlyContinue }
    if ($cmdInfo) { $StrataCmd = $cmdInfo.Source }
}
if (-not (Test-Path -LiteralPath $StrataCmd)) {
    throw "未检测到本地 Strata CLI (strata.cmd)。本组件为可选增强，不影响扫描与暗房基础功能；如需本地 Qwen4 视觉质检，请参考 使用说明.md。"
}

# Resolve profile path from arg -> env -> default LocalAppData launch folder
if (-not $Profile) { $Profile = $env:STRATA_PROFILE }
if (-not $Profile) { $Profile = Join-Path $env:LOCALAPPDATA "Strata\launch\ud-q4_k_xl-photo-hq.json" }
if (-not (Test-Path -LiteralPath $Profile)) {
    throw "未找到 Photo HQ 配置: $Profile。请参考根目录 strata_photo_hq.example.json 填写你的本地模型路径后保存。"
}

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  Coolscan 5000 Photo HQ - 本地 Qwen4 高精度视觉服务" -ForegroundColor Cyan
Write-Host "  2048 视觉 token (min 512) | KV fp16 | 32K | 弹性显存" -ForegroundColor Cyan
Write-Host "  API: http://$HostAddr`:$Port/v1" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

$serveArgs = @("serve", "--profile", $Profile, "--host", $HostAddr, "--port", "$Port", "--parallel", "1")
if ($PlanOnly) { $serveArgs += "--plan" }
& $StrataCmd @serveArgs
exit $LASTEXITCODE
