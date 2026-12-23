param(
    [string]$RollDir = "",
    [ValidateSet("hardware", "mock")]
    [string]$Mode = "hardware",
    [int]$Port = 8765,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$VenvPy = Join-Path $Root "gpu-engine\.venv\Scripts\python.exe"

if (-not (Test-Path $VenvPy)) {
    throw "未找到运行环境 ($VenvPy)。请先双击运行 setup.bat 完成安装。"
}

$Candidates = @($Port, 18765, 18766, 18767, 18768, 28765) | Select-Object -Unique
foreach ($p in $Candidates) {
    $listening = Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue
    if ($listening) {
        try {
            $resp = Invoke-RestMethod -Uri "http://127.0.0.1:$p/api/status" -TimeoutSec 2 -ErrorAction Stop
            if ($null -ne $resp.active_roll) {
                $url = "http://127.0.0.1:$p/"
                Write-Host "暗房服务已在运行: $url" -ForegroundColor Green
                if (-not $NoBrowser) { Start-Process $url }
                exit 0
            }
        } catch {}
    }
}

$ChosenPort = $null
foreach ($p in ($Candidates + 0)) {
    try {
        $tl = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, [int]$p)
        $tl.Start()
        $ChosenPort = $tl.LocalEndpoint.Port
        $tl.Stop()
        break
    } catch {}
}
if ($null -eq $ChosenPort) {
    throw "未找到任何可用本地端口（可能被 Windows 端口保留策略拦截）。"
}

if ($ChosenPort -ne $Port) {
    Write-Host "[提示] 默认端口 $Port 被 Windows 保留或占用，已自动切换至 $ChosenPort" -ForegroundColor Yellow
}

$Url = "http://127.0.0.1:$ChosenPort/"
if ($RollDir) {
    $env:COOLSCAN_ROLL_DIR = $RollDir
}
$env:COOLSCAN_MODE = $Mode
$env:STUDIO_HOST = "127.0.0.1"
$env:STUDIO_PORT = "$ChosenPort"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  Coolscan 5000 Studio v0.6.0 实时暗房" -ForegroundColor Cyan
Write-Host "  模式: $Mode | 地址: $Url"
if ($RollDir) { Write-Host "  胶卷目录: $RollDir" }
Write-Host "  关闭此窗口即可停止服务" -ForegroundColor Yellow
Write-Host "==========================================================" -ForegroundColor Cyan

if (-not $NoBrowser) {
    $waitCmd = "`$u='$Url'; `$api='$($Url)api/status'; for(`$i=0; `$i -lt 60; `$i++){ Start-Sleep -Milliseconds 250; try { `$null=Invoke-WebRequest -Uri `$api -UseBasicParsing -TimeoutSec 1 -ErrorAction Stop; Start-Process `$u; break } catch {} }"
    Start-Process -WindowStyle Hidden -FilePath "powershell.exe" -ArgumentList @("-NoProfile", "-Command", $waitCmd)
}

& $VenvPy (Join-Path $Root "studio_server.py")
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
