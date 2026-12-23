$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$VenvPy = Join-Path $Root "gpu-engine\.venv\Scripts\python.exe"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  Coolscan 5000 Studio v0.6.0 - 质量第一引导式扫新卷" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

$defaultName = "roll_" + (Get-Date -Format "yyyyMMdd_HHmm")
$rollName = Read-Host "新胶卷目录名 [默认: $defaultName]"
if ([string]::IsNullOrWhiteSpace($rollName)) { $rollName = $defaultName }

$film = Read-Host "片种 (negative=彩负反相 / negative_raw=负片正扫 / positive=正片 / mono=黑白银盐) [默认: negative]"
if ([string]::IsNullOrWhiteSpace($film)) { $film = "negative" }
if ($film -notin @("negative", "negative_raw", "positive", "mono")) {
    throw "不支持的片种: $film（仅限 negative / negative_raw / positive / mono）"
}

$rawLed = $false
if ($film -eq "negative_raw") {
    $ledAns = Read-Host "负片正扫测光方式：回车=负片LED增益平衡橙罩(推荐,暗部最净) / 输入 P=正片均衡LED(传统HDR RAW)"
    if ($ledAns -match "^[Pp]") { $rawLed = $true }
}

$frames = Read-Host "扫描帧范围 (all / 1 / 1-5 / 1,14,33) [默认: all]"
if ([string]::IsNullOrWhiteSpace($frames)) { $frames = "all" }

$samples = Read-Host "硬件多采样次数 (1≈1min/帧, 2≈2min/帧, 4≈4min/帧, 8≈8min/帧) [默认: 4]"
if ([string]::IsNullOrWhiteSpace($samples)) { $samples = "4" }

$lockAns = Read-Host "是否锁定首帧曝光参数保持整卷一致？(Y/n)"
$noEjectAns = Read-Host "扫完是否暂不退片（方便补扫单帧）？(Y/n)"
$exportAns = Read-Host "扫完是否立即用 RTX GPU + big-lama 批量导出 16-bit TIFF？(Y/n)"

$rollDir = Join-Path $Root "scans\$rollName"
$exportDir = Join-Path $Root "exports\$rollName"

$scanArgs = @(
    (Join-Path $Root "scan_roll_cli.py"),
    "--out-dir", $rollDir,
    "--film", $film,
    "--frames", $frames,
    "--dpi", "4000",
    "--samples", $samples
)
if ([string]::IsNullOrWhiteSpace($lockAns) -or $lockAns -match "^[Yy]") { $scanArgs += "--lock-ae" }
if ([string]::IsNullOrWhiteSpace($noEjectAns) -or $noEjectAns -match "^[Yy]") { $scanArgs += "--no-eject" }
if ($rawLed) { $scanArgs += "--raw-positive-led" }

& $VenvPy @scanArgs
if ($LASTEXITCODE -ne 0) {
    throw "扫描过程出错（退出码 $LASTEXITCODE）。请查看 $rollDir\nkscan_debug.log 定位具体阶段。"
}

if ([string]::IsNullOrWhiteSpace($exportAns) -or $exportAns -match "^[Yy]") {
    if ($film -in @("positive", "mono")) {
        Write-Host "`n提示: 正片/黑白请双击 start_studio.bat，在左上角「胶卷」下拉框切换到 '$rollName' 并选择对应片种后点「导出整卷 16-bit」。" -ForegroundColor Yellow
    } else {
        $batchMode = if ($film -eq "negative_raw") { "negative_raw" } else { "negative" }
        $profile = "vision3_5207"
        if ($batchMode -eq "negative") {
            $pIn = Read-Host "反相配置文件 (如 vision3_5207/5219/5203/5213, portra_160/400/800, ektar_100, gold_200, ultramax_400, fuji_c200, cinestill_800t, aerocolor_iv, phoenix_200) [默认: vision3_5207]"
            if (-not [string]::IsNullOrWhiteSpace($pIn)) { $profile = $pIn }
        }

        # If Strata Photo HQ elastic VRAM server is running, borrow 7680 MiB temporarily and restore in finally!
        $origReserve = $null
        try {
            $vr = Invoke-RestMethod -Uri "http://127.0.0.1:8080/v1/vram" -Method POST -ContentType "application/json" -Body "{}" -TimeoutSec 3
            if ($vr.status -eq "ok" -and $vr.reserve_mib -lt 7680) {
                $origReserve = [int]$vr.reserve_mib
                Write-Host "[弹性显存] 正在向 Strata 临时借用至 7680 MiB..." -ForegroundColor Cyan
                [void](Invoke-RestMethod -Uri "http://127.0.0.1:8080/v1/vram" -Method POST -ContentType "application/json" -Body '{"reserve_mib": 7680}' -TimeoutSec 20)
            }
        } catch {}

        try {
            Write-Host "`n正在启动 GPU + big-lama 批量导出 ($batchMode)..." -ForegroundColor Cyan
            & $VenvPy (Join-Path $Root "batch_export_roll.py") --roll-dir $rollDir --export-dir $exportDir --profile $profile --mode $batchMode
            if ($LASTEXITCODE -ne 0) {
                throw "批量导出失败（退出码 $LASTEXITCODE）。"
            }
            Write-Host "`n成片已导出至: $exportDir" -ForegroundColor Green
            Write-Host "双击 start_studio.bat，在左上角「胶卷」下拉框选择 '$rollName' 即可查看与 Qwen4 质检！" -ForegroundColor Green
        } finally {
            if ($null -ne $origReserve) {
                try {
                    [void](Invoke-RestMethod -Uri "http://127.0.0.1:8080/v1/vram" -Method POST -ContentType "application/json" -Body ("{`"reserve_mib`": $origReserve}") -TimeoutSec 20)
                    Write-Host "[弹性显存] 已将显存全部归还 Strata (reserve_mib=$origReserve)。" -ForegroundColor Green
                } catch {}
            }
        }
    }
}
