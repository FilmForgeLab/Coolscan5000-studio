param(
    [int]$Port = 8765,
    [switch]$ForceRegen,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$VenvPy = Join-Path $Root "gpu-engine\.venv\Scripts\python.exe"

if (-not (Test-Path $VenvPy)) {
    throw "未找到运行环境 ($VenvPy)。请先双击运行 setup.bat 完成安装。"
}

$DemoDir = Join-Path $Root "scans\demo_roll"
$ArgsList = @((Join-Path $Root "make_demo_roll.py"), "--out-dir", $DemoDir)
if ($ForceRegen) { $ArgsList += "--force" }

& $VenvPy @ArgsList
if ($LASTEXITCODE -ne 0) {
    throw "生成演示样本失败（退出码 $LASTEXITCODE）。"
}

& (Join-Path $PSScriptRoot "start_studio.ps1") -RollDir $DemoDir -Mode mock -Port $Port -NoBrowser:$NoBrowser
