param(
    [switch]$ForceInstall,
    [switch]$WithFastModels
)

$ErrorActionPreference = "Stop"
$python = if ($env:PYTHON) { $env:PYTHON } else { "python" }
$modelDir = Join-Path $env:LOCALAPPDATA "bird-detect-crop\models"
$modelBase = "https://github.com/ultralytics/assets/releases/download/v8.4.0"
$mirrors = @("https://ghfast.top/", "https://gh-proxy.com/", "")

function Test-Ultralytics {
    & $python -c "import ultralytics" 2>$null
    return $LASTEXITCODE -eq 0
}

if ($ForceInstall -or -not (Test-Ultralytics)) {
    Write-Host "Installing ultralytics (Tsinghua mirror)..."
    & $python -m pip install --disable-pip-version-check --progress-bar off -q ultralytics -i https://pypi.tuna.tsinghua.edu.cn/simple
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Mirror failed, retrying default PyPI..."
        & $python -m pip install --disable-pip-version-check --progress-bar off -q ultralytics
    }
    if ($LASTEXITCODE -ne 0) { throw "ultralytics install failed" }
}

if (-not (Test-Ultralytics)) { throw "ultralytics cannot be imported" }

New-Item -ItemType Directory -Force -Path $modelDir | Out-Null
$models = @("yolo11x.pt")
if ($WithFastModels) { $models += @("yolo11s.pt", "yolo11n.pt") }

foreach ($name in $models) {
    $dest = Join-Path $modelDir $name
    if (Test-Path -LiteralPath $dest -PathType Leaf) {
        Write-Host "Exists: $dest"
        continue
    }
    $ok = $false
    foreach ($m in $mirrors) {
        $url = "$m$modelBase/$name"
        Write-Host "Downloading $name <- $url"
        & $python (Join-Path $PSScriptRoot "download_parallel.py") $url $dest
        if ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $dest -PathType Leaf)) {
            $ok = $true
            break
        }
        Remove-Item -LiteralPath "$dest.part" -Force -ErrorAction SilentlyContinue
    }
    if (-not $ok) { throw "Download failed: $name" }
}

Write-Host ""
Write-Host "Environment ready"
& $python -c "import ultralytics, torch, torchvision; print('ultralytics', ultralytics.__version__); print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); print('torchvision', torchvision.__version__)"
Write-Host "Model directory: $modelDir"
