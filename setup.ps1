# Installs everything inside this folder. Nothing system-wide is changed,
# except Python itself if it is missing and you agree to install it.
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
Set-Location $PSScriptRoot
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

function Find-Python {
    foreach ($v in "3.13", "3.12", "3.11") {
        try {
            $p = & py "-$v" -c "import sys, tkinter; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $p) { return $p }
        } catch {}
    }
    try {
        $p = & python -c "import sys, tkinter; assert (3,11) <= sys.version_info[:2] <= (3,13); print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $p) { return $p }
    } catch {}
    return $null
}

function Get-Part($url, $file) {
    Write-Host "  $url"
    & curl.exe -L --fail --retry 3 --progress-bar -o $file $url
    if ($LASTEXITCODE -ne 0) { throw "Download failed: $url" }
}

try {
    Write-Host "`nPankoo Edits setup`n"
    $venv = Join-Path $PSScriptRoot "runtime"
    $vpy = Join-Path $venv "Scripts\python.exe"
    if (-not (Test-Path $vpy)) {
        Write-Host "1/3 Python"
        $py = Find-Python
        if (-not $py) {
            $a = Read-Host "Python 3.12 is needed. Install it from Microsoft's winget now? (y/n)"
            if ($a -ne "y") { throw "Python is needed. Install 3.12 from python.org and run START.bat again." }
            & winget install --id Python.Python.3.12 --exact --scope user --accept-source-agreements --accept-package-agreements
            $try = Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"
            if (Test-Path $try) { $py = $try } else { $py = Find-Python }
            if (-not $py) { throw "Python was installed but not found yet. Close this window and run START.bat again." }
        }
        & $py -m venv $venv
        if ($LASTEXITCODE -ne 0) { throw "Could not create the runtime folder." }
    }
    Write-Host "2/3 Video and maths libraries"
    & $vpy -m pip install --disable-pip-version-check --only-binary=:all: -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw "The libraries could not be installed. Check your internet connection." }

    $ff = Join-Path $PSScriptRoot "ffmpeg"
    if (-not ((Test-Path "$ff\ffmpeg.exe") -and (Test-Path "$ff\ffprobe.exe"))) {
        Write-Host "3/3 FFmpeg"
        $base = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
        $tmp = Join-Path $PSScriptRoot "ffmpeg-download"
        New-Item -ItemType Directory -Force $tmp, $ff | Out-Null
        Get-Part $base "$tmp\f.zip"
        Get-Part "$base.sha256" "$tmp\f.sha"
        $want = ((Get-Content "$tmp\f.sha" -Raw).Trim() -split "\s+")[0]
        if ((Get-FileHash "$tmp\f.zip" -Algorithm SHA256).Hash -ne $want) { throw "The FFmpeg download was damaged. Try again." }
        Expand-Archive "$tmp\f.zip" "$tmp\x" -Force
        Get-ChildItem "$tmp\x" -Recurse -Include ffmpeg.exe, ffprobe.exe | Copy-Item -Destination $ff
        Remove-Item $tmp -Recurse -Force
    }
    & $vpy -c "import sys; sys.path.insert(0, '.'); from montage.media import tool, run; import cv2, scipy; run([tool('ffmpeg'), '-version']); run([tool('ffprobe'), '-version'])"
    if ($LASTEXITCODE -ne 0) { throw "The installation did not pass its check." }
    Set-Content (Join-Path $venv "ready.txt") "1"
    Write-Host "`nReady.`n"
    exit 0
} catch {
    Write-Host "`nSetup stopped: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
