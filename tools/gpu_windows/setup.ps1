# One-time setup on the Windows laptop: checks the NVIDIA card and Python, downloads COLMAP (CUDA build) and Brush.
# Run in PowerShell from this folder:   powershell -ExecutionPolicy Bypass -File .\setup.ps1
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$bin = Join-Path $here "bin"
New-Item -ItemType Directory -Force -Path $bin | Out-Null

Write-Host "1. NVIDIA card"
try { nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader } catch { throw "nvidia-smi not found: install or update the NVIDIA driver (GeForce Experience or nvidia.com/drivers) first." }

Write-Host "2. Python 3"
try { python --version } catch { throw "Python not found: install it with   winget install Python.Python.3.12   then open a new PowerShell." }
python -m pip install --quiet --upgrade numpy

Write-Host "3. COLMAP 3.12.6 with CUDA (pinned: its command-line options are what run_all.ps1 uses)"
$colmapDir = Join-Path $bin "colmap"
if (-not (Test-Path (Join-Path $colmapDir "COLMAP.bat"))) {
  $zip = Join-Path $bin "colmap.zip"
  Invoke-WebRequest -Uri "https://github.com/colmap/colmap/releases/download/3.12.6/colmap-x64-windows-cuda.zip" -OutFile $zip
  Expand-Archive -Path $zip -DestinationPath $colmapDir -Force
  Remove-Item $zip
  # the zip may hold one folder level: bring COLMAP.bat up to bin\colmap
  $bat = Get-ChildItem -Path $colmapDir -Recurse -Filter "COLMAP.bat" | Select-Object -First 1
  if ($bat.DirectoryName -ne $colmapDir) { Get-ChildItem $bat.DirectoryName | Move-Item -Destination $colmapDir -Force }
}
& (Join-Path $colmapDir "COLMAP.bat") -h | Select-Object -First 3

Write-Host "4. Brush (Gaussian-splat trainer, latest Windows release)"
$brushExe = Get-ChildItem -Path $bin -Recurse -Filter "brush*.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $brushExe) {
  $rel = Invoke-RestMethod -Uri "https://api.github.com/repos/ArthurBrussee/brush/releases/latest" -Headers @{ "User-Agent" = "nfsim-tools" }
  $asset = $rel.assets | Where-Object { $_.name -match "windows|win|x86_64-pc-windows" -and $_.name -match "\.(zip|exe)$" } | Select-Object -First 1
  if (-not $asset) { throw "No Windows build found in Brush release $($rel.tag_name): download it by hand from github.com/ArthurBrussee/brush/releases into $bin" }
  $out = Join-Path $bin $asset.name
  Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $out
  if ($out -match "\.zip$") { Expand-Archive -Path $out -DestinationPath (Join-Path $bin "brush") -Force; Remove-Item $out }
  $brushExe = Get-ChildItem -Path $bin -Recurse -Filter "brush*.exe" | Select-Object -First 1
  Write-Host "Brush $($rel.tag_name): $($brushExe.FullName)"
}
& $brushExe.FullName --help | Out-File (Join-Path $bin "brush_help.txt")
Write-Host "Brush options saved to bin\brush_help.txt"
Write-Host "Setup done. Next: set your Mapillary token for this window only, then fetch photos (see README.md)."
