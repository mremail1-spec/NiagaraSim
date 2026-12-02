# Photos -> camera positions (COLMAP, on the NVIDIA card) -> geo-registered to the game's frame -> Gaussian splats
# (Brush, on the NVIDIA card) -> a results zip to send back.
#   powershell -ExecutionPolicy Bypass -File .\run_all.ps1 C:\nf\clifton [-Steps 30000] [-MaxSize 1600]
# Each stage leaves its output in the work folder; a rerun skips stages already done (delete a folder to redo it).
param(
  [Parameter(Mandatory = $true)][string]$Work,
  [int]$Steps = 30000,          # Brush training steps (6 GB cards: 20000-30000; about 30-90 minutes)
  [int]$MaxSize = 1600          # longest image side for matching and training (6 GB cards: 1600 or less)
)
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$colmap = Join-Path $here "bin\colmap\COLMAP.bat"
$brush = (Get-ChildItem -Path (Join-Path $here "bin") -Recurse -Filter "brush*.exe" | Select-Object -First 1).FullName
$Work = (Resolve-Path $Work).Path
$img = Join-Path $Work "images"
$db = Join-Path $Work "database.db"
$sparse = Join-Path $Work "sparse"
$geo = Join-Path $Work "geo"
$dense = Join-Path $Work "dataset"
$log = Join-Path $Work "log.txt"
function Run($name, [string[]]$cmdArgs) {
  Write-Host "== $name"; $t = Get-Date
  & $colmap @cmdArgs 2>&1 | Tee-Object -FilePath $log -Append | Select-Object -Last 3
  if ($LASTEXITCODE -ne 0) { throw "$name failed (see $log). Check the options with:  $colmap $($cmdArgs[0]) -h" }
  Write-Host ("   {0:N1} min" -f ((Get-Date) - $t).TotalMinutes)
}

if (-not (Test-Path $db)) {
  Run "features (GPU SIFT)" @("feature_extractor", "--database_path", $db, "--image_path", $img,
      "--ImageReader.camera_model", "OPENCV", "--ImageReader.single_camera", "0",
      "--SiftExtraction.use_gpu", "1", "--SiftExtraction.max_image_size", "$MaxSize")
  Run "matching the chosen pairs (GPU)" @("matches_importer", "--database_path", $db,
      "--match_list_path", (Join-Path $Work "pairs.txt"), "--match_type", "pairs", "--SiftMatching.use_gpu", "1")
}
if (-not (Test-Path $sparse)) {
  New-Item -ItemType Directory -Force -Path $sparse | Out-Null
  Run "camera positions (mapper)" @("mapper", "--database_path", $db, "--image_path", $img, "--output_path", $sparse)
}
# the largest model the mapper built is the one to keep
$best = Get-ChildItem $sparse -Directory | Sort-Object { (Get-Item (Join-Path $_.FullName "images.bin")).Length } -Descending | Select-Object -First 1
if (-not (Test-Path $geo)) {
  New-Item -ItemType Directory -Force -Path $geo | Out-Null
  # into the game's frame (metres east, north, up). Not COLMAP's model_aligner: street photos lie almost on a line,
  # which leaves its fit undetermined. georef.py takes "up" from the upright photos and fits the ground plane.
  $t1 = Join-Path $Work "txt_model"; $t2 = Join-Path $Work "txt_geo"
  New-Item -ItemType Directory -Force -Path $t1, $t2 | Out-Null
  Run "model to text" @("model_converter", "--input_path", $best.FullName, "--output_path", $t1, "--output_type", "TXT")
  python (Join-Path $here "georef.py") $t1 (Join-Path $Work "ref_positions.txt") (Join-Path $Work "transform.txt")
  if ($LASTEXITCODE -ne 0) { throw "georef.py failed (see above)" }
  Run "geo-registration" @("model_transformer", "--input_path", $best.FullName, "--output_path", $geo, "--transform_path", (Join-Path $Work "transform.txt"))
  Run "check to text" @("model_converter", "--input_path", $geo, "--output_path", $t2, "--output_type", "TXT")
  python (Join-Path $here "georef.py") check $t2 (Join-Path $Work "ref_positions.txt")
  if ($LASTEXITCODE -ne 0) { Remove-Item -Recurse -Force $geo; throw "The model did not land in place (see above)" }
}
if (-not (Test-Path $dense)) {
  Run "undistorted images for training" @("image_undistorter", "--image_path", $img, "--input_path", $geo,
      "--output_path", $dense, "--output_type", "COLMAP", "--max_image_size", "$MaxSize")
  # Brush and most trainers expect sparse\0
  $s0 = Join-Path $dense "sparse\0"; New-Item -ItemType Directory -Force -Path $s0 | Out-Null
  Get-ChildItem (Join-Path $dense "sparse") -File | Move-Item -Destination $s0 -Force
}

# Gaussian splats with Brush. Its options change between releases, so only options its --help lists are used.
$help = (& $brush --help) -join "`n"
$splatOut = Join-Path $Work "splat"
New-Item -ItemType Directory -Force -Path $splatOut | Out-Null
$bArgs = @()
if ($help -match "\btrain\b") { $bArgs += "train" }
$bArgs += $dense
if ($help -match "--total-steps") { $bArgs += @("--total-steps", "$Steps") }
if ($help -match "--max-splats") { $bArgs += @("--max-splats", "1500000") }      # keeps a 6 GB card in memory
if ($help -match "--max-resolution") { $bArgs += @("--max-resolution", "$MaxSize") }
if ($help -match "--export-every") { $bArgs += @("--export-every", "$Steps") }
if ($help -match "--export-path") { $bArgs += @("--export-path", $splatOut) }
Write-Host "== Gaussian splats: brush $($bArgs -join ' ')"
$t = Get-Date
& $brush @bArgs 2>&1 | Tee-Object -FilePath $log -Append | Select-Object -Last 5
Write-Host ("   {0:N1} min" -f ((Get-Date) - $t).TotalMinutes)

# results to send back: the splat, the geo-registered cameras and the photo list (credits); not the photos
$ply = Get-ChildItem -Path $Work -Recurse -Filter "*.ply" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $ply) { Write-Warning "No .ply found: check $log and bin\brush_help.txt for how this Brush version exports." }
$res = Join-Path $Work "results"; New-Item -ItemType Directory -Force -Path $res | Out-Null
if ($ply) { Copy-Item $ply.FullName (Join-Path $res "splat.ply") -Force }
Copy-Item (Join-Path $geo "*") $res -Force
Copy-Item (Join-Path $Work "photos.json"), $log $res -Force
$zip = Join-Path $Work ("results_" + (Split-Path $Work -Leaf) + ".zip")
Compress-Archive -Path (Join-Path $res "*") -DestinationPath $zip -Force
Write-Host "Done: $zip  (send this back; the splat is in the game's frame, heights re-levelled to the lidar on import)"
