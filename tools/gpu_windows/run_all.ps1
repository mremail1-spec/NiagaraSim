# Photos -> camera positions (COLMAP, on the NVIDIA card) -> geo-registered to the game's frame -> Gaussian splats
# (Brush, on the NVIDIA card) -> a results zip to send back.
#   powershell -ExecutionPolicy Bypass -File .\run_all.ps1 C:\nf\clifton [-Steps 30000] [-MaxSize 1600]
# Each stage writes a marker in <work>\stages when it finishes; a rerun skips finished stages and redoes an
# unfinished one from scratch. To redo a finished stage, delete its marker (and the later ones).
param(
  [Parameter(Mandatory = $true)][string]$Work,
  [int]$Steps = 30000,          # Brush training steps (6 GB cards: 20000-30000; about 30-90 minutes)
  [int]$MaxSize = 1600          # longest image side for matching and training (6 GB cards: 1600 or less)
)
# Not "Stop": COLMAP and Brush print their normal progress on the error stream, and Windows PowerShell 5.1 would
# take the first progress line for a failure. Failures are caught from the programs' exit codes instead.
$ErrorActionPreference = "Continue"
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
$stages = Join-Path $Work "stages"
New-Item -ItemType Directory -Force -Path $stages | Out-Null

function Done($stage) { Test-Path (Join-Path $stages $stage) }
function Mark($stage) { Set-Content -Path (Join-Path $stages $stage) -Value (Get-Date) }
function Native($exe, [string[]]$cmdArgs) {
  # run a program; its output (both streams) as plain text into the log, the last lines on screen
  & $exe @cmdArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append | Select-Object -Last 3 | Write-Host
  return $LASTEXITCODE
}
function Run($name, [string[]]$cmdArgs) {
  Write-Host "== $name"; $t = Get-Date
  $code = Native $colmap $cmdArgs
  if ($code -ne 0) { Write-Host "$name failed (exit $code). The end of $log says why; check the options with:  $colmap $($cmdArgs[0]) -h" -ForegroundColor Red; exit 1 }
  Write-Host ("   {0:N1} min" -f ((Get-Date) - $t).TotalMinutes)
}

if (-not (Done "features")) {
  if (Test-Path $db) { Remove-Item $db -Force }          # a half-made database from an interrupted run
  Run "features (GPU SIFT)" @("feature_extractor", "--database_path", $db, "--image_path", $img,
      "--ImageReader.camera_model", "OPENCV", "--ImageReader.single_camera", "0",
      "--SiftExtraction.use_gpu", "1", "--SiftExtraction.max_image_size", "$MaxSize")
  Mark "features"
}
if (-not (Done "matching")) {
  Run "matching the chosen pairs (GPU)" @("matches_importer", "--database_path", $db,
      "--match_list_path", (Join-Path $Work "pairs.txt"), "--match_type", "pairs", "--SiftMatching.use_gpu", "1")
  Mark "matching"
}
if (-not (Done "mapper")) {
  if (Test-Path $sparse) { Remove-Item -Recurse -Force $sparse }
  New-Item -ItemType Directory -Force -Path $sparse | Out-Null
  Run "camera positions (mapper)" @("mapper", "--database_path", $db, "--image_path", $img, "--output_path", $sparse)
  Mark "mapper"
}
# the largest model the mapper built is the one to keep
$best = Get-ChildItem $sparse -Directory | Sort-Object { (Get-Item (Join-Path $_.FullName "images.bin")).Length } -Descending | Select-Object -First 1
if (-not $best) { Write-Host "The mapper placed no photos: widen the box or the dates." -ForegroundColor Red; exit 1 }
if (-not (Done "georef")) {
  # into the game's frame (metres east, north, up). Not COLMAP's model_aligner: street photos lie almost on a line,
  # which leaves its fit undetermined. georef.py takes "up" from the upright photos and fits the ground plane.
  $t1 = Join-Path $Work "txt_model"; $t2 = Join-Path $Work "txt_geo"
  foreach ($d in @($geo, $t1, $t2)) { if (Test-Path $d) { Remove-Item -Recurse -Force $d }; New-Item -ItemType Directory -Force -Path $d | Out-Null }
  Run "model to text" @("model_converter", "--input_path", $best.FullName, "--output_path", $t1, "--output_type", "TXT")
  python (Join-Path $here "georef.py") $t1 (Join-Path $Work "ref_positions.txt") (Join-Path $Work "transform.txt")
  if ($LASTEXITCODE -ne 0) { Write-Host "georef.py failed (see above)" -ForegroundColor Red; exit 1 }
  Run "geo-registration" @("model_transformer", "--input_path", $best.FullName, "--output_path", $geo, "--transform_path", (Join-Path $Work "transform.txt"))
  Run "check to text" @("model_converter", "--input_path", $geo, "--output_path", $t2, "--output_type", "TXT")
  python (Join-Path $here "georef.py") check $t2 (Join-Path $Work "ref_positions.txt")
  if ($LASTEXITCODE -ne 0) { Write-Host "The model did not land in place (see above)" -ForegroundColor Red; exit 1 }
  Mark "georef"
}
if (-not (Done "undistort")) {
  if (Test-Path $dense) { Remove-Item -Recurse -Force $dense }
  Run "undistorted images for training" @("image_undistorter", "--image_path", $img, "--input_path", $geo,
      "--output_path", $dense, "--output_type", "COLMAP", "--max_image_size", "$MaxSize")
  # Brush and most trainers expect sparse\0
  $s0 = Join-Path $dense "sparse\0"; New-Item -ItemType Directory -Force -Path $s0 | Out-Null
  Get-ChildItem (Join-Path $dense "sparse") -File | Move-Item -Destination $s0 -Force
  Mark "undistort"
}

# Gaussian splats with Brush. Its options change between releases, so only options its --help lists are used.
$splatOut = Join-Path $Work "splat"
if (-not (Done "splats")) {
  $help = (& $brush --help 2>&1 | ForEach-Object { "$_" }) -join "`n"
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
  $code = Native $brush $bArgs
  Write-Host ("   {0:N1} min (exit {1})" -f ((Get-Date) - $t).TotalMinutes, $code)
  if ($code -eq 0) { Mark "splats" }
}

# results to send back: the splat, the geo-registered cameras and the photo list (credits); not the photos
$ply = Get-ChildItem -Path $Work -Recurse -Filter "*.ply" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $ply) { Write-Warning "No .ply found: check $log and bin\brush_help.txt for how this Brush version exports." }
$res = Join-Path $Work "results"; New-Item -ItemType Directory -Force -Path $res | Out-Null
if ($ply) { Copy-Item $ply.FullName (Join-Path $res "splat.ply") -Force }
Copy-Item (Join-Path $geo "*") $res -Force
Copy-Item (Join-Path $Work "photos.json"), $log, (Join-Path $Work "transform.txt") $res -Force
$zip = Join-Path $Work ("results_" + (Split-Path $Work -Leaf) + ".zip")
Compress-Archive -Path (Join-Path $res "*") -DestinationPath $zip -Force
Write-Host "Done: $zip  (send this back; the splat is in the game's frame, heights re-levelled to the lidar on import)"
