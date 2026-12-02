# Street photos to 3D on a Windows laptop with an NVIDIA card

Turns Mapillary street photos of one block into a Gaussian-splat 3D model (a cloud of small coloured blobs
that looks photographic) in the 3D city's coordinates. Written for a GeForce RTX 4050 laptop card (6 GB), so the
defaults are sized for 6 GB. Untested on Windows so far; the first run on your laptop is the test.

What runs where: COLMAP finds where each photo was taken (CUDA). Brush trains the splats (Vulkan/DirectX on
the same card). Both are free and open source. Nothing is sent anywhere except the Mapillary photo download.

## Once

1. Up-to-date NVIDIA driver (GeForce Experience, or nvidia.com/drivers).
2. Python 3: `winget install Python.Python.3.12` (then open a new PowerShell window).
3. In PowerShell, in this folder:

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\setup.ps1
   ```

   Downloads COLMAP 3.12.6 (CUDA, about 180 MB) and the latest Brush into `bin\`.

## Each block

Your Mapillary token goes in an environment variable for this window only (it is not saved to any file):

```powershell
$env:MAPILLARY_TOKEN = "<paste your token here>"
python .\fetch_mapillary.py C:\nf\clifton --bbox -79.0785,43.0905,-79.0752,43.0922 --since 2025-01-01 --max 500
powershell -ExecutionPolicy Bypass -File .\run_all.ps1 C:\nf\clifton
```

The box above is Clifton Hill (the street) between Falls Ave and Victoria Ave. Expected times on an RTX 4050
laptop (estimates): download 5-15 min, features and matching 15-40 min, camera positions 10-40 min, splats
30-90 min. Keep the laptop plugged in. A rerun skips finished stages; delete a stage's folder to redo it.

At the end you get `C:\nf\clifton\results_clifton.zip`: the splat (`splat.ply`), the camera positions and the
photo list (for credits). Send it back by uploading it in the chat, or through Remote Control.

## If something fails

- `feature_extractor`, `matches_importer` or `model_transformer` option errors, or "the model did not land in place": run `bin\colmap\COLMAP.bat <command> -h`
  and tell me what it prints.
- Out of GPU memory: rerun with smaller sizes, e.g. `-MaxSize 1200 -Steps 20000`.
- Few photos placed by the mapper (it reports how many): widen the box or the dates.
- Brush makes no `.ply`: `bin\brush_help.txt` lists its options for your version; tell me what it says.

## Credits and accuracy

Photos: Mapillary contributors, CC BY-SA 4.0. The splat shows what the photos show; areas no photo saw stay empty
(nothing is filled in). Heights come from Mapillary's altitudes and are re-levelled against the 2021 lidar when
the result is imported into the game.
