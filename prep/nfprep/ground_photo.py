"""The real ground for the 3D city: the City's 2026 orthophoto, one image per game tile (1 m per pixel, north up).

Sources:
- City of Niagara Falls orthophoto 2026, 10 cm (NF_Ortho_2026_ImageService, City open data terms; government data),
  read at 0.5 m and resampled onto the game's grid.
- NRCan HRDEM 1 m surface and terrain models, Hamilton-Niagara 2021 lidar (Open Government Licence - Canada):
  where something stands over 2.5 m above the ground and is not green (a wall leaning in the photo, a roof
  overhang), the pixel takes the nearest ground pixel's colour instead; tree crowns stay, as shade on the grass.

Out: web/world/ground/{ix}_{iz}.webp (RGBA; alpha 0 outside the City's photo, where the game keeps its own ground).
The game uses the photo for colour and adds grass or paving texture up close by how green each pixel is.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from nfprep.roofs import Grid, read_dem, read_ortho

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "web" / "world" / "ground"
TILE = 1600.0
RES = 1.0


def tile_image(ix: int, iz: int, to_utm, boundary, footprints) -> np.ndarray | None:
    from scipy import ndimage
    from shapely import contains_xy
    from nfprep.world3d import LAT0, LON0
    kx = 111320.0 * math.cos(math.radians(LAT0))
    n = int(TILE / RES)
    x = ix * TILE + (np.arange(n) + 0.5) * RES
    z = iz * TILE + (np.arange(n) + 0.5) * RES                    # row 0 is the tile's north edge
    X, Z = np.meshgrid(x, z)
    lon, lat = LON0 + X / kx, LAT0 - Z / 110540.0
    E, N = to_utm.transform(lon.ravel(), lat.ravel())
    E, N = np.asarray(E), np.asarray(N)
    inside = contains_xy(boundary, lon.ravel(), lat.ravel())
    if not inside.any():
        return None
    e0, e1 = math.floor(E[inside].min()) - 4, math.ceil(E[inside].max()) + 4
    n0, n1 = math.floor(N[inside].min()) - 4, math.ceil(N[inside].max()) + 4
    o = read_ortho(e0, n0, e1, n1, 0.5).astype(np.float32)
    col = np.zeros((n * n, 3), np.float32)
    for k in range(3):
        col[:, k] = Grid(o[:, :, k], e0, n1, 0.5).at(E, N)
    # tall and not green: take the colour of the nearest ground pixel
    try:
        dsm = Grid(read_dem("dsm", e0, n0, e1, n1), e0, n1, 1.0)
        dtm = Grid(read_dem("dtm", e0, n0, e1, n1), e0, n1, 1.0)
        hgt = (dsm.at(E, N) - dtm.at(E, N)).reshape(n, n)
        r, g, b = (col[:, k].reshape(n, n) for k in range(3))
        hgt = np.nan_to_num(hgt)
        # only buildings lean: the City's outlines, plus the strip a tall building's walls cover in the photo;
        # trees stay as photographed (bare in spring, the ground shows through)
        from rasterio import features
        from rasterio.transform import from_origin
        from shapely.geometry import box
        tb = box(ix * TILE - 200, -(iz * TILE + TILE) - 200, ix * TILE + TILE + 200, -iz * TILE + 200)
        polys = [footprints.geometries[i] for i in footprints.query(tb)]
        fp = np.zeros((n, n), bool)
        if polys:
            fp = features.rasterize([(q, 1) for q in polys], out_shape=(n, n), transform=from_origin(ix * TILE, -iz * TILE, RES, RES)).astype(bool)
        dist = ndimage.distance_transform_edt(~fp) * RES
        # houses barely lean; only buildings over 12 m get a strip, a third of their height wide
        hb = np.where(fp & (hgt > 12), hgt, 0.0)
        lean = 0.33 * ndimage.maximum_filter(hb, size=81)
        tall = ndimage.binary_dilation(fp, iterations=1) | ((hgt > 2.5) & (dist <= lean))
        if tall.any() and (~tall).any():
            # a soft fill from the ground around (wider blurs for wider gaps), not the nearest pixel's hard shards
            img = col.reshape(n, n, 3)
            ok = (~tall).astype(np.float32)
            out, todo = img.copy(), tall.copy()
            for sig in (2, 4, 8, 16, 32, 64, 128):
                w = ndimage.gaussian_filter(ok, sig)
                got = todo & (w > 0.15)
                if got.any():
                    for k in range(3):
                        v = ndimage.gaussian_filter(img[:, :, k] * ok, sig) / np.maximum(w, 1e-6)
                        out[:, :, k][got] = v[got]
                    todo &= ~got
                if not todo.any():
                    break
            col = out.reshape(-1, 3)
    except Exception as ex:                                       # outside the survey: keep the photo as it is
        print("   no lidar mask:", ex)
    a = np.where(inside, 255, 0).astype(np.uint8)
    # the photo's own no-data (pure black or white) is outside too
    s = col.sum(axis=1)
    a[(s < 6) | (s > 760)] = 0
    return np.dstack([np.clip(col, 0, 255).astype(np.uint8).reshape(n, n, 3), a.reshape(n, n)])


def main(only=None):
    from PIL import Image
    from pyproj import Transformer
    from shapely.geometry import shape
    from shapely.ops import unary_union
    to_utm = Transformer.from_crs(4326, 2958, always_xy=True)
    bj = json.loads((ROOT / "build" / "lidar" / "nf_boundary.geojson").read_text())
    feats = bj["features"] if "features" in bj else [bj]
    boundary = unary_union([shape(f["geometry"]) for f in feats]).buffer(0.002)
    idx = json.loads((ROOT / "web" / "world" / "index.json").read_text())
    tiles = [tuple(map(int, k.split(","))) for k in idx["tiles"]]
    if only:
        tiles = [t for t in tiles if f"{t[0]}_{t[1]}" in only]
    from shapely.geometry import Polygon
    from shapely.strtree import STRtree
    polys = []
    for b in json.loads((ROOT / "web" / "world" / "world.json").read_text())["buildings"]:
        r, X, Y, pts = b["r"], 0, 0, []
        for i in range(0, len(r), 2):
            X += r[i]; Y += r[i + 1]
            pts.append((X / 10, Y / 10))                          # game x east, y north
        if len(pts) >= 3:
            q = Polygon(pts).buffer(0)
            if not q.is_empty:
                polys.append(q)
    footprints = STRtree(polys)
    OUT.mkdir(parents=True, exist_ok=True)
    t0, done, total = time.time(), [], 0
    for i, (ix, iz) in enumerate(tiles):
        f = OUT / f"{ix}_{iz}.webp"
        if f.exists() and not only:
            done.append(f"{ix}_{iz}"); continue
        img = tile_image(ix, iz, to_utm, boundary, footprints)
        if img is None:
            continue
        Image.fromarray(img, "RGBA").save(f, "WEBP", quality=72, method=4)
        done.append(f"{ix}_{iz}")
        total += f.stat().st_size
        print(f"[{i + 1}/{len(tiles)}] {ix}_{iz}: {f.stat().st_size // 1024} KB ({time.time() - t0:.0f} s)", flush=True)
    (OUT / "index.json").write_text(json.dumps({
        "tiles": sorted(set(done)), "res": RES, "tile": TILE,
        "source": "City of Niagara Falls orthophoto 2026 (government data), masked with NRCan HRDEM 2021 lidar (OGL-Canada)"}))
    print(f"done: {len(done)} tiles")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
