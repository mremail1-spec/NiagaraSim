"""Every tree the 2021 lidar sees: position, measured height and crown width, conifer or broadleaf.

Sources:
- NRCan HRDEM 1 m surface and terrain models, Hamilton-Niagara 2021 lidar (Open Government Licence - Canada):
  the canopy height (surface minus terrain), with the City's building outlines and water taken out.
- City of Niagara Falls orthophoto 2026 (government data): taken in early spring, when only conifers are green.

Method: crown tops are local maxima of the smoothed canopy height (over 3 m, searched in a window that grows with
the height), each canopy cell joins its nearest top (a watershed on the canopy), and the crown's width comes from
its area. Woods are thinned to one tree per 25 m2 of crown so dense stands stay drawable.

Out: build/trees/{e_km}_{n_km}.json  [[x_dm, y_dm, height_m, crown_radius_dm, conifer], ...] in game units.
world_tiles merges them with the City's street-tree inventory: an inventory tree within 3 m of a lidar crown
takes its measured height and width; lidar crowns with no inventory tree become new trees.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from nfprep.roofs import Grid, read_dem, read_ortho

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "build" / "trees"
PAD = 20


def find_trees(chm: np.ndarray, green: np.ndarray, blocked: np.ndarray):
    """Crowns in a canopy height grid (1 m, row 0 north). Returns rows, cols, heights, radii (m), conifer flags."""
    from scipy import ndimage
    from skimage.segmentation import watershed
    canopy = (chm > 3.0) & ~blocked
    if canopy.sum() < 4:
        return [np.zeros(0)] * 5
    c = ndimage.gaussian_filter(np.where(canopy, chm, 0), 1.0)
    # tops: the highest cell within a window that grows with height (tall trees have wide crowns)
    m5 = ndimage.maximum_filter(c, size=5)
    m9 = ndimage.maximum_filter(c, size=9)
    top = canopy & (c >= np.where(c > 15, m9, m5) - 1e-6) & (c > 3.0)
    lab, n = ndimage.label(top)
    if n == 0:
        return [np.zeros(0)] * 5
    seeds = np.zeros_like(lab)
    pos = ndimage.center_of_mass(top, lab, range(1, n + 1))
    for i, (r, q) in enumerate(pos):
        seeds[int(round(r)), int(round(q))] = i + 1
    crowns = watershed(-c, seeds, mask=canopy)
    idx = np.arange(1, n + 1)
    area = ndimage.sum(np.ones_like(c), crowns, idx)
    h = ndimage.maximum(chm, crowns, idx)
    gr = ndimage.mean(green, crowns, idx)
    rows = np.array([p[0] for p in pos]); cols = np.array([p[1] for p in pos])
    keep = area >= 4                                     # poles and wires make tiny "crowns"
    rad = np.sqrt(np.maximum(area, 1) / math.pi)
    return rows[keep], cols[keep], np.asarray(h)[keep], rad[keep], (np.asarray(gr)[keep] > 0.06)


def process_tile(ke, kn, to_game, footprints):
    from rasterio import features
    from rasterio.transform import from_origin
    from shapely.geometry import box
    e0, n0, e1, n1 = ke * 1000 - PAD, kn * 1000 - PAD, (ke + 1) * 1000 + PAD, (kn + 1) * 1000 + PAD
    dsm = read_dem("dsm", e0, n0, e1, n1)
    if np.isnan(dsm).all():
        return []
    dtm = read_dem("dtm", e0, n0, e1, n1)
    chm = np.nan_to_num(dsm - dtm)
    H, W = chm.shape
    tr = from_origin(e0, n1, 1.0, 1.0)
    polys = [footprints.geometries[i] for i in footprints.query(box(e0, n0, e1, n1))]
    blocked = np.zeros((H, W), bool)
    if polys:
        blocked = features.rasterize([(p.buffer(1.5), 1) for p in polys], out_shape=(H, W), transform=tr).astype(bool)
    o = read_ortho(e0, n0, e1, n1, 1.0).astype(np.float32)
    o = o[:H, :W] if o.shape[0] >= H and o.shape[1] >= W else np.resize(o, (H, W, 3))
    green = (2 * o[..., 1] - o[..., 0] - o[..., 2]) / np.maximum(o.sum(axis=2), 30)
    rows, cols, h, rad, con = find_trees(chm, green, blocked)
    if len(rows) == 0:
        return []
    E = e0 + cols + 0.5
    N = n1 - rows - 0.5
    inside = (E >= ke * 1000) & (E < (ke + 1) * 1000) & (N >= kn * 1000) & (N < (kn + 1) * 1000)
    E, N, h, rad, con = E[inside], N[inside], h[inside], rad[inside], con[inside]
    # woods: keep about one tree per 25 m2 of crown, the tallest first, so a forest stays drawable
    order = np.argsort(-h)
    taken = np.zeros((H // 5 + 2, W // 5 + 2), bool)
    keep = []
    for i in order:
        gi, gj = int((n1 - N[i]) // 5), int((E[i] - e0) // 5)
        if taken[gi, gj]:
            continue
        taken[gi, gj] = True
        keep.append(i)
    keep = np.array(keep, int)
    gx, gy = to_game(E[keep], N[keep])
    return [[int(round(x * 10)), int(round(y * 10)), round(float(hh), 1), int(round(r * 10)), int(c)]
            for x, y, hh, r, c in zip(gx, gy, h[keep], np.minimum(rad[keep], 12), con[keep])]


def main(only=None):
    from pyproj import Transformer
    from shapely.geometry import Polygon
    from shapely.strtree import STRtree
    from nfprep.world3d import LAT0, LON0
    kx = 111320.0 * math.cos(math.radians(LAT0))
    to_utm = Transformer.from_crs(4326, 2958, always_xy=True)
    to_ll = Transformer.from_crs(2958, 4326, always_xy=True)

    def to_game(e, n):
        lon, lat = to_ll.transform(e, n)
        return (np.asarray(lon) - LON0) * kx, (np.asarray(lat) - LAT0) * 110540.0
    polys = []
    for b in json.loads((ROOT / "web" / "world" / "world.json").read_text())["buildings"]:
        r, X, Y, pts = b["r"], 0, 0, []
        for i in range(0, len(r), 2):
            X += r[i]; Y += r[i + 1]
            pts.append((X / 10, Y / 10))
        if len(pts) < 3:
            continue
        P = np.array(pts)
        e, n = to_utm.transform(LON0 + P[:, 0] / kx, LAT0 + P[:, 1] / 110540.0)
        q = Polygon(np.column_stack([e, n])).buffer(0)
        if not q.is_empty:
            polys.append(q)
    footprints = STRtree(polys)
    tiles = json.loads((ROOT / "build" / "lidar" / "nrcan_tiles_niagara_falls.json").read_text())
    keys = sorted({(int(t["tile"].split("_E")[1].split("_")[0]), 4000 + int(t["tile"].split("_N4")[1].split("_")[0])) for t in tiles})
    if only:
        keys = [k for k in keys if f"{k[0]}_{k[1]}" in only]
    OUT.mkdir(parents=True, exist_ok=True)
    t0, total = time.time(), 0
    for i, (ke, kn) in enumerate(keys):
        f = OUT / f"{ke}_{kn}.json"
        if f.exists() and not only:
            continue
        trees = process_tile(ke, kn, to_game, footprints)
        f.write_text(json.dumps(trees, separators=(",", ":")))
        total += len(trees)
        print(f"[{i + 1}/{len(keys)}] E{ke} N{kn}: {len(trees)} trees, {sum(t[4] for t in trees)} conifers "
              f"({time.time() - t0:.0f} s)", flush=True)
    print(f"done: {total} trees in this run")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
