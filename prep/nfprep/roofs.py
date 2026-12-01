"""Real roofs for every building in the 3D city, from the 2021 lidar's 1 m surface model.

Sources (government data unless noted):
- NRCan HRDEM, Hamilton_Niagara_2021_2: 1 m DSM (ground plus buildings and trees) and DTM (bare earth), from the
  same lidar flight as the point clouds (Open Government Licence - Canada). Read window by window over the
  network and resampled onto a 1 m UTM 17N grid.
- City of Niagara Falls building footprints 2018: the outline each roof is cut to.
- City of Niagara Falls orthophoto 2026, 10 cm (City open data terms): roof colour, sampled at 0.5 m.

Per building: a surface over the footprint from the DSM (points 1 m apart inside, the outline every 1.5 m with the
height found just inside it), triangulated and simplified until it departs from the DSM by about 0.15 m (flat roofs
become a few triangles; gables, hips, steps and big rooftop units keep their shape). Walls run from the surface's
own edge down to the bare earth under each edge point. A building whose roof stands less than 2 m above the
ground in 2021 (gone, not yet built, or under trees) keeps its plain extruded outline.

Writes build/roofs/<UTM km tile>.json: per building id, the mesh in game metres (x east, z south from the
footprint's centroid; y = elevation minus the game's zero, 175 m), its outline loop with the ground under each
point, and a colour per vertex. Run from prep/: python3 -m nfprep.roofs [tile E_N ...]   (no argument: the city)
"""
from __future__ import annotations

import base64
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "build" / "roofs"
HRDEM = "/vsicurl/https://canelevation-dem.s3.ca-central-1.amazonaws.com/hrdem-lidar/NRCAN-Hamilton_Niagara_2021_2-1m-"
ORTHO = "https://portal.niagarafalls.ca/arcgis/rest/services/Public/NF_Ortho_2026_ImageService/ImageServer/exportImage"
UA = {"User-Agent": "nfsim-prep/0.1"}
ZERO_M = 175.0
PAD = 40
TOL = 0.15             # metres the simplified roof may depart from the surface model


def read_dem(kind: str, e0: float, n0: float, e1: float, n1: float, res: float = 1.0) -> np.ndarray:
    """The DSM or DTM over a UTM box on a north-up grid of res metres (row 0 = north edge)."""
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject, transform_bounds
    from rasterio.windows import from_bounds
    W, H = int(round((e1 - e0) / res)), int(round((n1 - n0) / res))
    out = np.full((H, W), np.nan, np.float32)
    with rasterio.open(HRDEM + kind + ".tif") as r:
        b = transform_bounds("EPSG:2958", r.crs, e0 - 20, n0 - 20, e1 + 20, n1 + 20)
        w = from_bounds(*b, r.transform).round_offsets().round_lengths()
        src = r.read(1, window=w, boundless=True, fill_value=r.nodata)
        reproject(src, out, src_transform=r.window_transform(w), src_crs=r.crs, src_nodata=r.nodata,
                  dst_transform=from_origin(e0, n1, res, res), dst_crs="EPSG:2958", dst_nodata=np.nan,
                  resampling=Resampling.bilinear)
    return out


def read_ortho(e0, n0, e1, n1, res=0.5) -> np.ndarray:
    from PIL import Image
    import io
    w, h = int((e1 - e0) / res), int((n1 - n0) / res)
    url = f"{ORTHO}?bbox={e0},{n0},{e1},{n1}&bboxSR=2958&imageSR=2958&size={w},{h}&format=jpg&f=image"
    for a in range(3):
        try:
            data = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300).read()
            return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
        except Exception:
            if a == 2:
                raise
            time.sleep(5)


class Grid:
    def __init__(self, a: np.ndarray, e0: float, n1: float, res: float):
        self.a, self.e0, self.n1, self.res = a, e0, n1, res

    def at(self, e, n):
        """Bilinear sample at UTM points."""
        a = self.a
        fx = (np.asarray(e) - self.e0) / self.res - 0.5
        fy = (self.n1 - np.asarray(n)) / self.res - 0.5
        x0 = np.clip(np.floor(fx).astype(int), 0, a.shape[1] - 2)
        y0 = np.clip(np.floor(fy).astype(int), 0, a.shape[0] - 2)
        tx, ty = np.clip(fx - x0, 0, 1), np.clip(fy - y0, 0, 1)
        return (a[y0, x0] * (1 - tx) * (1 - ty) + a[y0, x0 + 1] * tx * (1 - ty) +
                a[y0 + 1, x0] * (1 - tx) * ty + a[y0 + 1, x0 + 1] * tx * ty)


def roof_facets(poly, dsm: Grid, dtm: Grid):
    """The roof as planar facets: [(polygon UTM, (a, b, c) with z = a e + b n + c)], or None.

    The 1 m surface model inside the footprint is split into facets: flat cells (under 12 degrees) grouped by height
    (0.6 m steps), sloped cells by the direction they face (8 sectors), each group connected. Groups under 6 m2
    join their largest neighbour. Each facet gets a least-squares plane (flat ones: their median height) and is cut
    to the footprint, so the outline stays exactly the City's."""
    from rasterio import features
    from rasterio.transform import from_origin
    from scipy import ndimage
    from shapely.geometry import shape
    poly = poly.simplify(0.2, preserve_topology=True)
    if poly.area < 8 or poly.geom_type != "Polygon":
        return None
    xmin, ymin, xmax, ymax = poly.bounds
    e0, n1 = math.floor(xmin) - 1, math.ceil(ymax) + 1
    W, H = int(math.ceil(xmax) + 1 - e0), int(n1 - (math.floor(ymin) - 1))
    tr = from_origin(e0, n1, 1.0, 1.0)
    mask = features.rasterize([(poly, 1)], out_shape=(H, W), transform=tr, all_touched=False).astype(bool)
    if mask.sum() < 4:
        mask = features.rasterize([(poly, 1)], out_shape=(H, W), transform=tr, all_touched=True).astype(bool)
    ce = e0 + np.arange(W) + 0.5
    cn = n1 - np.arange(H) - 0.5
    CE, CN = np.meshgrid(ce, cn)
    Z = dsm.at(CE.ravel(), CN.ravel()).reshape(H, W)
    G = dtm.at(CE.ravel(), CN.ravel()).reshape(H, W)
    if not np.isfinite(Z[mask]).any():
        return None
    body = Z[mask]
    if np.nanmedian(body) - np.nanmedian(G[mask]) < 2.0:
        return None
    # trees over a roof: cap spikes far above the roof's own body
    q75, q25 = np.nanpercentile(body, [75, 25])
    Z = np.minimum(np.where(np.isfinite(Z), Z, q75), q75 + max(3.0, 2.5 * (q75 - q25)))
    # the surface model is soft at the edge: inside cells next to the outline take their inner neighbour's height
    inner = ndimage.binary_erosion(mask)
    if inner.sum() >= 4:
        idx = ndimage.distance_transform_edt(~inner, return_distances=False, return_indices=True)
        Z = np.where(mask & ~inner, Z[tuple(idx)], Z)
    if poly.area <= 600:                                       # a house: try the standard roof shapes first
        hr = house_roof(poly, CE, CN, Z, mask & np.isfinite(Z))
        if hr:
            return hr
    Zs = ndimage.median_filter(Z, size=3)
    gy, gx = np.gradient(Zs)                                   # per metre; rows run south
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    aspect = (np.degrees(np.arctan2(gx, gy)) + 360) % 360        # direction the slope faces, roughly
    lab = np.zeros((H, W), int)
    nxt = 1
    flat = mask & (slope < 15)
    # flat cells are one roof while the height runs on smoothly (a drainage slope); a jump over 0.35 m between
    # neighbouring cells is a real step (a parapet, a higher wing) and starts another roof
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    idx = -np.ones((H, W), int)
    fi = np.flatnonzero(flat)
    idx.flat[fi] = np.arange(len(fi))
    rows, cols = [], []
    for dy, dx in ((0, 1), (1, 0)):
        a_ = idx[:H - dy, :W - dx]
        b_ = idx[dy:, dx:]
        ok = (a_ >= 0) & (b_ >= 0) & (np.abs(Zs[:H - dy, :W - dx] - Zs[dy:, dx:]) < 0.35)
        rows.append(a_[ok]); cols.append(b_[ok])
    if len(fi):
        r_, c_ = np.concatenate(rows), np.concatenate(cols)
        _, comp = connected_components(coo_matrix((np.ones(len(r_)), (r_, c_)), shape=(len(fi), len(fi))), directed=False)
        lab.flat[fi] = comp + nxt
        nxt += comp.max() + 1
    sloped = mask & ~flat
    sector = (np.round(aspect / 45) % 8).astype(int)
    for v in range(8):
        l, n = ndimage.label(sloped & (sector == v))
        lab[l > 0] = l[l > 0] + nxt - 1
        nxt += n
    # small groups join their largest neighbour
    for _ in range(3):
        ids, counts = np.unique(lab[mask], return_counts=True)
        small = [i for i, c in zip(ids, counts) if c < 6 and i > 0]
        if not small:
            break
        for i in small:
            m = lab == i
            ring = ndimage.binary_dilation(m) & ~m & mask
            if ring.any():
                vals, cnt = np.unique(lab[ring], return_counts=True)
                lab[m] = vals[np.argmax(cnt)]
    out = []
    for i in np.unique(lab[mask]):
        m = lab == i
        if m.sum() == 0:
            continue
        e, n, z = CE[m], CN[m], Z[m]
        a, b, c = 0.0, 0.0, float(np.median(z))
        if m.sum() >= 12 and np.median(slope[m]) >= 15:
            A = np.column_stack([e - e.mean(), n - n.mean(), np.ones_like(e)])
            coef, *_ = np.linalg.lstsq(A, z, rcond=None)
            rms = float(np.sqrt(np.mean((A @ coef - z) ** 2)))
            if rms <= 0.4 and math.hypot(coef[0], coef[1]) <= 1.5:     # a real roof plane, at most about 56 degrees
                a, b = coef[0], coef[1]
                c = coef[2] - a * e.mean() - b * n.mean()
        elif m.sum() >= 12:                                             # a flat roof: follow its drainage slope
            A = np.column_stack([e - e.mean(), n - n.mean(), np.ones_like(e)])
            coef, *_ = np.linalg.lstsq(A, z, rcond=None)
            if math.hypot(coef[0], coef[1]) <= 0.1:
                a, b = coef[0], coef[1]
                c = coef[2] - a * e.mean() - b * n.mean()
        zlo, zhi = float(np.percentile(z, 2)), float(np.percentile(z, 98))
        geoms = [shape(g) for g, v in features.shapes(m.astype(np.uint8), mask=m, transform=tr) if v == 1]
        for g in geoms:
            g = g.buffer(0).simplify(0.5, preserve_topology=True).intersection(poly)
            for part in (getattr(g, "geoms", None) or [g]):
                if part.geom_type == "Polygon" and part.area >= 1.5:
                    out.append((part, (float(a), float(b), float(c)), (zlo, zhi)))
    return out or None


def house_roof(poly, CE, CN, Z, mask):
    """A fitted house roof: flat, gable (ridge along the long or short side) or hip, aligned to the footprint's
    oriented rectangle and fitted by least squares to the lidar heights. Returns facets like roof_facets, or None
    when no shape fits well (rms over 0.35 m) or the footprint is not near a rectangle."""
    from shapely.geometry import Polygon, box
    from shapely import affinity
    rect = poly.minimum_rotated_rectangle
    if rect.geom_type != "Polygon" or poly.area / rect.area < 0.78:
        return None
    c = np.array(rect.exterior.coords)[:4]
    e1, e2 = c[1] - c[0], c[2] - c[1]
    if np.hypot(*e1) < np.hypot(*e2):
        e1, e2 = e2, e1
    L, W = np.hypot(*e1) / 2, np.hypot(*e2) / 2
    eu, ev = e1 / np.hypot(*e1), e2 / np.hypot(*e2)
    ctr = c.mean(axis=0)
    from scipy import ndimage
    core = ndimage.binary_erosion(mask)                      # one cell in from the outline: the edge is soft
    if core.sum() < 12:
        core = mask
    e, n, z = CE[core], CN[core], Z[core]
    u = (e - ctr[0]) * eu[0] + (n - ctr[1]) * eu[1]
    v = (e - ctr[0]) * ev[0] + (n - ctr[1]) * ev[1]
    cand = {"flat": np.zeros_like(u), "gable": np.abs(v), "gable_cross": np.abs(u),
            "hip": np.maximum(np.abs(v), np.abs(u) - (L - W))}
    fits = {}
    for k, f in cand.items():
        keep = np.ones(len(z), bool)
        for _ in range(3):                                   # robust: refit without the worst fifth (trees, dormers)
            if k == "flat":
                hr, sl = float(np.median(z[keep])), 0.0
            else:
                A = np.column_stack([np.ones_like(f), -f])
                (hr, sl), *_ = np.linalg.lstsq(A[keep], z[keep], rcond=None)
            res = np.abs(hr - sl * f - z)
            keep = res <= np.percentile(res, 80)
        if k != "flat" and not 0.12 <= sl <= 1.3:
            continue
        inliers = float(np.mean(res <= 0.4))
        rms = float(np.sqrt(np.mean(res[keep] ** 2)))
        if inliers >= 0.7:
            fits[k] = (rms, float(hr), float(sl))
    if not fits:
        return None
    best = min(fits, key=lambda k: fits[k][0])
    if best != "flat" and fits.get("flat") and fits["flat"][0] - fits[best][0] < 0.08:
        best = "flat"
    rms, hr, sl = fits[best]
    if rms > 0.3:
        return None
    zlo, zhi = float(np.percentile(z, 1)) - 0.5, hr
    to_utm = lambda pu, pv: (ctr[0] + pu * eu[0] + pv * ev[0], ctr[1] + pu * eu[1] + pv * ev[1])

    def plane(gu, gv, k0):
        """z = hr - sl * (gu*u + gv*v): as a, b, c in UTM."""
        a = -sl * (gu * eu[0] + gv * ev[0])
        b = -sl * (gu * eu[1] + gv * ev[1])
        c0 = hr - a * ctr[0] - b * ctr[1]
        return (float(a), float(b), float(c0))

    big = 4 * (L + W)
    # sloped roofs reach past the walls (eaves, 0.45 m, an assumed typical overhang: inferred); the walls stay on
    # the City's outline and rise to the roof line, gable ends included
    EAVE = 0.0 if best == "flat" else 0.45
    roof_area = poly.buffer(EAVE, join_style=2) if EAVE else poly

    def region(pts_uv):
        return Polygon([to_utm(pu, pv) for pu, pv in pts_uv]).intersection(roof_area)

    def surface(pe, pn):
        uu = (pe - ctr[0]) * eu[0] + (pn - ctr[1]) * eu[1]
        vv = (pe - ctr[0]) * ev[0] + (pn - ctr[1]) * ev[1]
        f = {"flat": 0 * uu, "gable": np.abs(vv), "gable_cross": np.abs(uu),
             "hip": np.maximum(np.abs(vv), np.abs(uu) - (L - W))}[best]
        return np.clip(hr - sl * f, zlo, zhi)
    if best == "flat":
        parts = [(roof_area, (0.0, 0.0, hr))]
    elif best == "gable":
        parts = [(region([(-big, 0), (big, 0), (big, big), (-big, big)]), plane(0, 1, 0)),
                 (region([(-big, 0), (big, 0), (big, -big), (-big, -big)]), plane(0, -1, 0))]
    elif best == "gable_cross":
        parts = [(region([(0, -big), (0, big), (big, big), (big, -big)]), plane(1, 0, 0)),
                 (region([(0, -big), (0, big), (-big, big), (-big, -big)]), plane(-1, 0, 0))]
    else:
        r = L - W                                    # half the ridge's length
        parts = [(region([(-r, 0), (r, 0), (big + r, big), (-big - r, big)]), plane(0, 1, 0)),
                 (region([(-r, 0), (r, 0), (big + r, -big), (-big - r, -big)]), plane(0, -1, 0)),
                 (region([(r, 0), (big + r, big), (big + r, -big)]), plane(1, 0, 0)),
                 (region([(-r, 0), (-big - r, big), (-big - r, -big)]), plane(-1, 0, 0))]
    out = []
    for g, pl in parts:
        for part in (getattr(g, "geoms", None) or [g]):
            if part.geom_type == "Polygon" and part.area >= 0.5:
                out.append((part, pl, (zlo, zhi)))
    if not out:
        return None
    # the walls: the outline every 0.5 m (so a gable end reaches up to the ridge), topped by the roof surface
    from shapely.geometry.polygon import orient
    walls = []
    for ring in [orient(poly, 1.0).exterior] + list(orient(poly, 1.0).interiors):
        cs = np.array(ring.coords)
        seq = []
        for p0, p1 in zip(cs[:-1], cs[1:]):                  # every corner, then points 0.5 m apart along the edge
            k = max(1, int(np.hypot(*(p1 - p0)) / 0.5))
            seq.extend(p0 + (p1 - p0) * (np.arange(k) / k)[:, None])
        pts = np.array(seq)
        walls.append(np.column_stack([pts, surface(pts[:, 0], pts[:, 1])]))
    res = Facets(out)
    res.walls = walls
    return res


class Facets(list):
    """Roof facets with their own walls (house roofs: the walls follow the outline, not the overhanging roof)."""
    walls = None



def _boundary_loop(T):
    """The outer boundary of a triangle mesh as ordered vertex indices (the longest loop), or None."""
    from collections import Counter, defaultdict
    edges = Counter()
    for a, b, c in T:
        for u, v in ((a, b), (b, c), (c, a)):
            edges[(u, v)] += 1
    nxt = {}
    for (u, v) in edges:
        if (v, u) not in edges:
            nxt[u] = v
    if not nxt:
        return None
    best, seen = [], set()
    for s in list(nxt):
        if s in seen:
            continue
        loop, u = [], s
        while u not in seen and u in nxt:
            seen.add(u); loop.append(u); u = nxt[u]
        if len(loop) > len(best):
            best = loop
    return np.array(best) if len(best) >= 3 else None


def _b64(a, dt):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dt).tobytes()).decode()


def process_tile(ke: int, kn: int, buildings: list, to_game) -> dict:
    """Roofs for the buildings whose centroid falls in UTM km tile (ke, kn)."""
    from shapely.geometry import Polygon
    e0, n0 = ke * 1000 - PAD, kn * 1000 - PAD
    e1, n1 = (ke + 1) * 1000 + PAD, (kn + 1) * 1000 + PAD
    dsm = Grid(read_dem("dsm", e0, n0, e1, n1), e0, n1, 1.0)
    dtm = Grid(read_dem("dtm", e0, n0, e1, n1), e0, n1, 1.0)
    if np.isnan(dsm.a).all():
        return {}
    oe0, on0, oe1, on1 = ke * 1000 - 20, kn * 1000 - 20, (ke + 1) * 1000 + 20, (kn + 1) * 1000 + 20
    ortho = read_ortho(oe0, on0, oe1, on1)
    out = {}
    for bid, ring_u, cx_g, cy_g in buildings:
        try:
            facets = roof_facets(Polygon(ring_u).buffer(0), dsm, dtm)
        except Exception:
            facets = None
        if not facets:
            continue
        out[bid] = encode(facets, dtm, ortho, oe0, on1, to_game, cx_g, cy_g)
    return out


def encode(facets, dtm: Grid, ortho, oe0, on1, to_game, cx_g, cy_g) -> dict:
    """Roof triangles (with an orthophoto colour per vertex) and the walls under every facet edge, in game units:
    decimetres, x east and z south of the footprint's centroid, y = elevation minus the game's zero."""
    import mapbox_earcut as earcut
    RV, RT, WV = [], [], []
    from shapely.geometry.polygon import orient
    for pg, (a, b, c), (zlo, zhi) in facets:
        pg = orient(pg, 1.0)                                   # outline counter-clockwise (east, north): walls face out
        ext = np.array(pg.exterior.coords)[:-1]
        holes = [np.array(h.coords)[:-1] for h in pg.interiors]
        pts = np.vstack([ext] + holes) if holes else ext
        rings = np.cumsum([len(ext)] + [len(h) for h in holes]).astype(np.uint32)
        tri = earcut.triangulate_float64(pts, rings).reshape(-1, 3)
        if len(tri) == 0:
            continue
        z = np.clip(a * pts[:, 0] + b * pts[:, 1] + c, zlo, zhi)          # within the heights measured on it
        base = sum(len(r) for r in RV)
        RV.append(np.column_stack([pts, z]))
        RT.append(tri + base)
        # walls: every edge of the facet, from the ground under it to the facet's height there (inner ones hide
        # inside the building; outer ones are the facade; steps between roof levels come out as short walls)
        if getattr(facets, "walls", None) is None:
            for ring_pts in [ext] + holes:
                zr = np.clip(a * ring_pts[:, 0] + b * ring_pts[:, 1] + c, zlo, zhi)
                WV.append(np.column_stack([ring_pts, zr]))
    if getattr(facets, "walls", None) is not None:
        WV = list(facets.walls)
    if not RV:
        return None
    V = np.vstack(RV)
    T = np.vstack(RT)
    gx, gy = to_game(V[:, 0], V[:, 1])
    v = np.column_stack([(gx - cx_g) * 10, (V[:, 2] - ZERO_M) * 10, -(gy - cy_g) * 10]).round()
    px = np.clip(((V[:, 0] - oe0) / 0.5).astype(int), 2, ortho.shape[1] - 3)
    py = np.clip(((on1 - V[:, 1]) / 0.5).astype(int), 2, ortho.shape[0] - 3)
    col = sum(ortho[py + dy, px + dx].astype(np.int32) for dy in (-2, 0, 2) for dx in (-2, 0, 2)) // 9
    # walls: ring lengths, then per point x, z, top y, ground y
    lens, W = [], []
    for r in WV:
        g = dtm.at(r[:, 0], r[:, 1]) - 0.3
        wx, wy = to_game(r[:, 0], r[:, 1])
        W.append(np.column_stack([(wx - cx_g) * 10, -(wy - cy_g) * 10, (r[:, 2] - ZERO_M) * 10, (g - ZERO_M) * 10]).round())
        lens.append(len(r))
    return {"v": _b64(v, "<i2"), "t": _b64(T, "<u2" if len(V) < 65535 else "<u4"), "c": _b64(col, "u1"),
            "w": _b64(np.vstack(W), "<i2"), "wl": lens, "f": len(facets),
            "h": round(float(np.percentile(V[:, 2], 95) - np.median(dtm.at(V[:, 0], V[:, 1]))), 1)}


def main(only=None):
    from pyproj import Transformer
    from nfprep.world3d import LAT0, LON0
    kx = 111320.0 * math.cos(math.radians(LAT0))
    to_utm = Transformer.from_crs(4326, 2958, always_xy=True)
    to_ll = Transformer.from_crs(2958, 4326, always_xy=True)

    def to_game(e, n):
        lon, lat = to_ll.transform(e, n)
        return (np.asarray(lon) - LON0) * kx, (np.asarray(lat) - LAT0) * 110540.0
    W = json.loads((ROOT / "web" / "world" / "world.json").read_text())
    by_tile = {}
    for b in W["buildings"]:
        r, pts, X, Y = b["r"], [], 0, 0
        for i in range(0, len(r), 2):
            X += r[i]; Y += r[i + 1]
            pts.append((X / 10, Y / 10))
        P = np.array(pts)
        a = cx = cy = 0.0
        for (x1, y1), (x2, y2) in zip(P, np.roll(P, -1, axis=0)):
            c = x1 * y2 - x2 * y1
            a += c; cx += (x1 + x2) * c; cy += (y1 + y2) * c
        if abs(a) < 1e-9:
            continue
        cx, cy = cx / (3 * a), cy / (3 * a)
        e, n = to_utm.transform(LON0 + P[:, 0] / kx, LAT0 + P[:, 1] / 110540.0)
        ring_u = np.column_stack([e, n])
        k = (int(np.mean(e) // 1000), int(np.mean(n) // 1000))
        by_tile.setdefault(k, []).append((b["id"], ring_u, cx, cy))
    OUT.mkdir(parents=True, exist_ok=True)
    tiles = sorted(by_tile)
    if only:
        tiles = [t for t in tiles if f"{t[0]}_{t[1]}" in only]
    t0 = time.time()
    total = 0
    for i, (ke, kn) in enumerate(tiles):
        f = OUT / f"{ke}_{kn}.json"
        if f.exists() and not only:
            continue
        res = process_tile(ke, kn, by_tile[(ke, kn)], to_game)
        f.write_text(json.dumps(res, separators=(",", ":")))
        total += len(res)
        print(f"[{i + 1}/{len(tiles)}] E{ke} N{kn}: {len(res)} of {len(by_tile[(ke, kn)])} buildings with a lidar roof "
              f"({time.time() - t0:.0f} s)", flush=True)
    print(f"done: {total} roofs in this run")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
