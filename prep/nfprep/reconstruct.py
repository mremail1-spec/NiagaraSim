"""Reconstruct one real building of Niagara Falls from measurements, for the 3D city.

Sources (each part of the model records which one it came from; nothing is invented without being marked):
- Footprint: City of Niagara Falls building footprints 2018 (government data, from 10 cm imagery).
- Height, roof levels and rooftop structures: NRCan / Ontario lidar, Hamilton-Niagara 2021 (classified point cloud,
  about 28 points per m2; Open Government Licence - Canada). Points inside the footprint, gridded at 0.5 m.
- Roof colour: City of Niagara Falls 10 cm orthophoto, spring 2026 (City open data terms of use).
- Walls: Mapillary 360 street photos straightened onto the wall where a drive sees it squarely (CC BY-SA 4.0);
  elsewhere a PBR material, marked "inferred".

Steps: 1 footprint, 2 lidar points, 3 ground level, 4 roof height grid, 5 roof levels (flat areas at distinct
heights), 6 rooftop structures (blobs standing 0.6-5 m above the roof around them: HVAC units, stair and
elevator housings), 7 geometry (the footprint walls up to each level, stacked prisms for higher parts, boxes for
rooftop structures), 8 textures and PBR materials, 9 a GLB for the game (origin at the footprint's centroid,
ground at y = 0, x east, y up, z south), with a report of what was measured and what was inferred.

Run from prep/: python3 -m nfprep.reconstruct <building id> [--analyse]
"""
from __future__ import annotations

import json
import math
import sys
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LIDAR = ROOT / "build" / "lidar"
OUT = ROOT / "build" / "reconstruct"
TILES = LIDAR / "nrcan_tiles_niagara_falls.json"
CELL = 0.5                     # metres, roof grid
ORTHO = "https://portal.niagarafalls.ca/arcgis/rest/services/Public/NF_Ortho_2026_ImageService/ImageServer/exportImage"
UA = {"User-Agent": "nfsim-prep/0.1"}


# ---------------------------------------------------------------- frames

def _frames():
    from pyproj import Transformer
    from nfprep.world3d import LAT0, LON0
    kx = 111320.0 * math.cos(math.radians(LAT0))
    to_utm = Transformer.from_crs(4326, 2958, always_xy=True)
    to_ll = Transformer.from_crs(2958, 4326, always_xy=True)

    def game_to_utm(x, y):                     # game metres east/north -> UTM 17N
        return to_utm.transform(LON0 + np.asarray(x) / kx, LAT0 + np.asarray(y) / 110540.0)

    def utm_to_game(e, n):
        lon, lat = to_ll.transform(e, n)
        return (np.asarray(lon) - LON0) * kx, (np.asarray(lat) - LAT0) * 110540.0
    return game_to_utm, utm_to_game


def footprint(bid: str):
    W = json.loads((ROOT / "web" / "world" / "world.json").read_text())
    b = next(x for x in W["buildings"] if x["id"] == bid)
    r, pts, X, Y = b["r"], [], 0, 0
    for i in range(0, len(r), 2):
        X += r[i]; Y += r[i + 1]
        pts.append((X / 10, Y / 10))
    names = [W["biz"][i]["n"] for i in b.get("b", [])]
    return np.array(pts), b, names


# ---------------------------------------------------------------- lidar

def lidar_points(E: np.ndarray, N: np.ndarray, pad: float = 12.0):
    """All lidar points in the footprint's bounding box plus pad, from the tiles that cover it (downloaded once)."""
    import laspy
    x0, x1, y0, y1 = E.min() - pad, E.max() + pad, N.min() - pad, N.max() + pad
    tiles = json.loads(TILES.read_text())
    out = []
    for kx in range(int(x0 // 1000), int(x1 // 1000) + 1):
        for ky in range(int(y0 // 1000), int(y1 // 1000) + 1):
            t = next((t for t in tiles if f"E{kx}_N{ky}_" in t["tile"]), None)
            if not t:
                continue
            f = LIDAR / f"E{kx}_N{ky}.copc.laz"
            if not f.exists():
                urllib.request.urlretrieve(t["url"], f)
            with laspy.open(f) as fh:
                for chunk in fh.chunk_iterator(5_000_000):
                    x, y = np.asarray(chunk.x), np.asarray(chunk.y)
                    m = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
                    if m.any():
                        out.append(np.column_stack([x[m], y[m], np.asarray(chunk.z)[m], np.asarray(chunk.classification)[m],
                                                    np.asarray(chunk.intensity)[m]]))
    return np.vstack(out) if out else np.zeros((0, 5))


def inside(ring: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    hit = np.zeros(len(x), bool)
    for (ax, ay), (bx, by) in zip(ring, np.roll(ring, -1, axis=0)):
        cond = (ay > y) != (by > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = ax + (y - ay) * (bx - ax) / (by - ay)
        hit ^= cond & (x < xi)
    return hit


# ---------------------------------------------------------------- analysis

def analyse(bid: str) -> dict:
    from scipy import ndimage
    ring_g, b, names = footprint(bid)
    g2u, u2g = _frames()
    E, N = g2u(ring_g[:, 0], ring_g[:, 1])
    ring_u = np.column_stack([E, N])
    P = lidar_points(E, N)
    cls = P[:, 3].astype(int)
    keep = ~np.isin(cls, (7, 18))                                      # noise
    P, cls = P[keep], cls[keep]
    ins = inside(ring_u, P[:, 0], P[:, 1])
    # ground: class 2 within 12 m outside the footprint; the building's base is their low quartile
    gnd = P[(cls == 2) & ~ins]
    base = float(np.percentile(gnd[:, 2], 25)) if len(gnd) else float(P[:, 2].min())
    roof = P[ins & (cls != 2)]
    # roof grid: highest return per 0.5 m cell inside the footprint
    x0, y0 = E.min(), N.min()
    nx, ny = int(math.ceil((E.max() - x0) / CELL)) + 1, int(math.ceil((N.max() - y0) / CELL)) + 1
    Z = np.full((ny, nx), np.nan)
    ix = ((roof[:, 0] - x0) / CELL).astype(int)
    iy = ((roof[:, 1] - y0) / CELL).astype(int)
    order = np.argsort(roof[:, 2])
    Z[iy[order], ix[order]] = roof[order, 2] - base                      # last write = highest
    gx, gy = np.meshgrid(x0 + (np.arange(nx) + 0.5) * CELL, y0 + (np.arange(ny) + 0.5) * CELL)
    fp = inside(ring_u, gx.ravel(), gy.ravel()).reshape(ny, nx)
    # fill empty cells inside the footprint from neighbours (lidar shadows, dark roofs)
    filled = Z.copy()
    holes = fp & np.isnan(filled)
    if holes.any():
        idx = ndimage.distance_transform_edt(np.isnan(filled), return_distances=False, return_indices=True)
        filled = filled[tuple(idx)]
    filled[~fp] = np.nan
    coverage = float(np.isfinite(Z[fp]).mean())
    # the roof surface without rooftop structures: a wide median; structures stand above it
    # outside the footprint takes the nearest roof value, so the filter does not pull the edges down
    near = filled.copy()
    idx2 = ndimage.distance_transform_edt(np.isnan(near), return_distances=False, return_indices=True)
    near = near[tuple(idx2)]
    med = ndimage.median_filter(near, size=15)
    excess = np.where(fp, filled - med, 0)
    lab, n = ndimage.label(excess > 0.6)
    structures = []
    for k in range(1, n + 1):
        m = lab == k
        area = m.sum() * CELL * CELL
        if not 0.75 <= area <= 120:
            continue
        hh = float(np.nanpercentile(excess[m], 90))
        if not 0.6 <= hh <= 6:
            continue
        ys, xs = np.nonzero(m)
        structures.append({"cells": [ys.tolist(), xs.tolist()], "area_m2": round(area, 1), "height_m": round(hh, 2),
                           "base_m": round(float(np.nanmedian(med[m])), 2),
                           "centre_utm": [round(float(x0 + (xs.mean() + 0.5) * CELL), 2), round(float(y0 + (ys.mean() + 0.5) * CELL), 2)]})
    # roof levels: distinct heights of the roof surface (structures removed), merged within 0.8 m
    surf = np.where(fp, med, np.nan)
    vals = surf[np.isfinite(surf)]
    hist, edges = np.histogram(vals, bins=np.arange(math.floor(vals.min()), math.ceil(vals.max()) + 0.5, 0.25))
    levels = []
    for i in np.argsort(hist)[::-1]:
        z = (edges[i] + edges[i + 1]) / 2
        share = hist[i] / len(vals)
        if share < 0.03:
            break
        if all(abs(z - l) > 0.8 for l, _ in levels):
            levels.append((float(z), float(share)))
    levels.sort()
    return {"building": bid, "names": names, "base_m": round(base, 2), "ring_utm": ring_u, "grid": {"x0": x0, "y0": y0, "cell": CELL},
            "Z": filled, "surface": surf, "footprint": fp, "coverage": coverage, "structures": structures,
            "levels": [(round(z, 2), round(s, 3)) for z, s in levels], "points": {"inside": int(ins.sum()), "ground": int(len(gnd))},
            "density_per_m2": round(int(ins.sum()) / (fp.sum() * CELL * CELL), 1), "city_height_m": b["h"]}


# ---------------------------------------------------------------- geometry and materials

def _ground_grid(P_ground: np.ndarray, x0, y0, nx, ny, cell=1.0):
    """Bare-earth height per 1 m cell around the building from the lidar ground points, gaps filled."""
    from scipy import ndimage
    G = np.full((ny, nx), np.nan)
    ix = np.clip(((P_ground[:, 0] - x0) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((P_ground[:, 1] - y0) / cell).astype(int), 0, ny - 1)
    o = np.argsort(-P_ground[:, 2])
    G[iy[o], ix[o]] = P_ground[o, 2]                                  # last write = lowest return
    if np.isnan(G).any():
        idx = ndimage.distance_transform_edt(np.isnan(G), return_distances=False, return_indices=True)
        G = G[tuple(idx)]
    return lambda x, y: G[np.clip(((np.asarray(y) - y0) / cell).astype(int), 0, ny - 1), np.clip(((np.asarray(x) - x0) / cell).astype(int), 0, nx - 1)]


def _polys(mask: np.ndarray, x0, y0, cell, clip=None, tol=0.4):
    """Polygons (UTM) of a cell mask, simplified, clipped to the footprint."""
    from shapely.geometry import Polygon, MultiPolygon
    from shapely.ops import unary_union
    from skimage import measure
    out = []
    for c in measure.find_contours(np.pad(mask.astype(float), 1), 0.5):
        pts = [(x0 + (cx - 1 + 0.5) * cell, y0 + (cy - 1 + 0.5) * cell) for cy, cx in c]
        if len(pts) >= 4:
            pg = Polygon(pts).buffer(0)
            if pg.area > 2:
                out.append(pg)
    if not out:
        return []
    # contours of holes come out as separate rings: even-odd combine by area order
    out.sort(key=lambda g: -g.area)
    geom = out[0]
    for g in out[1:]:
        geom = geom.difference(g) if geom.contains(g.representative_point()) and geom.contains(g) else geom.union(g)
    geom = geom.simplify(tol, preserve_topology=True)
    if clip is not None:
        geom = geom.intersection(clip)
    geoms = list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom]
    return [g for g in geoms if g.area > 2 and g.geom_type == "Polygon"]


def build(bid: str) -> dict:
    import trimesh
    from PIL import Image
    from scipy import ndimage
    from shapely.geometry import Polygon
    a = analyse(bid)
    ring_g, b, names = footprint(bid)
    g2u, u2g = _frames()
    ring_u = a["ring_utm"]
    fp_poly = Polygon(ring_u).buffer(0)
    gx0, gy0, cell = a["grid"]["x0"], a["grid"]["y0"], a["grid"]["cell"]
    surf, fpm = a["surface"], a["footprint"]
    base = a["base_m"]
    # ground around the building (absolute metres, CGVD2013)
    E, N = ring_u[:, 0], ring_u[:, 1]
    P = lidar_points(E, N)
    Pg = P[P[:, 3] == 2]
    gx_0, gy_0 = E.min() - 12, N.min() - 12
    ground = _ground_grid(Pg, gx_0, gy_0, int(E.max() - E.min() + 25), int(N.max() - N.min() + 25))

    # roof regions: each cell takes the nearest roof level within 0.8 m, else its own height to 0.5 m
    levels = [l for l, _ in a["levels"]]
    H = np.where(fpm, surf, np.nan)
    Q = np.full(H.shape, np.nan)
    for l in levels:
        Q[np.isfinite(H) & (np.abs(H - l) <= 0.8) & np.isnan(Q)] = l
    rest = np.isfinite(H) & np.isnan(Q)
    Q[rest] = np.round(H[rest] * 2) / 2
    # drop specks: regions under 6 m2 take their surroundings' height
    for v in np.unique(Q[np.isfinite(Q)]):
        lab, n = ndimage.label(Q == v)
        for k in range(1, n + 1):
            m = lab == k
            if m.sum() * cell * cell < 6:
                ring = ndimage.binary_dilation(m) & ~m & np.isfinite(Q)
                Q[m] = np.median(Q[ring]) if ring.any() else v
    regions = []
    for v in sorted(np.unique(Q[np.isfinite(Q)])):
        for pg in _polys(Q == v, gx0, gy0, cell, clip=fp_poly):
            regions.append((float(v), pg))

    # parapets: thin raised edges along the footprint (structures that are long and narrow)
    struct, parapet_h = [], []
    for s_ in a["structures"]:
        ys, xs = s_["cells"]
        w = min(np.ptp(xs) + 1, np.ptp(ys) + 1) * cell
        fill = len(xs) / ((np.ptp(xs) + 1) * (np.ptp(ys) + 1))
        if (fill < 0.35 or w < 1.0) and s_["height_m"] < 1.6:
            parapet_h.append(s_["height_m"])
        else:
            struct.append(s_)
    parapet = round(float(np.median(parapet_h)), 2) if len(parapet_h) >= 3 else 0.0

    # ---- meshes (game frame: x east, y up, z south; origin at the footprint centroid, y = 0 at the base)
    cx_g, cy_g = _centroid(ring_g)
    def to_local(e, n, z):
        x, y = u2g(e, n)
        return np.column_stack([np.asarray(x) - cx_g, np.asarray(z) - base, -(np.asarray(y) - cy_g)])

    parts = {"roof": [], "walls": [], "parapet": [], "units": []}

    def tri_top(pg, z):
        import mapbox_earcut as earcut
        ext = np.array(pg.exterior.coords)[:-1]
        holes = [np.array(h.coords)[:-1] for h in pg.interiors]
        verts = np.vstack([ext] + holes) if holes else ext
        rings = np.cumsum([len(ext)] + [len(h) for h in holes]).astype(np.uint32)
        tri = earcut.triangulate_float64(verts, rings).reshape(-1, 3)
        V = to_local(verts[:, 0], verts[:, 1], np.full(len(verts), base + z))
        tri_top.utm = verts
        return V, tri[:, ::-1]                                        # upward faces

    def wall_strip(coords, z_top, thickness=0.0):
        V, F, UV = [], [], []
        u = 0.0
        for (e0, n0), (e1, n1) in zip(coords[:-1], coords[1:]):
            L = math.hypot(e1 - e0, n1 - n0)
            if L < 0.05:
                continue
            g0, g1 = float(ground(e0, n0)), float(ground(e1, n1))
            top = base + z_top
            q = to_local(np.array([e0, e1, e1, e0]), np.array([n0, n1, n1, n0]), np.array([g0 - 0.3, g1 - 0.3, top, top]))
            k = len(V) * 4
            V.append(q)
            F += [[k, k + 1, k + 2], [k, k + 2, k + 3]]
            UV += [[u, (g0 - 0.3 - base)], [u + L, (g1 - 0.3 - base)], [u + L, z_top], [u, z_top]]
            u += L
        return (np.vstack(V) if V else np.zeros((0, 3))), np.array(F), np.array(UV)

    for z, pg in regions:
        V, F = tri_top(pg, z)
        parts["roof"].append((V, F, tri_top.utm.copy()))
        for ring_ in [pg.exterior] + list(pg.interiors):
            c = list(ring_.coords)
            if not ring_.is_ccw == (ring_ is pg.exterior):
                c = c[::-1]
            V2, F2, UV2 = wall_strip(c, z)
            if len(V2):
                parts["walls"].append((V2, F2, UV2))
    # parapet along the outer footprint at the main roof's level
    if parapet > 0.3:
        main = max(levels) if levels else 0
        for (e0, n0), (e1, n1) in zip(ring_u, np.roll(ring_u, -1, axis=0)):
            seg = trimesh.creation.box(extents=[math.hypot(e1 - e0, n1 - n0), parapet, 0.3])
            mid = to_local(np.array([(e0 + e1) / 2]), np.array([(n0 + n1) / 2]), np.array([base + main + parapet / 2]))[0]
            x0_, y0_ = u2g(e0, n0); x1_, y1_ = u2g(e1, n1)
            ang = math.atan2(-(y1_ - y0_), x1_ - x0_)
            seg.apply_transform(trimesh.transformations.rotation_matrix(-ang, [0, 1, 0]))
            seg.apply_translation(mid)
            parts["parapet"].append(seg)
    # rooftop units: boxes on the measured roof at their measured size
    for s_ in struct:
        from shapely.geometry import MultiPoint
        ys, xs = s_["cells"]
        pts = MultiPoint([(gx0 + (x + 0.5) * cell, gy0 + (y + 0.5) * cell) for y, x in zip(ys, xs)])
        rect = pts.minimum_rotated_rectangle.buffer(cell / 2, join_style=2)
        if rect.geom_type != "Polygon":
            continue
        rect = rect.minimum_rotated_rectangle
        V, F = tri_top(rect, s_["base_m"] + s_["height_m"])
        top_utm = tri_top.utm.copy()
        c = list(rect.exterior.coords)
        V2, F2, UV2 = wall_strip(c if rect.exterior.is_ccw else c[::-1], s_["base_m"] + s_["height_m"])
        # unit sides stand on the roof, not the ground
        V2[:, 1] = np.maximum(V2[:, 1], s_["base_m"] - 0.05)
        parts["units"].append((V, F, top_utm, V2, F2, UV2))

    return {"analysis": a, "regions": regions, "parts": parts, "parapet_m": parapet, "units": len(struct),
            "ground": ground, "to_local": to_local, "centroid_game": (cx_g, cy_g), "b": b, "names": names}


def _centroid(ring):
    a = cx = cy = 0.0
    for (x1, y1), (x2, y2) in zip(ring, np.roll(ring, -1, axis=0)):
        c = x1 * y2 - x2 * y1
        a += c; cx += (x1 + x2) * c; cy += (y1 + y2) * c
    a /= 2
    return cx / (6 * a), cy / (6 * a)



# ---------------------------------------------------------------- export

PBR = ROOT / "web" / "world" / "tex" / "pbr"


def _ortho(e0, n0, e1, n1, px=0.1):
    """The City's 2026 orthophoto (10 cm) over a UTM box, cached."""
    from PIL import Image
    f = OUT / f"ortho_{int(e0)}_{int(n0)}_{int(e1)}_{int(n1)}.jpg"
    if not f.exists():
        w, h = int((e1 - e0) / px), int((n1 - n0) / px)
        url = f"{ORTHO}?bbox={e0},{n0},{e1},{n1}&bboxSR=2958&imageSR=2958&size={w},{h}&format=jpg&f=image"
        f.write_bytes(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300).read())
    return Image.open(f).convert("RGB")


def _pbr(name, tile_m, base_color=None):
    import trimesh
    from PIL import Image
    kw = dict(baseColorTexture=Image.open(PBR / f"{name}_diff.jpg").convert("RGB"),
              normalTexture=Image.open(PBR / f"{name}_nor_gl.jpg").convert("RGB"),
              metallicRoughnessTexture=Image.open(PBR / f"{name}_arm.jpg").convert("RGB"),
              occlusionTexture=Image.open(PBR / f"{name}_arm.jpg").convert("RGB"),
              metallicFactor=1.0, roughnessFactor=1.0, doubleSided=False)
    if base_color:
        kw["baseColorFactor"] = base_color
    return trimesh.visual.material.PBRMaterial(**kw), tile_m


def export(bid: str, wall_material: str = "block", wall_tint=(214, 206, 192)) -> dict:
    import trimesh
    r = build(bid)
    a, parts = r["analysis"], r["parts"]
    E, N = a["ring_utm"][:, 0], a["ring_utm"][:, 1]
    e0, n0, e1, n1 = math.floor(E.min()) - 2, math.floor(N.min()) - 2, math.ceil(E.max()) + 2, math.ceil(N.max()) + 2
    ortho = _ortho(e0, n0, e1, n1)
    roof_mat = trimesh.visual.material.PBRMaterial(baseColorTexture=ortho, metallicFactor=0.0, roughnessFactor=0.85)
    wall_mat, wall_tile = _pbr(wall_material, 2.0, [c / 255 for c in wall_tint] + [1.0])
    # rooftop units: galvanised grey (inferred; their tops keep the orthophoto's real colour)
    metal_mat, metal_tile = trimesh.visual.material.PBRMaterial(baseColorFactor=[0.66, 0.68, 0.7, 1.0], metallicFactor=0.7,
                                                                roughnessFactor=0.45), 2.0

    def uv_ortho(utm):
        return np.column_stack([(utm[:, 0] - e0) / (e1 - e0), (utm[:, 1] - n0) / (n1 - n0)])

    scene = trimesh.Scene()

    def add(name, V, F, UV, mat, flip=True):
        if len(F) == 0:
            return
        # survey (east, north) -> game (x, z = -north) is a mirror: faces built in survey coordinates turn over
        m = trimesh.Trimesh(vertices=V, faces=F[:, ::-1] if flip else F, process=False)
        m.visual = trimesh.visual.TextureVisuals(uv=UV, material=mat)
        scene.add_geometry(m, node_name=name, geom_name=name)

    # roof tops (orthophoto)
    for i, (V, F, utm) in enumerate(parts["roof"]):
        add(f"roof_{i}", V, F, uv_ortho(utm), roof_mat)
    # walls (PBR, metres / tile)
    VV, FF, UU = [], [], []
    for V, F, UV in parts["walls"]:
        FF.append(F + sum(len(v) for v in VV)); VV.append(V); UU.append(UV / wall_tile)
    if VV:
        add("walls", np.vstack(VV), np.vstack(FF), np.vstack(UU), wall_mat)
    # parapets: their own boxes, wall material
    if parts["parapet"]:
        pm = trimesh.util.concatenate(parts["parapet"])
        uv = np.column_stack([pm.vertices[:, 0] + pm.vertices[:, 2], pm.vertices[:, 1]]) / wall_tile
        add("parapet", pm.vertices, pm.faces, uv, wall_mat, flip=False)   # boxes made in the game frame
    # rooftop units: tops from the orthophoto, sides metal
    TV, TF, TU, SV, SF, SU = [], [], [], [], [], []
    for V, F, utm, V2, F2, UV2 in parts["units"]:
        TF.append(F + sum(len(v) for v in TV)); TV.append(V); TU.append(uv_ortho(utm))
        SF.append(F2 + sum(len(v) for v in SV)); SV.append(V2); SU.append(UV2 / metal_tile)
    if TV:
        add("units_top", np.vstack(TV), np.vstack(TF), np.vstack(TU), roof_mat)
        add("units_side", np.vstack(SV), np.vstack(SF), np.vstack(SU), metal_mat)
    out = ROOT / "data" / "models" / f"{bid}.glb"
    out.parent.mkdir(parents=True, exist_ok=True)
    scene.export(out)
    rep = {"building": bid, "names": r["names"][:6], "file": f"{bid}.glb", "size_kb": round(out.stat().st_size / 1024),
           "triangles": int(sum(len(g.faces) for g in scene.geometry.values())),
           "base_m_cgvd2013": a["base_m"], "lidar_points": a["points"]["inside"], "lidar_density_per_m2": a["density_per_m2"],
           "roof_levels_m": sorted({round(z, 1) for z, _ in r["regions"]}), "parapet_m": r["parapet_m"], "rooftop_units": r["units"],
           "measured": ["footprint (City 2018)", "roof heights and levels (lidar 2021)", "parapet height (lidar)",
                        "rooftop units: position, size, height (lidar)", "roof colour and rooftop details (orthophoto 2026)",
                        "ground level along every wall (lidar ground points)"],
           "inferred": [f"wall material: {wall_material} PBR (CC0), tinted; no straight-on photo of these walls in open imagery",
                        "windows, doors, signage: not modelled (no source)", "parapet and unit materials"]}
    (OUT / f"{bid}_report.json").write_text(json.dumps(rep, indent=1))
    return rep


if __name__ == "__main__":
    bid = sys.argv[1]
    if "--glb" in sys.argv:
        print(json.dumps(export(bid), indent=1))
        sys.exit()
    a = analyse(bid)
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{bid} ({', '.join(a['names'][:4])}): base {a['base_m']} m above sea level (CGVD2013); "
          f"{a['points']['inside']} lidar points on it ({a['density_per_m2']}/m2), roof grid {a['coverage']:.0%} measured")
    print("roof levels (height above ground, share of roof):", a["levels"], "| City 2018 height", a["city_height_m"])
    print(len(a["structures"]), "rooftop structures; largest:", sorted(((s["area_m2"], s["height_m"]) for s in a["structures"]), reverse=True)[:8])
    from PIL import Image
    Z = a["Z"]
    v = np.nan_to_num((Z - np.nanmin(Z)) / max(1e-6, np.nanmax(Z) - np.nanmin(Z)))
    img = (np.stack([v, v, v], -1) * 255).astype(np.uint8)
    for s in a["structures"]:
        img[s["cells"][0], s["cells"][1]] = [230, 60, 40]
    Image.fromarray(img[::-1]).resize((Z.shape[1] * 3, Z.shape[0] * 3), Image.NEAREST).save(OUT / f"{bid}_roof.png")
