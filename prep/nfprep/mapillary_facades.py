"""Facade photos for the 3D city from Mapillary 360-degree street photos (Mapillary contributors, CC BY-SA 4.0).

For a wall of a building, every 360 photo taken 8-45 m in front of it is a candidate. Mapillary gives each photo
its computed position and orientation (structure from motion). A world point X maps into the camera as
p = R (X - C), R from the photo's rotation vector, C its position in local metres east/north/up; on the 360
(equirectangular) image, longitude atan2(p.x, p.z) and latitude atan2(-p.y, |p.xz|) give the pixel. The wall is
sampled on a grid (metres along it, metres up from the ground, the ground taken 2.2 m below the camera, the height
of a camera on a car roof) and written as a straight-on picture of the wall: data/photos/mapillary/<building>_w<k>.jpg,
listed in data/building_photos.json for nfprep.facades, which puts it on the wall in the game with the credit.

The best photo for a wall: square on to it, close (about 15-25 m), recent, not in winter. Walls longer than the
photo sees well are stitched from up to three photos, each column taken from the photo that sees it most squarely.
Things between the camera and the wall (cars, poles, trees) end up painted on the wall: check each result by eye.

Ordinary (perspective) photos are used too: Mapillary gives each its lens (focal length and two radial distortion
terms, OpenSfM's model: x = q.x/q.z, y = q.y/q.z, scaled by 1 + k1 r^2 + k2 r^4 and by the focal length times the
image's longer side). A photo counts only if it faces the wall and no other building stands between it and the
wall (footprints, checked at a quarter, half and three quarters along the wall).

Run from prep/: python3 -m nfprep.mapillary_facades find <bbox>     (walls with photos in front)
               python3 -m nfprep.mapillary_facades block <bbox>    (every storefront wall in the box)
               python3 -m nfprep.mapillary_facades <building id>:<wall> [...]
"""
from __future__ import annotations

import io
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "build" / "mapillary"
PHOTOS = ROOT / "data" / "photos"
LIST = ROOT / "data" / "building_photos.json"
UA = {"User-Agent": "nfsim-prep/0.1"}
CAM_H = 2.2           # metres: a 360 camera above the ground (car roof)
CAM_H_PHONE = 1.5     # metres: a phone held by someone walking
PX_PER_M = 40
MIN_COVER = 0.7       # share of a wall the photos must see for it to be used (the rest is filled softly)
MAX_OUT = 45          # metres in front of the wall a photo may be (80 for walls set back behind parking)


def _get(url):
    return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120))


def _bytes(url):
    for a in range(3):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=180).read()
        except Exception:
            if a == 2:
                raise
            time.sleep(3)


def frame():
    from nfprep.world3d import LAT0, LON0
    kx = 111320.0 * math.cos(math.radians(LAT0))
    return (lambda lat, lon: ((lon - LON0) * kx, (lat - LAT0) * 110540.0)), kx


_W = {}


def world():
    if not _W:
        _W["w"] = json.loads((ROOT / "web" / "world" / "world.json").read_text())
        _W["by_id"] = {x["id"]: x for x in _W["w"]["buildings"]}
    return _W


def ring_of(b):
    r, pts, X, Y = b["r"], [], 0, 0
    for i in range(0, len(r), 2):
        X += r[i]; Y += r[i + 1]
        pts.append((X / 10, Y / 10))
    return pts


def blocker(bid):
    """blocked(C): True when other buildings stand between a camera at C and the wall (2 of 3 sight lines)."""
    from shapely.geometry import LineString, Polygon
    from shapely.strtree import STRtree
    if "tree" not in _W:
        ids, polys = [], []
        for x in world()["w"]["buildings"]:
            pts = ring_of(x)
            if len(pts) >= 3:
                q = Polygon(pts).buffer(0)
                if not q.is_empty:
                    ids.append(x["id"]); polys.append(q)
        _W["tree"], _W["ids"], _W["polys"] = STRtree(polys), ids, polys

    def make(A, B, n_out):
        targets = [A + (B - A) * t + n_out * 0.3 for t in (0.25, 0.5, 0.75)]

        def blocked(C):
            hits = 0
            for T in targets:
                line = LineString([tuple(C), tuple(T)])
                for i in _W["tree"].query(line):
                    if _W["ids"][i] != bid and _W["polys"][i].intersects(line):
                        hits += 1
                        break
            return hits >= 2
        return blocked
    return make


def wall_of(bid: str, k: int):
    W = world()["w"]
    b = world()["by_id"][bid]
    r, pts, X, Y = b["r"], [], 0, 0
    for i in range(0, len(r), 2):
        X += r[i]; Y += r[i + 1]
        pts.append((X / 10, Y / 10))
    A, B = np.array(pts[k]), np.array(pts[(k + 1) % len(pts)])
    specs = {s["building"]: s for s in json.loads((ROOT / "data" / "building_specs.json").read_text())["buildings"]}
    h = specs.get(bid, {}).get("eave_m") or (b.get("lr") or {}).get("h") or b["h"]
    return A, B, float(h), b


def candidates(A, B, n_out, blocked=None):
    """360 photos in front of the wall, with their computed pose."""
    to_xy, _ = frame()
    from nfprep.world3d import LAT0, LON0
    mid = (A + B) / 2
    L = np.linalg.norm(B - A)
    pad = (L / 2 + 45) / 110540.0
    lat_c, lon_c = LAT0 + mid[1] / 110540.0, LON0 + mid[0] / (111320.0 * math.cos(math.radians(LAT0)))
    padx = pad / math.cos(math.radians(LAT0))
    F = "id,is_pano,camera_type,camera_parameters,captured_at,computed_geometry,computed_rotation,computed_compass_angle,thumb_original_url,thumb_2048_url,width,height"
    d = _get(f"https://graph.mapillary.com/images?fields={F}&bbox={lon_c - padx},{lat_c - pad},{lon_c + padx},{lat_c + pad}&limit=2000")["data"]
    out = []
    u = (B - A) / L
    for p in d:
        if not p.get("computed_geometry") or not p.get("computed_rotation"):
            continue
        pano = bool(p.get("is_pano"))
        if not pano and (p.get("camera_type") != "perspective" or not p.get("camera_parameters")):
            continue
        lon, lat = p["computed_geometry"]["coordinates"]
        C = np.array(to_xy(lat, lon))
        rel = C - A
        along, out_d = float(rel @ u), float(rel @ n_out)
        if not (8 if pano else 4) <= out_d <= MAX_OUT or not -15 <= along <= L + 15:
            continue
        if not pano:
            from scipy.spatial.transform import Rotation
            fwd = Rotation.from_rotvec(p["computed_rotation"]).as_matrix().T @ np.array([0, 0, 1.0])
            if float(fwd[:2] @ -n_out) < 0.35:                     # not looking at the wall
                continue
        if blocked is not None and blocked(C):
            continue
        month = int(time.strftime("%m", time.gmtime(p["captured_at"] / 1000)))
        score = abs(out_d - min(20, MAX_OUT)) / 10 + abs(along - L / 2) / max(L, 1) + (1.0 if month in (12, 1, 2, 3) else 0) \
            - (p["captured_at"] / 1000 - 1.6e9) / (3.15e7 * 4)           # newer is better
        out.append((score, C, p))
    out.sort(key=lambda t: t[0])
    return out


def project(A, B, h, C, p, W_, H_, ppm):
    """Where each point of the wall grid falls in photo p (pixels), and how well the photo sees it (higher is
    better; -inf where it does not: outside the frame, behind the camera, or at under 20 degrees to the wall)."""
    from scipy.spatial.transform import Rotation
    L = float(np.linalg.norm(B - A))
    u = (B - A) / L
    Wp, Hp = max(4, int(L * ppm)), max(4, int(h * ppm))
    S, Z = np.meshgrid((np.arange(Wp) + 0.5) / ppm, h - (np.arange(Hp) + 0.5) / ppm)
    X, Y = A[0] + u[0] * S, A[1] + u[1] * S
    R = Rotation.from_rotvec(p["computed_rotation"]).as_matrix()
    pano = bool(p.get("is_pano"))
    d = np.stack([X - C[0], Y - C[1], Z - (CAM_H if pano else CAM_H_PHONE)], axis=-1)   # ground under the camera at 0
    q = d @ R.T
    if pano:
        lon = np.arctan2(q[..., 0], q[..., 2])
        lat = np.arctan2(-q[..., 1], np.hypot(q[..., 0], q[..., 2]))
        px, py = (0.5 + lon / (2 * np.pi)) * W_, (0.5 - lat / np.pi) * H_
        seen = np.ones(S.shape, bool)
    else:
        f, k1, k2 = (list(p["camera_parameters"]) + [0, 0])[:3]
        zc = np.maximum(q[..., 2], 1e-6)
        xn, yn = q[..., 0] / zc, q[..., 1] / zc
        r2 = xn * xn + yn * yn
        dd = 1 + k1 * r2 + k2 * r2 * r2
        fpx = f * max(W_, H_)
        px, py = W_ / 2 + fpx * dd * xn, H_ / 2 + fpx * dd * yn
        seen = (q[..., 2] > 0.5) & (px >= 2) & (px < W_ - 2) & (py >= 2) & (py < H_ - 2) & (r2 < 1.2)
    dist = np.linalg.norm(d, axis=-1)
    horiz = np.stack([X - C[0], Y - C[1]], axis=-1)
    cosv = np.abs(horiz @ np.array([-u[1], u[0]])) / np.maximum(np.linalg.norm(horiz, axis=-1), 1e-6)
    seen &= cosv > 0.34                                     # seen at over 20 degrees: flatter views smear
    return px, py, np.where(seen, cosv - dist / 60, -np.inf)


def render(A, B, h, cams, ppm=PX_PER_M):
    """The wall as seen straight on: columns along A->B, rows from the top (h) down to the ground. Returns the
    picture, the photos used and the share of the wall some photo sees (gaps are filled softly from around them)."""
    from scipy import ndimage
    from scipy.ndimage import map_coordinates
    from PIL import Image
    best, out, used = None, None, []
    for C, p, img in cams:
        H_, W_ = img.shape[:2]
        px, py, quality = project(A, B, h, C, p, W_, H_, ppm)
        if best is None:
            best = np.full(quality.shape, -np.inf); out = np.zeros(quality.shape + (3,), np.float32)
        take = quality > best
        if take.any():
            for ch in range(3):
                out[..., ch][take] = map_coordinates(img[..., ch].astype(np.float32), [py[take], px[take] % W_], order=1, mode="nearest")
            best[take] = quality[take]
            used.append(p["id"])
    ok = np.isfinite(best)
    cover = float(ok.mean())
    if used and cover < 1:
        w0 = ok.astype(np.float32); todo = ~ok
        for sig in (2, 4, 8, 16, 32, 64):
            w = ndimage.gaussian_filter(w0, sig)
            got = todo & (w > 0.2)
            for ch in range(3):
                v = ndimage.gaussian_filter(out[..., ch] * w0, sig) / np.maximum(w, 1e-6)
                out[..., ch][got] = v[got]
            todo &= ~got
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)), used, cover


def build(bid: str, k: int, max_photos: int = 3) -> dict | None:
    from PIL import Image
    A, B, h, b = wall_of(bid, k)
    L = float(np.linalg.norm(B - A))
    u = (B - A) / L
    n_out = np.array([u[1], -u[0]])
    c = np.array(ring_of(b)).mean(0)
    if float(((A + B) / 2 - c) @ n_out) < 0:                         # City outlines run either way round
        n_out = -n_out
    cands = candidates(A, B, n_out, blocker(bid)(A, B, n_out))
    max_photos = max(max_photos, 8)
    if not cands:
        print(f"{bid} wall {k}: no photo in front of it")
        return None
    # photos one at a time, each the one that sees most of the wall not yet seen (from the best 40)
    grid = []
    for sc, C, p in cands[:40]:
        W0, H0 = p.get("width") or 2048, p.get("height") or 1536
        q = project(A, B, h, C, p, W0, H0, 4)[2]
        grid.append((sc, C, p, np.isfinite(q)))
    chosen, have = [], None
    for _ in range(max_photos):
        gain = [(int((m & ~have).sum()) if have is not None else int(m.sum()), i) for i, (_, _, _, m) in enumerate(grid)]
        g, i = max(gain) if gain else (0, -1)
        if g < (0.08 * grid[0][3].size if grid else 1):
            break
        chosen.append(grid[i][:3]); have = grid[i][3].copy() if have is None else (have | grid[i][3])
    if not chosen:
        print(f"{bid} wall {k}: photos near it, but none sees it")
        return None
    cams = []
    for _, C, p in chosen:
        f = CACHE / "img" / f"{p['id']}.jpg"
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(_bytes(p["thumb_original_url"] if p.get("is_pano") else (p.get("thumb_2048_url") or p["thumb_original_url"])))
        cams.append((C, p, np.asarray(Image.open(f).convert("RGB"))))
    im, used, cover = render(A, B, h, cams)
    if not used or cover < MIN_COVER:
        print(f"{bid} wall {k}: photos see only {cover:.0%} of it (under {MIN_COVER:.0%}), left drawn")
        return None
    out = PHOTOS / "mapillary" / f"{bid}_w{k}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out, "JPEG", quality=85)
    dates = sorted(time.strftime("%Y-%m-%d", time.gmtime(p["captured_at"] / 1000)) for _, _, p in chosen if p["id"] in used)
    print(f"{bid} wall {k}: {L:.1f} x {h:.1f} m, {cover:.0%} seen, from {len(used)} photo(s) {used} ({', '.join(dates)}) -> {out.relative_to(ROOT)}")
    return {"file": f"mapillary/{bid}_w{k}.jpg", "source": "mapillary", "building": bid, "wall": k,
            "corners": [[0, 0], [1, 0], [1, 1], [0, 1]], "bottom_m": 0, "top_m": h,
            "image_id": ",".join(used), "date": dates[-1] if dates else "",
            "credit": "Street photos: Mapillary contributors, CC BY-SA 4.0 (images " + ", ".join(used) + ")",
            "coverage": round(cover, 2), "status": "to check"}


def find_walls(bbox: str, min_len: float = 10, min_photos: int = 2, max_out: float = 45) -> list:
    """Walls in a bbox 'lon0,lat0,lon1,lat1' with 360 photos 8-45 m in front of them: (photos, building, wall,
    length, distance, names)."""
    to_xy, _ = frame()
    lon0, lat0, lon1, lat1 = map(float, bbox.split(","))
    P, a = [], lon0
    while a < lon1:
        b = min(lon1, a + 0.003)
        for p in _get(f"https://graph.mapillary.com/images?fields=id,is_pano,computed_geometry&bbox={a},{lat0},{b},{lat1}&limit=2000")["data"]:
            if p.get("is_pano") and p.get("computed_geometry"):
                P.append(to_xy(*p["computed_geometry"]["coordinates"][::-1]))
        a = b
    P = np.array(P)
    if not len(P):
        return []
    W = json.loads((ROOT / "web" / "world" / "world.json").read_text())
    rows = []
    for bd in W["buildings"]:
        r, pts, X, Y = bd["r"], [], 0, 0
        for i in range(0, len(r), 2):
            X += r[i]; Y += r[i + 1]
            pts.append((X / 10, Y / 10))
        pts = np.array(pts)
        c = pts.mean(0)
        if not (P[:, 0].min() - 50 < c[0] < P[:, 0].max() + 50 and P[:, 1].min() - 50 < c[1] < P[:, 1].max() + 50):
            continue
        for k in range(len(pts)):
            A, B = pts[k], pts[(k + 1) % len(pts)]
            L = float(np.linalg.norm(B - A))
            if L < min_len:
                continue
            u = (B - A) / L
            rel = P - A
            al, out = rel @ u, rel @ np.array([u[1], -u[0]])
            m = (out >= 8) & (out <= max_out) & (al >= 0) & (al <= L)
            if m.sum() >= min_photos:
                rows.append((int(m.sum()), bd["id"], k, round(L), round(float(np.median(out[m]))),
                             [W["biz"][i]["n"] for i in bd.get("b", [])][:3], bd.get("pa", "")))
    return sorted(rows, key=lambda r: -r[0])


def block_walls(bbox: str, min_len: float = 6.0) -> list:
    """(building, wall) for every wall of a building with a business, inside the box, at least min_len long."""
    to_xy, _ = frame()
    lon0, lat0, lon1, lat1 = map(float, bbox.split(","))
    (x0, y0), (x1, y1) = to_xy(lat0, lon0), to_xy(lat1, lon1)
    out = []
    for b in world()["w"]["buildings"]:
        if not b.get("b"):
            continue
        pts = np.array(ring_of(b))
        c = pts.mean(0)
        if not (x0 <= c[0] <= x1 and y0 <= c[1] <= y1):
            continue
        for k in range(len(pts)):
            if np.linalg.norm(pts[(k + 1) % len(pts)] - pts[k]) >= min_len:
                out.append((b["id"], k))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "block":
        walls = block_walls(sys.argv[2])
        if len(sys.argv) > 3:
            walls = walls[: int(sys.argv[3])]
        print(f"{len(walls)} storefront walls in the box")
        doc = json.loads(LIST.read_text())
        for bid, k in walls:
            try:
                e = build(bid, k)
            except Exception as ex:
                print(f"{bid} wall {k}: failed ({ex})")
                e = None
            if e:
                doc["photos"] = [x for x in doc["photos"] if not (x.get("building") == bid and x.get("wall") == k)] + [e]
        LIST.write_text(json.dumps(doc, indent=1))
        sys.exit()
    if sys.argv[1] == "find":
        for r in find_walls(sys.argv[2])[:40]:
            print(r)
        sys.exit()
    doc = json.loads(LIST.read_text())
    for arg in sys.argv[1:]:
        bid, k = arg.split(":")
        e = build(bid, int(k))
        if e:
            doc["photos"] = [x for x in doc["photos"] if not (x.get("building") == bid and x.get("wall") == int(k))] + [e]
    LIST.write_text(json.dumps(doc, indent=1))
