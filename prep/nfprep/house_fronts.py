"""Front doors and garage doors for houses: INFERRED from where the street and the driveway are.

No source records each house's doors, so this is an inference, kept as such on the building card:
- the front is the outline wall that faces the nearest street (City road centrelines in the game's road data);
- a garage door goes where the 2026 orthophoto (City of Niagara Falls, government data; the game's ground images,
  1 m) shows pavement meeting that wall: a paved, not green, strip 1.5-5 m out from the wall at least 2.4 m wide.
  Its width follows the driveway's: single (2.7 m) or double (4.9 m);
- the front door is on the rest of the front wall, at the middle of the longer part (the middle when no garage).

Houses: buildings with no business in them, 50-450 m2, under 12 m. Out: build/house_fronts.json
{building id: [front edge index, door position 0-100 along the edge, garage centre 0-100 or -1, garage width dm]}.
world_tiles attaches it as "fd"; the game draws the doors (style "house" only).
"""
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "build" / "house_fronts.json"
GROUND = ROOT / "web" / "world" / "ground"
TILE = 1600.0


def undelta(d):
    out, x, y = [], 0, 0
    for i in range(0, len(d), 2):
        x += d[i]; y += d[i + 1]
        out.append((x / 10, y / 10))
    return out


class Ground:
    """The game's 1 m ground images; sample(x, y) in game metres (y north) -> (r, g, b, a) or None."""
    def __init__(self):
        self.cache = {}

    def img(self, ix, iz):
        k = (ix, iz)
        if k not in self.cache:
            f = GROUND / f"{ix}_{iz}.webp"
            if f.exists():
                from PIL import Image
                self.cache[k] = np.asarray(Image.open(f).convert("RGBA")).astype(np.int16)
            else:
                self.cache[k] = None
        return self.cache[k]

    def paved(self, x, y):
        z = -y
        ix, iz = math.floor(x / TILE), math.floor(z / TILE)
        im = self.img(ix, iz)
        if im is None:
            return None
        r_, c_ = int(z - iz * TILE), int(x - ix * TILE)
        if not (0 <= r_ < im.shape[0] and 0 <= c_ < im.shape[1]):
            return None
        r, g, b, a = im[r_, c_]
        if a == 0:
            return None
        exg = (2 * g - r - b) / max(r + g + b, 30)
        return exg < 0.015 and (r + g + b) > 180            # grey and not dark shadow: pavement


def front_of(poly, roads, road_tree):
    """(edge index, outward unit normal, edge length) of the wall facing the nearest street, or None."""
    from shapely.geometry import Point
    from shapely.ops import nearest_points
    c = poly.centroid
    near = [roads[i] for i in road_tree.query(c.buffer(60))]
    if not near:
        return None
    pts = list(poly.exterior.coords)[:-1]
    best, bs = None, 0.0
    for k in range(len(pts)):
        (ax, ay), (bx, by) = pts[k], pts[(k + 1) % len(pts)]
        L = math.hypot(bx - ax, by - ay)
        if L < 4:
            continue
        mx, my = (ax + bx) / 2, (ay + by) / 2
        nx, ny = (by - ay) / L, -(bx - ax) / L
        if (mx - c.x) * nx + (my - c.y) * ny < 0:
            nx, ny = -nx, -ny
        m = Point(mx, my)
        r = min(near, key=lambda g: g.distance(m))
        q = nearest_points(m, r)[1]
        dx, dy = q.x - mx, q.y - my
        d = math.hypot(dx, dy)
        if d < 0.5 or d > 60:
            continue
        facing = (dx * nx + dy * ny) / d
        if facing < 0.6:
            continue
        s = facing * L ** 0.3 / (d + 5)
        if s > bs:
            best, bs = (k, nx, ny, L, (ax, ay), (bx, by)), s
    return best


def main():
    from shapely.geometry import LineString, Polygon
    from shapely.strtree import STRtree
    W = json.loads((ROOT / "web" / "world" / "world.json").read_text())
    roads = []
    for r in W["roads"]:
        p = undelta(r["p"])
        if len(p) >= 2 and not r.get("br"):
            roads.append(LineString(p))
    road_tree = STRtree(roads)
    G = Ground()
    out, n_gar, n_dbl = {}, 0, 0
    for b in W["buildings"]:
        if b.get("b"):
            continue
        ring = undelta(b["r"])
        if len(ring) < 4:
            continue
        poly = Polygon(ring)
        if not poly.is_valid or not 50 <= poly.area <= 450:
            continue
        h = (b.get("lr") or {}).get("h") or b.get("h") or 0
        if h >= 12:
            continue
        f = front_of(poly, roads, road_tree)
        if not f:
            continue
        k, nx, ny, L, (ax, ay), (bx, by) = f
        ux, uy = (bx - ax) / L, (by - ay) / L
        # pavement in front of each half metre of the wall
        ts = np.arange(0.5, L - 0.25, 0.5)
        frac = []
        for t in ts:
            got = [G.paved(ax + ux * t + nx * s, ay + uy * t + ny * s) for s in (1.5, 2.5, 3.5, 4.5)]
            got = [g for g in got if g is not None]
            frac.append(sum(got) / len(got) if got else 0.0)
        frac = np.array(frac)
        garage, gw = -1, 0
        runs, start = [], None
        for i, v in enumerate(list(frac >= 0.75) + [False]):
            if v and start is None:
                start = i
            if not v and start is not None:
                runs.append((start, i - 1)); start = None
        runs = [(a_, b_) for a_, b_ in runs if (b_ - a_ + 1) * 0.5 >= 2.4]
        if runs and L >= 5.5:
            a_, b_ = max(runs, key=lambda r: r[1] - r[0])
            width = (b_ - a_ + 1) * 0.5
            gw = 4.9 if width >= 5.2 else 2.7
            gc = (ts[a_] + ts[b_]) / 2
            gc = min(max(gc, gw / 2 + 0.3), L - gw / 2 - 0.3)
            if L - gw >= 1.8:                               # room left for a door
                garage = gc
                n_gar += 1
                n_dbl += gw > 3
        if garage >= 0:
            left, right = garage - gw / 2, L - (garage + gw / 2)
            door = left / 2 if left >= right else garage + gw / 2 + right / 2
            if max(left, right) < 1.6:
                door = -1
        else:
            door = L / 2
        if door < 0 and garage < 0:
            continue
        out[b["id"]] = [k, int(round(100 * door / L)) if door >= 0 else -1,
                        int(round(100 * garage / L)) if garage >= 0 else -1, int(round(gw * 10))]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, separators=(",", ":")))
    print(f"{len(out)} houses with a front door (inferred), {n_gar} with a garage door ({n_dbl} double) where a driveway meets the front")


if __name__ == "__main__":
    main()
