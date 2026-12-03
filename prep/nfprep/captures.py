"""Walls the owner captured with the Wall Capture page (web/capture), into the 3D city.

Each capture holds the phone's position (GPS, with its accuracy), the compass direction it faced (true north), the
lens (35 mm equivalent focal length), the four corners of the wall tapped on the photo, and a 1600 px copy of the
photo. The wall it shows is found by casting a ray from the camera through the middle of the tapped corners:
the first wall of a building it meets within 80 m, facing the camera, is the one (walls under 3 m are skipped).
Near buildings a phone's GPS can be 30 m off and its compass may give the way the wall faces rather than the way
the camera looked, so the sign comes first: Gemini reads the sign text off the straightened wall, it is matched to
a business in the model within 150 m, and the wall nearest that business lining up with the compass is chosen.
The ray is the fallback for walls without a readable sign (marked low confidence).
Where the photo has no location, an address typed on the page is matched to the City's lot address instead.

The match goes into data/building_photos.json with the photo (data/photos/owner/captures/<id>.jpg) and the corner
fractions, so nfprep.facades straightens it onto that wall like any other owner photo. A GPS fix can be 5-15 m
off, so each match is listed for a look ("to check"), with how far and at what angle the wall was.

Before running: save the page's rows with ArtifactData list (out_dir build/captures) and each photo_asset with
Artifact read (out_dir build/captures/assets). This script names any photo still missing.
Run from prep/: python3 -m nfprep.captures
"""
import json
import math
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IN = ROOT / "build" / "captures"
LIST = ROOT / "data" / "building_photos.json"
PHOTOS = ROOT / "data" / "photos" / "owner" / "captures"


def undelta(d):
    out, x, y = [], 0, 0
    for i in range(0, len(d), 2):
        x += d[i]; y += d[i + 1]
        out.append((x / 10, y / 10))
    return out


def hfov(rec):
    """Horizontal field of view (radians) from the 35 mm equivalent focal length and the photo's orientation."""
    f = rec.get("focal_35mm") or 26
    side = 36.0 if rec["image_w"] >= rec["image_h"] else 24.0        # the frame's horizontal side, in 35 mm terms
    return 2 * math.atan(side / 2 / f)


def ray_hit(C, d, buildings, max_d=80.0):
    """First wall (building, edge, distance, cos of the view angle) a ray from C along d meets, facing back at C."""
    best = None
    for b in buildings:
        ring = b["ring"]
        cx = sum(p[0] for p in ring) / len(ring); cy = sum(p[1] for p in ring) / len(ring)
        if math.hypot(cx - C[0], cy - C[1]) > max_d + 150:
            continue
        for k in range(len(ring)):
            (ax, ay), (bx, by) = ring[k], ring[(k + 1) % len(ring)]
            ex, ey = bx - ax, by - ay
            L = math.hypot(ex, ey)
            if L < 3:
                continue
            den = d[0] * ey - d[1] * ex
            if abs(den) < 1e-9:
                continue
            t = ((ax - C[0]) * ey - (ay - C[1]) * ex) / den           # along the ray
            s = ((ax - C[0]) * d[1] - (ay - C[1]) * d[0]) / den       # along the wall, 0..1
            if not (1.0 < t < max_d and -0.02 <= s <= 1.02):
                continue
            nx, ny = ey / L, -ex / L                                   # a normal; make it point away from the building
            mx, my = (ax + bx) / 2, (ay + by) / 2
            if (mx - cx) * nx + (my - cy) * ny < 0:
                nx, ny = -nx, -ny
            facing = -(d[0] * nx + d[1] * ny)                          # > 0: the wall faces the camera
            if facing <= 0.15:
                continue
            if best is None or t < best[2]:
                best = (b, k, t, facing)
    return best


def straighten(photo: Path, rec: dict):
    """The tapped wall from the 1600 px photo copy, straightened (as nfprep.facades does)."""
    from PIL import Image
    from nfprep.facades import homography
    img = Image.open(photo).convert("RGB")
    q = [(x / rec["image_w"] * img.width, y / rec["image_h"] * img.height) for x, y in rec["corners_px"]]
    d = lambda a, b: math.hypot(a[0] - b[0], a[1] - b[1])
    w, h = (d(q[0], q[1]) + d(q[3], q[2])) / 2, (d(q[0], q[3]) + d(q[1], q[2])) / 2
    k = min(1.0, 1024 / max(w, h)); W, H = max(16, round(w * k)), max(16, round(h * k))
    a, b_, c, d_, e, f, g, hh = homography(q)
    return img.transform((W, H), Image.Transform.PERSPECTIVE, (a / W, b_ / H, c, d_ / W, e / H, f, g / W, hh / H), Image.Resampling.BICUBIC)


def read_signs(im) -> list:
    """Sign text on the wall, read by Gemini (counted with the facade checks in build/gemini_usage.json)."""
    import base64, io, urllib.request
    from nfprep.facade_check import URL, usage, LIMIT
    if usage() >= LIMIT:
        return []
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=85)
    body = {"contents": [{"parts": [{"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(buf.getvalue()).decode()}},
                                    {"text": "List the text of the business signs on this building wall, as written, largest first. Only text on the building."}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0,
                                 "responseSchema": {"type": "OBJECT", "properties": {"signs": {"type": "ARRAY", "items": {"type": "STRING"}}}}}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "User-Agent": "nfsim-prep/0.1"})
    r = json.load(urllib.request.urlopen(req, timeout=120))
    usage(1)
    return json.loads(r["candidates"][0]["content"]["parts"][0]["text"]).get("signs", [])


def words(t: str) -> set:
    import re
    stop = {"the", "and", "of", "niagara", "falls", "inc", "ltd", "restaurant", "open", "a"}
    return {w for w in re.findall(r"[a-z0-9]+", t.lower()) if len(w) > 2 and w not in stop}


def walls_of(b):
    ring = b["ring"]; cx = sum(p[0] for p in ring) / len(ring); cy = sum(p[1] for p in ring) / len(ring)
    for k in range(len(ring)):
        (ax, ay), (bx, by) = ring[k], ring[(k + 1) % len(ring)]
        L = math.hypot(bx - ax, by - ay)
        if L < 4:
            continue
        nx, ny = (by - ay) / L, -(bx - ax) / L
        if ((ax + bx) / 2 - cx) * nx + ((ay + by) / 2 - cy) * ny < 0:
            nx, ny = -nx, -ny
        yield k, (ax, ay), (bx, by), L, (nx, ny)


def seg_dist(p, a, b):
    ex, ey = b[0] - a[0], b[1] - a[1]
    t = max(0, min(1, ((p[0] - a[0]) * ex + (p[1] - a[1]) * ey) / (ex * ex + ey * ey)))
    return math.hypot(p[0] - a[0] - t * ex, p[1] - a[1] - t * ey)


def street_in_front(a, c, n, roads):
    """True when a street lies within 45 m straight out from the wall's middle (a shopfront faces a street)."""
    m = ((a[0] + c[0]) / 2, (a[1] + c[1]) / 2)
    for d in range(4, 46, 3):
        p = (m[0] + n[0] * d, m[1] + n[1] * d)
        if len(roads.query(_pt(p).buffer(6), predicate="intersects")):
            return True
    return False


def _pt(p):
    from shapely.geometry import Point
    return Point(p)


def by_sign(signs, C, acc, heading, buildings, biz, roads):
    """(building, wall, how) for the business whose name the signs carry, near the camera; the wall nearest the
    business that lines up with the compass (either way round: phones disagree on which way they report)."""
    sw = set().union(*[words(s) for s in signs]) if signs else set()
    if not sw:
        return None
    R = max(150.0, 5 * (acc or 10))
    best = None
    for bz in biz:
        x, y = bz["x"][0] / 10, bz["x"][1] / 10
        if math.hypot(x - C[0], y - C[1]) > R:
            continue
        nw = words(bz["n"])
        if not nw:
            continue
        score = len(nw & sw) / len(nw)
        if score >= 0.5 and (best is None or score > best[0]):
            best = (score, bz, (x, y))
    if not best:
        return None
    _, bz, P = best
    b = min(buildings, key=lambda b: min((seg_dist(P, a, c) for _, a, c, _, _ in walls_of(b)), default=1e9))
    cands = []
    for k, a, c, L, n in walls_of(b):
        mis = 0.0
        if heading is not None:                                       # angle between view axis and wall normal, mod 180
            ang = abs((math.degrees(math.atan2(n[0], n[1])) - heading + 90) % 180 - 90)
            mis = ang / 30
        front = 0 if street_in_front(a, c, n, roads) else 3            # a back or side wall onto a lot or lane
        cands.append((seg_dist(P, a, c) / 15 + mis + front, k))
    k = min(cands)[1]
    return b, k, f"sign '{signs[0]}' = business '{bz['n']}'", P


def span(b, k, anchor, wim):
    """Where along a long wall the photo goes: centred on the business it shows, as wide as the straightened
    picture's proportions at the wall's height (only when that is under 85% of the wall)."""
    if anchor is None or wim is None:
        return {}
    ring = b["ring"]; a, c = ring[k], ring[(k + 1) % len(ring)]
    L = math.hypot(c[0] - a[0], c[1] - a[1])
    w = b["h"] * wim.width / wim.height
    if w >= 0.85 * L:
        return {}
    t = ((anchor[0] - a[0]) * (c[0] - a[0]) + (anchor[1] - a[1]) * (c[1] - a[1])) / L
    f0 = min(max(t - w / 2, 0), L - w)
    return {"from_m": round(f0, 2), "to_m": round(f0 + w, 2)}


def main():
    W = json.loads((ROOT / "web" / "world" / "world.json").read_text())
    from nfprep.world3d import LAT0, LON0
    kx = 111320.0 * math.cos(math.radians(LAT0))
    biz = W["biz"]
    from shapely.geometry import LineString
    from shapely.strtree import STRtree
    roads = STRtree([LineString(undelta(r["p"])) for r in W["roads"] if len(r["p"]) >= 4 and not r.get("br")])
    buildings = [{"id": b["id"], "ring": undelta(b["r"]), "h": (b.get("lr") or {}).get("h") or b["h"], "pa": (b.get("pa") or "").upper()}
                 for b in W["buildings"] if len(b["r"]) >= 6]
    recs = [json.loads(f.read_text()) for f in sorted((IN / "captures").glob("*.json"))]
    recs = [r.get("data", r) for r in recs]
    # the same photo saved twice: keep the newest save that has a location (or else the newest)
    keep = {}
    for r in sorted(recs, key=lambda r: ((r.get("lat") is not None), r.get("taken_saved", ""))):
        keep[(r.get("file"), r.get("taken"))] = r
    doc = json.loads(LIST.read_text())
    done = {e.get("capture_id") for e in doc["photos"]}
    added, problems = [], []
    for r in keep.values():
        if r["id"] in done:
            continue
        src = IN / "assets" / f"{r['photo_asset']}.jpg"
        if not src.exists():
            problems.append(f"{r['file']}: photo {r['photo_asset']} not downloaded yet")
            continue
        q = r["corners_px"]
        hit = None
        signs, anchor = [], None
        wim = None
        try:
            wim = straighten(src, r)
            signs = read_signs(wim)
        except Exception as ex:
            print(f"{r['file']}: could not read signs ({ex})")
        C = ((r["lon"] - LON0) * kx, (r["lat"] - LAT0) * 110540.0) if r.get("lat") is not None else None
        sb = by_sign(signs, C, r.get("accuracy_m"), r.get("heading_deg"), buildings, biz, roads) if C else None
        if sb:
            hit = (sb[0], sb[1], None, None); how = sb[2] + f"; GPS +-{r.get('accuracy_m')} m"; anchor = sb[3]
        elif r.get("lat") is not None and r.get("heading_deg") is not None:
            C = ((r["lon"] - LON0) * kx, (r["lat"] - LAT0) * 110540.0)
            mid_u = sum(p[0] for p in q) / 4 / r["image_w"]               # where the wall's middle is across the photo
            off = math.atan((mid_u - 0.5) * 2 * math.tan(hfov(r) / 2))
            h = math.radians(r["heading_deg"]) + off
            hit = ray_hit(C, (math.sin(h), math.cos(h)), buildings)
            how = f"ray from GPS (+-{r.get('accuracy_m')} m) at {math.degrees(h) % 360:.0f} deg"
        elif r.get("address"):
            a = r["address"].upper().replace("AVENUE", "AV").replace("STREET", "ST")
            m = [b for b in buildings if b["pa"] and b["pa"].startswith(a)]
            if m:
                hit = (m[0], None, None, None)
            how = "typed address"
        if not hit:
            problems.append(f"{r['file']}: no building found ({'no location' if r.get('lat') is None else 'no wall facing the camera within 80 m'})")
            continue
        b, k, dist, facing = hit
        if k is None:
            problems.append(f"{r['file']}: matched {b['id']} by address, but not which wall: set 'wall' by hand")
            continue
        PHOTOS.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, PHOTOS / f"{r['id']}.jpg")
        e = {"file": f"owner/captures/{r['id']}.jpg", "source": "owner", "building": b["id"], "wall": k,
             "corners": [[round(x / r["image_w"], 4), round(y / r["image_h"], 4)] for x, y in q],
             "bottom_m": 0, "top_m": round(b["h"], 1), **span(b, k, anchor, wim), "date": (r.get("taken") or "")[:10], "capture_id": r["id"],
             "credit": "Photo: project owner", "signs": signs,
             "matched": how + (f"; wall {dist:.0f} m away, seen at {math.degrees(math.acos(min(1, facing))):.0f} deg (no sign matched: low confidence)" if dist is not None else ""),
             "status": "to check"}
        doc["photos"] = [x for x in doc["photos"] if not (x.get("building") == b["id"] and x.get("wall") == k and x.get("source") == "mapillary")] + [e]
        added.append(f"{r['file']} -> building {b['id']} ({b['pa'] or 'no address'}) wall {k}: {e['matched']}")
    LIST.write_text(json.dumps(doc, indent=1))
    for a in added:
        print("added:", a)
    for p in problems:
        print("skipped:", p)
    print(f"{len(added)} walls added, {len(problems)} skipped")


if __name__ == "__main__":
    main()
