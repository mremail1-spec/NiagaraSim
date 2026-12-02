"""Download Mapillary street photos for one block, ready for COLMAP and a Gaussian-splat trainer.

Runs on the owner's Windows laptop (Python 3.10+, standard library only). The Mapillary token is read from the
MAPILLARY_TOKEN environment variable and never written anywhere.

Writes into the work folder:
  images/<id>.jpg      the photos (2048 px; 360-degree photos are skipped, COLMAP cannot use them)
  photos.json          each photo's id, time, sequence, position and heading (Mapillary contributors, CC BY-SA 4.0)
  ref_positions.txt    "<id>.jpg x y z" in the game's frame (metres east and north of 43.09 N, 79.09 W; z from
                       Mapillary's altitude, re-levelled later against the lidar), for COLMAP's model_aligner
  pairs.txt            photo pairs worth matching: within 45 m and facing within 110 degrees, plus neighbours in
                       the same sequence (far fewer pairs than matching everything with everything)

Usage: python fetch_mapillary.py WORK_FOLDER --bbox W,S,E,N [--since 2025-01-01] [--max 600]
"""
import argparse
import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

LAT0, LON0 = 43.09, -79.09                      # the game's origin (prep/nfprep/world3d.py)
KX = 111320.0 * math.cos(math.radians(LAT0))
KY = 110540.0
API = "https://graph.mapillary.com"
FIELDS = "id,captured_at,is_pano,computed_geometry,geometry,computed_altitude,computed_compass_angle,compass_angle,sequence,thumb_2048_url"


def get(url, token, tries=4):
    req = urllib.request.Request(url, headers={"Authorization": "OAuth " + token, "User-Agent": "nfsim-tools/0.1"})
    for a in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as e:                       # network hiccups: wait and retry
            if a == tries - 1:
                raise
            print("  retry after:", e)
            time.sleep(3 * (a + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("--bbox", required=True, help="west,south,east,north in degrees")
    ap.add_argument("--since", default="2025-01-01", help="only photos taken on or after this date (storefronts change)")
    ap.add_argument("--max", type=int, default=600, help="at most this many photos (6 GB cards: 400-600)")
    ap.add_argument("--near", type=int, default=30, help="match each photo with at most this many nearest photos")
    ap.add_argument("--pairs-only", action="store_true", help="only rebuild pairs.txt from photos.json (no download)")
    argv = sys.argv[1:]
    for i in range(len(argv) - 1):                  # "--bbox -79.1,..." starts with a minus: read it as the value
        if argv[i] == "--bbox":
            argv[i], argv[i + 1] = "--bbox=" + argv[i + 1], ""
    if "--pairs-only" in argv and "--bbox" not in " ".join(argv):
        argv += ["--bbox=0,0,0,0"]
    a = ap.parse_args([x for x in argv if x != ""])
    if a.pairs_only:
        rows = json.loads((Path(a.work) / "photos.json").read_text())["photos"]
        write_pairs(Path(a.work), rows, a.near)
        return
    token = os.environ.get("MAPILLARY_TOKEN", "").strip()
    if not token:
        sys.exit("Set your Mapillary token first:  $env:MAPILLARY_TOKEN = '<your token>'  (it is not saved)")
    work = Path(a.work); (work / "images").mkdir(parents=True, exist_ok=True)
    since_ms = int(time.mktime(time.strptime(a.since, "%Y-%m-%d")) * 1000)

    # 1. the photos in the box (the API returns at most 2000 per box: split the box if it is full)
    W, S, E, N = [float(v) for v in a.bbox.split(",")]
    boxes, found = [(W, S, E, N)], {}
    while boxes:
        w, s, e, n = boxes.pop()
        q = urllib.parse.urlencode({"fields": FIELDS, "bbox": f"{w},{s},{e},{n}", "limit": 2000})
        data = json.loads(get(f"{API}/images?{q}", token)).get("data", [])
        if len(data) >= 2000 and (e - w) > 0.0005:
            mx, my = (w + e) / 2, (s + n) / 2
            boxes += [(w, s, mx, my), (mx, s, e, my), (w, my, mx, n), (mx, my, e, n)]
            continue
        for d in data:
            found[d["id"]] = d
    photos = [d for d in found.values() if not d.get("is_pano") and d.get("captured_at", 0) >= since_ms and d.get("thumb_2048_url")]
    photos.sort(key=lambda d: (-d["captured_at"]))
    photos = photos[: a.max]
    print(f"{len(found)} photos in the box, {len(photos)} used (not 360-degree, taken since {a.since}, newest first, at most {a.max})")
    if len(photos) < 30:
        sys.exit("Too few photos for a reconstruction here: widen the box or the date range.")

    # 2. download
    rows = []
    for i, d in enumerate(photos):
        f = work / "images" / f"{d['id']}.jpg"
        if not f.exists():
            f.write_bytes(get(d["thumb_2048_url"], token))
        lon, lat = (d.get("computed_geometry") or d["geometry"])["coordinates"]
        rows.append({"id": d["id"], "file": f.name, "captured_at": d["captured_at"], "sequence": d.get("sequence"),
                     "x": round((lon - LON0) * KX, 3), "y": round((lat - LAT0) * KY, 3),
                     "alt": d.get("computed_altitude"), "heading": d.get("computed_compass_angle", d.get("compass_angle"))})
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(photos)} downloaded")
    (work / "photos.json").write_text(json.dumps({"source": "Mapillary contributors, CC BY-SA 4.0 (https://www.mapillary.com)",
                                                   "frame": "game: metres east (x) and north (y) of 43.09 N, 79.09 W",
                                                   "bbox": a.bbox, "since": a.since, "photos": rows}, indent=1))

    # 3. reference positions for geo-registration (heights levelled to the median: re-fitted to the lidar later)
    alts = sorted(r["alt"] for r in rows if r["alt"] is not None)
    mid = alts[len(alts) // 2] if alts else 0.0
    with open(work / "ref_positions.txt", "w") as fh:
        for r in rows:
            z = (r["alt"] - mid) if r["alt"] is not None else 0.0
            fh.write(f"{r['file']} {r['x']} {r['y']} {z:.3f}\n")

    # 4. pairs to match
    n = write_pairs(work, rows, a.near)
    print(f"Next: .\\run_all.ps1 {work}")


def write_pairs(work, rows, near):
    """Pairs worth matching: each photo with its nearest photos (within 45 m, facing within 110 degrees, at most
    `near` of them) and its neighbours in the same sequence."""
    pairs = set()
    by_seq = {}
    for r in rows:
        by_seq.setdefault(r["sequence"], []).append(r)
    for seq in by_seq.values():
        seq.sort(key=lambda r: r["captured_at"])
        for i in range(len(seq)):
            for j in range(i + 1, min(i + 6, len(seq))):
                pairs.add(tuple(sorted((seq[i]["file"], seq[j]["file"]))))
    for p in rows:
        cand = []
        for q in rows:
            if q is p:
                continue
            d = math.hypot(p["x"] - q["x"], p["y"] - q["y"])
            if d > 45:
                continue
            if p["heading"] is not None and q["heading"] is not None:
                if abs((p["heading"] - q["heading"] + 180) % 360 - 180) > 110:
                    continue
            cand.append((d, q["file"]))
        for d, f in sorted(cand)[:near]:
            pairs.add(tuple(sorted((p["file"], f))))
    with open(work / "pairs.txt", "w") as fh:
        for p, q in sorted(pairs):
            fh.write(f"{p} {q}\n")
    print(f"{len(pairs)} photo pairs to match")
    return len(pairs)


if __name__ == "__main__":
    main()
