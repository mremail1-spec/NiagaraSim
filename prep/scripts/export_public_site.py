"""Export the 2D game and the 3D city as a static website anyone can host, without third-party data that may
not be republished.

Removed or replaced (the private build keeps them):
  - Google: ratings, review texts and listing status of storefronts (web/storefronts.json); the 37 businesses
    known only from Google's place listings keep their place in the simulation but get a generic name and the
    City's address point instead of Google's position (city.json and the 3D city's tiles).
  - TomTom: measured street speeds on the 3D city's roads (tiles: rs, rsr), and the road minutes the simulation
    took from them (city.json edges): those pieces get posted or class speeds, as streets TomTom does not cover.
  - Pages that rely on claude.ai's shared storage (street counter, wall capture).
Kept, with their licences in ATTRIBUTION.md: OpenStreetMap, City of Niagara Falls and Niagara Region open data,
NRCan lidar, Mapillary and KartaView photos (CC BY-SA 4.0), the owner's own photos and the model's own numbers.

Usage (from the repository root): python3 prep/scripts/export_public_site.py
Writes dist/niagara-public/ and dist/niagara-public.zip, and the private overlay (the original versions of every
file the public build changes or leaves out) as dist/niagara-private-overlay.zip, for private copies only.
"""
import csv
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "prep"))
WEB = ROOT / "web"
OUT = ROOT / "dist" / "niagara-public"
SKIP = {"tally", "capture"}
GENERIC = {"restaurant": "Restaurant", "fast_food": "Take-out", "cafe": "Cafe", "bar_pub": "Bar", "grocery_food": "Food store",
           "personal_services": "Personal services", "retail_other": "Shop"}


def norm_addr(a: str) -> str:
    return re.sub(r"[^A-Z0-9 ]", "", re.sub(r"\s+", " ", (a or "").upper())).strip()


def road_minutes_without_tomtom(city: dict) -> int:
    """Edges' minutes and route cost from posted or class speeds only (road_times.apply with nothing measured)."""
    f = json.loads((ROOT / "data" / "road_time_factors.json").read_text())
    pref = city["meta"]["road_times"]["route_preference"]
    rows = list(csv.DictReader(open(ROOT / "build" / "city_2025" / "road_edges.csv")))
    ed = city["edges"]
    assert all(int(r["from_node"]) == a and int(r["to_node"]) == b for r, a, b in zip(rows, ed["from"], ed["to"]))
    from nfprep.road_times import group
    from nfprep import intersections
    import numpy as np
    lat, lon = np.array(city["nodes"]["lat"]), np.array(city["nodes"]["lon"])
    a, b = np.array(ed["from"]), np.array(ed["to"])
    cls = [r["road_class"] for r in rows] + ["connector"] * (len(a) - len(rows))
    base = np.array([float(r["minutes"]) for r in rows] + list(ed["minutes"][len(rows):]))
    nb = [set() for _ in lat]
    for x, y in zip(a, b):
        nb[x].add(y); nb[y].add(x)
    sig, allway, stop = intersections.controls(lat, lon, np.array([len(s) >= 3 for s in nb]))
    wait = ["signal" if t in sig else "stop" if (t in allway or (t in stop and c in intersections.MINOR)) else "" for t, c in zip(b, cls)]
    changed = 0
    for i in range(len(a)):
        if cls[i] == "connector":
            continue
        m = base[i] * f["speed"]["unmeasured"] + (f["seconds_per_signal"] / 60 if wait[i] == "signal" else 0) + \
            (f["seconds_per_stop"] / 60 if wait[i] == "stop" else 0)
        if abs(m - ed["minutes"][i]) > 1e-3:
            changed += 1
        ed["minutes"][i] = round(float(m), 4)
        ed["route_cost"][i] = round(float(m * pref.get(group(cls[i]), 1.0)), 4)
    rt = city["meta"]["road_times"]
    rt["pieces_with_measured_speed"] = 0
    rt["public_build"] = "Road minutes from posted or class speeds only; measured street speeds are not included in this build."
    return changed


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(WEB, OUT, ignore=lambda d, names: [n for n in names if (Path(d) == WEB and n in SKIP)
                                                        or (Path(d) == WEB / "world" and n == "world.json")])   # old whole-city file, not loaded

    # businesses known only from Google's listings: generic name, the City's address point
    pts = {r["address"].upper(): (float(r["lat"]), float(r["lon"])) for r in csv.DictReader(open(ROOT / "data" / "address_points.csv"))}
    rows = list(csv.DictReader(open(ROOT / "build" / "city_2025" / "businesses.csv")))
    city = json.loads((OUT / "city.json").read_text())
    bz = city["businesses"]
    google_only = {}
    for i, r in enumerate(rows):
        if not r["source"].startswith("google") or i >= len(bz["name"]) or bz["name"][i] != r["name"]:
            continue
        new = GENERIC.get(r["sim_category"], "Business")
        google_only[(r["name"], norm_addr(r["address"]))] = new
        bz["name"][i] = new
        key = re.sub(r"\s+", " ", (r["address"] or "").upper()).strip()
        if key in pts:
            bz["lat"][i], bz["lon"][i] = pts[key]
    changed = road_minutes_without_tomtom(city)
    (OUT / "city.json").write_text(json.dumps(city, separators=(",", ":")))

    # storefronts: photos (KartaView, CC BY-SA) stay; Google ratings, reviews and status go
    sf = json.loads((OUT / "storefronts.json").read_text())
    sf["_meta"].pop("reviews_credit", None)
    for p in sf["places"].values():
        p.pop("google", None)
    sf["places"] = {k: v for k, v in sf["places"].items() if v}
    (OUT / "storefronts.json").write_text(json.dumps(sf, ensure_ascii=False, separators=(",", ":")))

    # the 3D city's tiles: no measured street speeds; Google-only business names replaced
    n_tiles = n_rs = n_names = 0
    for t in [*(OUT / "world" / "tiles").glob("*.json"), OUT / "world" / "index.json"]:
        d = json.loads(t.read_text())
        for r in d.get("roads", []):
            for k in ("rs", "rsr"):
                if k in r:
                    r.pop(k); n_rs += 1
        for x in d.get("biz", []):
            k = (x.get("n"), norm_addr(x.get("a") or "")) if isinstance(x, dict) else None
            if k in google_only:
                x["n"] = google_only[k]; n_names += 1
        t.write_text(json.dumps(d, separators=(",", ":")))
        n_tiles += 1

    # leftovers: no file may still carry a Google or TomTom field
    for f in OUT.rglob("*.json"):
        s = f.read_text(errors="ignore")
        assert '"google"' not in s and '"rs":' not in s and '"rsr":' not in s, f

    (OUT / "ATTRIBUTION.md").write_text(ATTRIBUTION)
    (OUT / "README.md").write_text(README)
    zip_path = shutil.make_archive(str(OUT), "zip", OUT.parent, OUT.name)
    private_overlay()
    print(f"Google-only businesses renamed: {len(google_only)} (tile entries {n_names}); road pieces re-timed: {changed}; "
          f"street speeds removed: {n_rs} in {n_tiles} tiles\n{zip_path} {Path(zip_path).stat().st_size / 1e6:.0f} MB")


PRIVATE = ROOT / "dist" / "niagara-private-overlay"


def private_overlay() -> None:
    """Every file the public build changed or left out, as it is in the private build. Unzipped over the public
    folder it gives the full game back. Never to be put on a public server."""
    if PRIVATE.exists():
        shutil.rmtree(PRIVATE)
    n = 0
    for f in WEB.rglob("*"):
        if not f.is_file():
            continue
        rel = f.relative_to(WEB)
        pub = OUT / rel
        if pub.exists() and pub.read_bytes() == f.read_bytes():
            continue
        dst = PRIVATE / OUT.name / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst)
        n += 1
    (PRIVATE / OUT.name / "PRIVATE_README.md").write_text(PRIVATE_README)
    z = shutil.make_archive(str(PRIVATE), "zip", PRIVATE, OUT.name)
    print(f"private overlay: {n} files\n{z} {Path(z).stat().st_size / 1e6:.0f} MB")


PRIVATE_README = """# Private overlay: NOT for a public server

These are the files of the private build that the public build changes or leaves out:
- city.json: the 37 businesses known only from Google's listings, with their names and positions; road minutes
  using TomTom's measured street speeds.
- storefronts.json: Google ratings, reviews and listing status.
- world/tiles/*.json and world/index.json: TomTom's measured street speeds on the 3D city's roads;
  world/world.json (older whole-city file).
- tally/ and capture/: the street counter and wall capture pages (they need claude.ai's storage).

Google and TomTom data may not be republished. Use this only on a private copy: unzip it over the public folder
(niagara-public/) and it becomes the full private game.
"""


ATTRIBUTION = """# Data and licences

This site shows a simulation of Niagara Falls, Ontario. Its numbers (sales, visitors, traffic, closure chances)
are the model's estimates, not measurements.

- Map data: (c) OpenStreetMap contributors, Open Database License (ODbL) 1.0, https://www.openstreetmap.org/copyright
- City of Niagara Falls open data (buildings, parcels, zoning, trees, street furniture, aerial ground photos,
  business licences): Open Government Licence, City of Niagara Falls.
- Niagara Region open data and Employment Inventory: Open Government Licence, Niagara Region.
- Elevation and lidar: Natural Resources Canada, Open Government Licence - Canada.
- Street-level photos on walls and storefronts: Mapillary and KartaView contributors, CC BY-SA 4.0 (credits
  shown on each wall and photo). Images made from them are shared under the same licence.
- Statistics Canada data: Statistics Canada Open Licence.
- Readings of photos (signs, storeys, materials) were made by Google Gemini from the street photos above.
- 3D models made from the project owner's own photos.

This public build leaves out Google ratings and reviews, Google's place listings and TomTom's measured street
speeds. Model settings were fitted with help from such data; the published numbers are the model's own.
"""

README = """# Niagara Falls simulation: public build

A static website: no server code. Open index.html (the 2D map game) or world/index.html (the 3D city).

## Host it
Copy this folder to any static web host (Netlify, Cloudflare Pages, GitHub Pages, Apache, nginx, S3...).
- Serve over HTTPS: browsers only allow VR (WebXR) on secure pages.
- .wasm files must be served as application/wasm (most hosts do this already).
- The pages load three.js and fonts from public CDNs (cdn.jsdelivr.net, fonts.googleapis.com).

## Try it locally
    python3 -m http.server 8000
then open http://localhost:8000/ (opening the files directly from disk does not work: browsers block fetch() there).

## VR
Open world/index.html in a headset browser (Meta Quest Browser) and press Enter VR. Left thumbstick walks where
you look, right thumbstick turns, a trigger held runs; the building card is on your left wrist.

## Not in this build
Uploading photos for 3D models and the shared street counter need claude.ai's storage; they are switched off here.
"""

if __name__ == "__main__":
    main()
