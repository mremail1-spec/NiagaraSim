"""Gemini reads each projected wall photo: is it really this building's wall, and what is on it.

Every Mapillary wall made by nfprep.mapillary_facades (status "to check") is sent to Gemini (gemini-2.5-flash, Google;
the connected API) with the question below. A wall is kept only if Gemini says most of the picture is the building's
own wall (not sky, ground, fences, rides or vehicles) and at least 60% of it is that wall; otherwise it is marked
"rejected" and the game keeps its drawn wall. What Gemini reads off a kept wall (storeys, main material, sign text,
doors with their positions along the wall) goes into data/facade_reads.json, labelled as Gemini's reading of
Mapillary photos (CC BY-SA 4.0): observed in a photo, read by a model, not surveyed.

Only Mapillary photos (public, openly licensed) are sent; the owner's own photos are not, unless the owner says so.
Calls are counted per month in build/gemini_usage.json and stop at LIMIT.

Run from prep/: python3 -m nfprep.facade_check            (walls still "to check")
                python3 -m nfprep.facade_check --all      (every Mapillary wall again)
"""
import base64
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIST = ROOT / "data" / "building_photos.json"
READS = ROOT / "data" / "facade_reads.json"
USAGE = ROOT / "build" / "gemini_usage.json"
MODEL = "gemini-2.5-flash"
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
LIMIT = 2000                      # calls a month (about 1,300 tokens each)
SCHEMA = {"type": "OBJECT", "properties": {
    "usable": {"type": "BOOLEAN"}, "facade_visible_fraction": {"type": "NUMBER"}, "reason": {"type": "STRING"},
    "storeys": {"type": "INTEGER"}, "material": {"type": "STRING"},
    "signs": {"type": "ARRAY", "items": {"type": "STRING"}},
    "doors": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
        "left": {"type": "NUMBER"}, "right": {"type": "NUMBER"}, "kind": {"type": "STRING"}}}}},
    "required": ["usable", "facade_visible_fraction", "reason"]}
PROMPT = ("This image should show one building wall seen straight on, made from street photos projected onto the wall "
          "(left to right along the wall, top at the roof line, bottom at the ground). Judge it strictly and report only "
          "what is visible. usable: true only if most of the image is the building's own wall or shopfront (not sky, "
          "ground, fences, railings, rides, vehicles or other buildings). facade_visible_fraction: share of the image that "
          "is this wall. storeys: floors visible. material: main wall material. signs: text of signs on the wall, as "
          "written. doors: each door or shop entrance, left and right edges as fractions 0-1 of the image width, kind "
          "(door, glass entrance, garage, roll-up).")


def usage(add=0):
    u = json.loads(USAGE.read_text()) if USAGE.exists() else {}
    m = time.strftime("%Y-%m")
    u[m] = u.get(m, 0) + add
    if add:
        USAGE.parent.mkdir(parents=True, exist_ok=True)
        USAGE.write_text(json.dumps(u, indent=1))
    return u[m]


def ask(path: Path) -> dict:
    body = {"contents": [{"parts": [{"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(path.read_bytes()).decode()}},
                                    {"text": PROMPT}]}],
            "generationConfig": {"responseMimeType": "application/json", "responseSchema": SCHEMA, "temperature": 0}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "User-Agent": "nfsim-prep/0.1"})
    for a in range(3):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=120))
            usage(1)
            return json.loads(r["candidates"][0]["content"]["parts"][0]["text"])
        except Exception as e:
            if a == 2:
                raise
            time.sleep(5 * (a + 1))


def main(redo=False):
    doc = json.loads(LIST.read_text())
    reads = json.loads(READS.read_text()) if READS.exists() else {"_meta": {
        "what": "Gemini's reading of projected Mapillary wall photos (nfprep.facade_check)",
        "source": f"Mapillary contributors, CC BY-SA 4.0; read by Google {MODEL}: observed in a photo, not surveyed"}, "walls": {}}
    kept = rejected = 0
    for e in doc["photos"]:
        if e.get("source") != "mapillary" or not (redo or e.get("status") == "to check"):
            continue
        if usage() >= LIMIT:
            print(f"stopped: {LIMIT} Gemini calls this month"); break
        f = ROOT / "data" / "photos" / e["file"]
        if not f.exists():
            continue
        g = ask(f)
        key = f"{e['building']}_w{e['wall']}"
        ok = bool(g.get("usable")) and float(g.get("facade_visible_fraction") or 0) >= 0.6
        e["status"] = ("checked by Gemini: " if ok else "rejected by Gemini: ") + (g.get("reason") or "")[:200]
        if g.get("storeys") is not None and not 0 < int(g["storeys"]) <= 80:     # a garbled count
            g["storeys"] = None
        reads["walls"][key] = dict(g, kept=ok, image_id=e.get("image_id"), date=e.get("date"), checked=time.strftime("%Y-%m-%d"))
        kept += ok; rejected += not ok
        print(f"{key}: {'kept' if ok else 'rejected'} ({g.get('facade_visible_fraction')}) {g.get('reason', '')[:90]}")
    LIST.write_text(json.dumps(doc, indent=1))
    READS.write_text(json.dumps(reads, indent=1, ensure_ascii=False))
    print(f"{kept} walls kept, {rejected} rejected; Gemini calls this month: {usage()}")


if __name__ == "__main__":
    main("--all" in sys.argv)
