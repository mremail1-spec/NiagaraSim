"""Who eats on each street: visitors or locals, read from Google reviews.

The model gives independent eateries in every district most of their sales from tourists (0.8-0.9), Queen Street and
the neighbourhood arterials nearly as much as Clifton Hill. Google review counts alone cannot test that (fewer reviews
fit fewer sales or fewer tourists equally well). The reviews' own words can: "our trip", "staying at", "first time in
Niagara" against "my go-to", "local", "been coming for years".

1. Independent eateries (restaurants, cafes, fast food, bars) that Google lists as operating, by district.
2. Their Google reviews (Place Details: Google returns up to five, its "most relevant"; Atmosphere calls, counted in
   build/google_places_usage.json, stopping at 900 a month). THIRD-PARTY DATA (Google).
3. Each review read by Gemini (gemini-2.5-flash): written by a visitor to Niagara Falls, a local, or unclear.
   Reviewer names are not sent. An inference from wording, not a survey.
4. Per district: the share of reviews written by visitors, beside the model's tourist share of sales.
   Tourists review more readily than residents (popularity.py fits about 24 times for restaurants), so a visitor share
   of reviews sits above the visitor share of sales; districts are compared with each other.

Run from prep/: python3 -m nfprep.visitor_reviews     Writes docs/visitor_reviews_check.json; review texts and readings stay in build/reviews/ (not committed).
"""
import csv
import json
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

from nfprep.closure_factors import district

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
USAGE = ROOT / "build" / "google_places_usage.json"
REVIEWS = ROOT / "build" / "reviews" / "google_reviews_eateries.json"   # review texts, local only: not committed
READS = ROOT / "build" / "reviews" / "review_origin_reads.json"     # local only
ATMOSPHERE_CAP = 900
MODEL = "gemini-2.5-flash"
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
CHAIN = re.compile(r"tim horton|mcdonald|subway|starbucks|wendy|burger king|a&w|pizza pizza|domino|kfc|dairy queen|harvey|"
                   r"popeyes|taco bell|little caesars|boston pizza|keg\b|denny|ihop|applebee|jack astor|kelsey|montana|"
                   r"east side|swiss chalet|mary brown|papa john|second cup|coffee culture|country style|freshii|osmow|"
                   r"five guys|chipotle|hooters|rainforest|margaritaville|hard rock|wimpy|perkins|pita pit|mr\.? sub|"
                   r"quesada|barburrito|church's|arby|smoke's|sbarro|panda express|cora\b|eggsmart|golden griddle|"
                   r"edo japan|chuck e|ruby tuesday|outback|olive garden|red lobster|tony roma|johnny rockets|ben & jerry|"
                   r"cold stone|marble slab|yogen|booster juice|menchie|baskin|krispy|cinnabon|wahlburgers|carl's|pizza hut|"
                   r"tim hortons|starbucks|bulk barn|shoeless joe|st\.? louis|wild wing|state & main|milestones|moxie|"
                   r"earls|cactus club|chop|the works|lone star|casey's|baton rouge|scaddabush|turtle jack|fionn|"
                   r"burger factory|gino's|241 pizza|papa|pizzaville|panago|domino|basil box|mucho burrito|thai express|"
                   r"manchu wok|new york fries|valentine|opa!|teriyaki experience|sushi shop|jugo juice|second cup")
TARGET = {"Queen St (downtown)": 999, "Main St (Drummondville)": 999,
          "Neighbourhood arterials (Portage, Drummond, Thorold Stone)": 999,
          "Lundy's Lane": 40, "Tourist strips (Clifton Hill, Fallsview, Victoria, Stanley, Ferry)": 40}
PROMPT = ("Below are Google reviews of one eating place in Niagara Falls, Ontario, numbered. For each review decide who "
          "wrote it, from its wording only: 'visitor' if the writer is visiting Niagara Falls (a trip, holiday, staying at "
          "a hotel, passing through, first time in the city, came for the falls, from another city or country); 'local' "
          "if the writer lives in or near Niagara Falls (regular customer, go-to place, been coming for years, in my "
          "neighbourhood, takes the kids after school, orders weekly); 'unclear' if the wording does not say. Do not guess "
          "from the language or the rating alone.")
SCHEMA = {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
    "n": {"type": "INTEGER"}, "writer": {"type": "STRING", "enum": ["visitor", "local", "unclear"]},
    "cue": {"type": "STRING"}}, "required": ["n", "writer"]}}


EATERY_TYPES = {"bar", "pub", "cafe", "coffee_shop", "bakery", "diner", "meal_takeaway", "meal_delivery", "ice_cream_shop",
                "dessert_shop", "sandwich_shop", "food_court", "tea_house", "juice_shop", "donut_shop", "bagel_shop", "deli",
                "bistro", "brewpub", "wine_bar", "food", "steak_house", "confectionery", "chocolate_shop"}


def is_eatery(t: str) -> bool:
    if any(w in t for w in ("barber", "beauty", "hair", "nail")):
        return False
    return t.endswith("restaurant") or t.endswith("_bar") or t in EATERY_TYPES


def street_of(address: str) -> str:
    return re.sub(r"^[\d\-A-Za-z]*\d[\w\-]*\s+", "", address.split(",")[0]).upper()


def places() -> dict:
    """district -> [(google key, place id, name)] of independent operating eateries, a fixed sample per district."""
    g = json.loads((DATA / "google_places.json").read_text())
    by = defaultdict(dict)
    for k, v in g.items():
        m = v.get("match") or {}
        t = m.get("primaryType") or ""
        a = m.get("formattedAddress") or ""
        name = (m.get("displayName") or {}).get("text") or ""
        if (m.get("businessStatus") != "OPERATIONAL" or not m.get("id") or "Niagara Falls, ON" not in a
                or not is_eatery(t) or CHAIN.search(name.lower()) or (m.get("userRatingCount") or 0) < 5):
            continue
        d = district({"businessstreetname": street_of(a)})
        if d in TARGET:
            by[d].setdefault(m["id"], (k, m["id"], name))
    return {d: sorted(v.values(), key=lambda x: x[1])[:TARGET[d]] for d, v in by.items()}


def fetch(pid: str, u: dict) -> dict | None:
    m = u.setdefault(time.strftime("%Y-%m"), {})
    if m.get("atmosphere", 0) >= ATMOSPHERE_CAP:
        return None
    req = urllib.request.Request(f"https://places.googleapis.com/v1/places/{pid}", method="GET",
                                 headers={"x-goog-api-key": "proxy-injected",
                                          "X-Goog-FieldMask": "id,displayName,rating,userRatingCount,reviews,businessStatus"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            d = json.loads(r.read())
    except urllib.error.HTTPError as e:
        print("Google error", e.code)
        d = None
    finally:
        m["atmosphere"] = m.get("atmosphere", 0) + 1
        USAGE.write_text(json.dumps(u, indent=1))
    if d is None:
        return None
    return {"place_id": pid, "name": (d.get("displayName") or {}).get("text"), "rating": d.get("rating"),
            "count": d.get("userRatingCount"), "status": d.get("businessStatus"), "checked": time.strftime("%Y-%m-%d"),
            "reviews": [{"rating": r.get("rating"),
                         "when": r.get("relativePublishTimeDescription"), "date": (r.get("publishTime") or "")[:10],
                         "text": ((r.get("originalText") or r.get("text") or {}).get("text") or "")}
                        for r in d.get("reviews", [])]}


def classify(texts: list[str]) -> list[dict]:
    body = {"contents": [{"parts": [{"text": PROMPT + "\n\n" + "\n\n".join(f"{i + 1}. {t[:1500]}" for i, t in enumerate(texts))}]}],
            "generationConfig": {"responseMimeType": "application/json", "responseSchema": SCHEMA, "temperature": 0}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "User-Agent": "nfsim-prep/0.1"})
    for a in range(3):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=120))
            from nfprep.facade_check import usage
            usage(1)
            return json.loads(r["candidates"][0]["content"]["parts"][0]["text"])
        except Exception:
            if a == 2:
                raise
            time.sleep(5 * (a + 1))


def main() -> dict:
    u = json.loads(USAGE.read_text()) if USAGE.exists() else {}
    rv = json.loads(REVIEWS.read_text()) if REVIEWS.exists() else {}
    reads = json.loads(READS.read_text()) if READS.exists() else {
        "_meta": {"what": "Who wrote each Google review (visitor, local, unclear), read by Google " + MODEL + " from the wording; reviewer names not sent (nfprep.visitor_reviews)",
                  "source": "Google reviews (third-party); the reading is an inference, not a survey"}, "places": {}}
    sample = places()
    for d, lst in sample.items():
        for key, pid, name in lst:
            if key not in rv or rv[key].get("place_id") != pid:
                got = fetch(pid, u)
                if got is None:
                    print("stopping: Places allowance reached or error")
                    break
                rv[key] = got
                REVIEWS.write_text(json.dumps(rv, indent=1, ensure_ascii=False))
            texts = [r["text"] for r in rv[key]["reviews"] if r["text"].strip()]
            if pid not in reads["places"] and texts:
                lab = classify(texts)
                reads["places"][pid] = {"name": name, "district": d, "labels": [{"writer": x["writer"], "cue": x.get("cue", "")} for x in lab]}
                READS.write_text(json.dumps(reads, indent=1, ensure_ascii=False))
                print(d[:24], "|", name, [x["writer"][0] for x in lab], flush=True)
    # model tourist share for the same places
    rev = {r["business"]: (float(r["revenue"]), float(r["tourist_revenue"])) for r in csv.DictReader(open(ROOT / "build/city_2025/parking_check_revenue.csv"))}
    by_osm = {b["osm_id"]: b["business_id"] for b in csv.DictReader(open(ROOT / "build/city_2025/businesses.csv")) if b["osm_id"]}
    out = {}
    for d, lst in sample.items():
        cnt = defaultdict(int)
        model_r = model_t = 0.0
        places_read = 0
        for key, pid, _ in lst:
            p = reads["places"].get(pid)
            if not p:
                continue
            places_read += 1
            for x in p["labels"]:
                cnt[x["writer"]] += 1
            bid = by_osm.get(key)
            if bid in rev:
                model_r += rev[bid][0]; model_t += rev[bid][1]
        judged = cnt["visitor"] + cnt["local"]
        out[d] = {"places": places_read, "reviews": sum(cnt.values()), "visitor": cnt["visitor"], "local": cnt["local"],
                  "unclear": cnt["unclear"], "visitor_share_of_judged_reviews": round(cnt["visitor"] / judged, 2) if judged else None,
                  "model_tourist_share_of_sales_same_places": round(model_t / model_r, 2) if model_r else None}
    doc = {"_meta": {"what": __doc__.strip().split("\n\n")[0],
                     "method": "Independent eateries operating on Google, by district (all on Queen St, Main St and the neighbourhood arterials; 40 on Lundy's Lane and on the tourist strips, by place id). Up to five reviews each, as Google returns them (its 'most relevant', not a random sample). Each read by Gemini from its wording.",
                     "label": "Google reviews: THIRD-PARTY DATA. Reading by Gemini: an inference from wording."},
           "districts": out}
    (ROOT / "docs" / "visitor_reviews_check.json").write_text(json.dumps(doc, indent=1))
    for d, v in out.items():
        print(f"{d[:58]:58s} places {v['places']:3d} reviews {v['reviews']:3d} visitor {v['visitor']:3d} local {v['local']:3d} "
              f"unclear {v['unclear']:3d} visitor share {v['visitor_share_of_judged_reviews']}  model tourist share {v['model_tourist_share_of_sales_same_places']}")
    return doc


if __name__ == "__main__":
    main()
