"""Does rent, more than customers, decide which Niagara Falls businesses close?

For every shop, restaurant and service business in the 2025 simulation: rent burden = the going rent for its kind of
location (rent per sq ft a year) x its floor area / its simulated 2025 sales (the default-scenario engine run of the current city, build/city_2025/parking_check_revenue.csv). Then, against the businesses that really
closed (Google Places 'permanently closed', checked 2026-11, and first-hand closures; data/closures.json), how well
each measure picks out the closed ones (AUC: 0.5 = no better than chance, 1 = perfect):
- rent burden (rent / sales);
- simulated sales alone (low sales = few customers);
- land evidence on the site (docs/closure_causes_check.json's rule).

Rents: rents in place or offered on a fixed lease (data/real_estate/niagara_falls_inplace_rents_2026-11.json, MLS rent
rolls) and asking rents (niagara_falls_commercial_lease_2026-11.json), median per location class (tourist zoning
TC/DTC vs elsewhere) for the summary; each business's rent is the rent surface at its spot (rent_surface.py).
Floor area: Niagara Region's Employment Inventory 2025 indoor floor area where the business is matched by name,
else its share of the building footprint, clipped to 300-20,000 sq ft (rent_surface.floor_areas_sqft; government data).

Run from prep/: python3 -m nfprep.rent_burden     Writes docs/rent_burden_check.json.
"""
import csv
import json
import statistics
from pathlib import Path

from nfprep.closure_causes import norm

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
CITY = ROOT / "build" / "city_2025"
KINDS = {"restaurant", "fast_food", "cafe", "bar_pub", "grocery_food", "personal_services", "retail_other",
         "home_electronics", "apparel", "souvenir_gift", "general_merchandise", "tobacco_cannabis", "liquor", "pet", "craft"}
TOURIST = ("TC", "DTC")
HEALTHY_RENT_SHARE = 0.10              # restaurants and shops usually pay 6-10% of sales in rent


def auc(score, label):
    """Probability that a random closed business scores higher than a random open one."""
    pos = [s for s, l in zip(score, label) if l]
    neg = [s for s, l in zip(score, label) if not l]
    if not pos or not neg:
        return None
    order = sorted(range(len(score)), key=lambda i: score[i])
    ranks = [0.0] * len(score)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and score[order[j + 1]] == score[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    rp = sum(r for r, l in zip(ranks, label) if l)
    return round((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)), 3)


def main():
    from shapely.geometry import Point, shape
    from shapely.strtree import STRtree
    W = DATA / "city_open_data" / "world"
    zf = [f for f in json.loads((W / "zoning_79200.geojson").read_text())["features"] if f.get("geometry")]
    zg = [shape(f["geometry"]) for f in zf]
    zt = STRtree(zg)

    def tourist(lon, lat):
        p = Point(lon, lat)
        return any(str(zf[k]["properties"].get("ZONE_ABR") or "").split("-")[0] in TOURIST for k in zt.query(p) if zg[k].contains(p))

    pts = {r["address"]: (float(r["lon"]), float(r["lat"])) for r in csv.DictReader(open(DATA / "address_points.csv"))}
    rent_rows = []
    for r in json.loads((DATA / "real_estate" / "niagara_falls_inplace_rents_2026-11.json").read_text())["rents"]:
        if r["kind"] == "contracted" or r.get("upper_floor"):      # a future lease step, or an upper floor: not today's street rent
            continue
        rent_rows.append((r["address"], r.get("rent_psf_year"), r["kind"], r["use"]))
    for r in json.loads((DATA / "real_estate" / "niagara_falls_commercial_lease_2026-11.json").read_text())["listings"]:
        if "industrial" not in r.get("use", ""):
            rent_rows.append((r["address"], r.get("rent_psf_year") or r.get("rent_psf_year_from_month"), "asking", r.get("use")))
    rents = {True: [], False: []}
    used = []
    for a, psf, kind, use in rent_rows:
        loc = pts.get(norm(a))
        if not psf or not loc:
            continue
        t = tourist(*loc)
        rents[t].append(float(psf))
        used.append({"address": a, "use": use, "rent_psf_year": psf, "kind": kind, "tourist_zoning": t})
    psf = {t: statistics.median(v) for t, v in rents.items()}

    rev = {r["business"]: float(r["revenue"]) for r in csv.DictReader(open(CITY / "parking_check_revenue.csv"))}
    land_sites = {r["address"] for r in json.loads((ROOT / "docs" / "closure_causes_check.json").read_text())["closed_sites"] if r["land"]}
    from nfprep.rent_surface import RentSurface, floor_areas_sqft
    rs = RentSurface()
    biz = [b for b in csv.DictReader(open(CITY / "businesses.csv")) if b["sim_category"] in KINDS and rev.get(b["business_id"], 0) > 0]
    areas = floor_areas_sqft(biz)              # the Region's Employment Inventory floor area where matched, else footprint share
    rows = []
    for b, area in zip(biz, areas):
        s = rev[b["business_id"]]
        la, lo = float(b["lat"]), float(b["lon"])
        t = tourist(lo, la)
        rent = rs.at(la, lo) * area
        from_inventory = abs(area - float(b["floor_area_m2"] or 0) * 10.764) > 1 and area not in (300, 1500, 20000)
        rows.append({"name": b["name"], "address": b["address"], "kind": b["sim_category"], "tourist_zoning": t,
                     "closed": bool(b["closed_from"]), "sales": round(s), "sqft": round(area), "area_from_inventory": bool(from_inventory),
                     "rent_psf": round(rs.at(la, lo), 1), "rent": round(rent),
                     "rent_share": round(rent / s, 3), "land": norm(b["address"] or "") in land_sites})
    lab = [r["closed"] for r in rows]
    res = {"rent_burden": auc([r["rent_share"] for r in rows], lab),
           "low_sales": auc([-r["sales"] for r in rows], lab),
           "large_premises": auc([r["sqft"] for r in rows], lab),
           "land_evidence": auc([float(r["land"]) for r in rows], lab)}

    def strat(key):
        """AUC within groups of like businesses (same location class and kind), pooled by size: removes the effect of
        closures simply being commoner in some places or trades."""
        groups = {}
        for i, r in enumerate(rows):
            groups.setdefault((r["tourist_zoning"], r["kind"]), []).append(i)
        num = den = 0.0
        for ix in groups.values():
            sub = [rows[i] for i in ix]
            a = auc([key(r) for r in sub], [r["closed"] for r in sub])
            if a is not None:
                w = sum(r["closed"] for r in sub) * sum(not r["closed"] for r in sub)
                num += a * w; den += w
        return round(num / den, 3) if den else None

    import random
    rnd = random.Random(2)

    def boot(key, n=1000):
        v = []
        for _ in range(n):
            b = [rnd.choice(rows) for _ in rows]
            a = auc([key(r) for r in b], [r["closed"] for r in b])
            if a is not None:
                v.append(a)
        v.sort()
        return [v[int(0.05 * len(v))], v[int(0.95 * len(v))]]

    res_within = {"rent_burden": strat(lambda r: r["rent_share"]), "low_sales": strat(lambda r: -r["sales"]),
                  "land_evidence": strat(lambda r: float(r["land"]))}
    res_range = {"rent_burden": boot(lambda r: r["rent_share"]), "low_sales": boot(lambda r: -r["sales"])}

    def summary(sub):
        c = [r["rent_share"] for r in sub if r["closed"]]
        o = [r["rent_share"] for r in sub if not r["closed"]]
        over = [r for r in sub if r["rent_share"] > HEALTHY_RENT_SHARE * 2]
        under = [r for r in sub if r["rent_share"] <= HEALTHY_RENT_SHARE]
        return {"n": len(sub), "closed": len(c),
                "median_rent_share_closed": round(statistics.median(c), 3) if c else None,
                "median_rent_share_open": round(statistics.median(o), 3) if o else None,
                "share_paying_over_20pct": round(len(over) / max(1, len(sub)), 3),
                "closure_rate_over_20pct": round(sum(r["closed"] for r in over) / max(1, len(over)), 3),
                "closure_rate_10pct_or_less": round(sum(r["closed"] for r in under) / max(1, len(under)), 3)}

    out = {"_meta": {"what": __doc__.strip().split("\n\n")[0],
                     "rent_psf_year_median": {"tourist_zoning": psf[True], "elsewhere": psf[False]},
                     "rent_rows_used": len(used),
                     "rent_quality": "Weak. The tourist-zoning median rests on 5 rows: 3 rents stated by sellers of businesses for sale (MLS via caprate.ca, net or gross mostly unstated, some including upper floors) and 2 asking rents on Lundy's Lane and Portage Road, not on Clifton Hill or Fallsview. No signed lease on the main tourist strips is in the data. Treat the number as indicative only.",
                     "floor_area_from_employment_inventory": round(sum(r["area_from_inventory"] for r in rows) / len(rows), 3),
                     "median_sqft_by_kind": {k: statistics.median([r["sqft"] for r in rows if r["kind"] == k]) for k in sorted({r["kind"] for r in rows})},
                     "median_rent_share_by_kind": {k: statistics.median([r["rent_share"] for r in rows if r["kind"] == k]) for k in sorted({r["kind"] for r in rows})},
                     "statcan_rent_pct_of_sales_ontario": {"food services 722": 9.6, "food stores 445": 6.2, "clothing 458": 8.9, "misc retail 459": 6.4, "personal services 812": 12.9},
                     "limits": "Rent is the going rate for the location class, not each business's own lease; floor area is a share of the building. The burden is the model's sales against market rent: a test of the model and of rent together. Google's closures are undated."},
           "auc_closed_vs_open": res, "auc_90pct_range": res_range,
           "auc_within_same_location_class_and_kind": res_within,
           "all": summary(rows),
           "tourist_zoning": summary([r for r in rows if r["tourist_zoning"]]),
           "elsewhere": summary([r for r in rows if not r["tourist_zoning"]]),
           "rents_used": used,
           "closed_businesses": sorted([r for r in rows if r["closed"]], key=lambda r: -r["rent_share"])}
    (ROOT / "docs" / "rent_burden_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("rent psf", out["_meta"]["rent_psf_year_median"], "rows", len(used), "inventory areas", out["_meta"]["floor_area_from_employment_inventory"])
    print("median sqft", out["_meta"]["median_sqft_by_kind"])
    print("median rent share", out["_meta"]["median_rent_share_by_kind"])
    print("AUC", res, "range", res_range)
    print("AUC within like businesses", res_within)
    for k in ("all", "tourist_zoning", "elsewhere"):
        print(k, out[k])
    return out


if __name__ == "__main__":
    main()
