"""Why did real Niagara Falls businesses close? Site evidence for every closure on record, against open businesses.

The model (nfprep.survival) says land, not customers, drove a large share of closures in 2020-2022, most in the
tourist core. This checks that on real closures, one site at a time, from public records only:

Closures: every listing Google Places marks CLOSED_PERMANENTLY among the places checked for the build
(data/google_places.json; measured third-party data, no closing date) and the closures in data/closures.json.
Comparison: every OPERATIONAL listing from the same checks (same addresses, so the same streets and districts).

Evidence on each site's parcel (City of Niagara Falls open data: government data, labelled as such):
- land: a demolition, or a new hotel or apartment building, permitted since 2018 (building permits, 2015-2023);
  a zoning by-law amendment passed since 2019 (zoning layer by-law numbers); a current planning application; a
  site in the court files (data/insolvency_cases.json);
- re-let: another business trading at the same address now (an OPERATIONAL Google listing or a 2026 City business
  licence under another name): the premises still trade, so the land did not end the business;
- neither.
A business can carry both (a site later redeveloped while another unit still trades): counted as land.

Run from prep/: python3 -m nfprep.closure_causes     Writes docs/closure_causes_check.json.
"""
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
W = DATA / "city_open_data" / "world"
SUF = {"AVE": "AV", "AVENUE": "AV", "STREET": "ST", "ROAD": "RD", "DRIVE": "DR", "LANE": "LN", "BLVD": "BV",
       "PKWY": "PY", "PARKWAY": "PY", "CRES": "CR", "CRESCENT": "CR", "COURT": "CT", "PL": "PL", "WAY": "WY",
       "HILL": "HL", "HL": "HL", "CIR": "CL", "SQUARE": "SQ", "TOWNLINE": "TL"}
LAND_WORK = ("Demolition",)              # permits name the building type, not new vs. alteration: only demolitions are clear
SITE_ZONE_MAX_M2 = 25000                  # a zone polygon this small with a recent by-law is a site-specific rezoning
COMMON = {"INN", "HOTEL", "MOTEL", "SUITES", "NIAGARA", "FALLS", "RESTAURANT", "THE", "AND", "LTD", "INC", "CANADA", "ONTARIO", "FALLSVIEW", "GRILL", "CAFE", "BAR", "KITCHEN"}
TOURIST_ZONES = ("TC", "DH", "DTC")


def norm(addr: str) -> str:
    """'7190 Morrison Street #D1, Niagara Falls, ON ...' -> '7190 MORRISON ST' (unit and lobby words dropped)"""
    a = addr.split(",")[0].upper().replace("’", "'")
    a = re.sub(r"^\d+[A-Z]?\s*-\s*(?=\d)", "", a)                    # '2-5000 X' -> '5000 X'
    w = a.split()
    for i, t in enumerate(w[1:], 1):
        if t in SUF or t in SUF.values():
            w = w[:i + 1]
            w[-1] = SUF.get(w[-1], w[-1])
            break
    return " ".join(w)


def locate(a: str, pts: dict, by_street: dict):
    """The address point, or the nearest house number on the same street (within 30)."""
    if a in pts:
        return pts[a]
    m = re.match(r"^(\d+)[A-Z]?\s+(.+)$", a)
    if not m or m.group(2) not in by_street:
        return None
    n = int(m.group(1))
    d, v = min((abs(k - n), v) for k, v in by_street[m.group(2)])
    return v if d <= 30 else None


def by_law_year(s):
    m = re.match(r"^(\d{2,4})-", str(s or ""))
    if not m:
        return None
    y = int(m.group(1))
    return y if y > 1900 else (1900 + y if y > 40 else 2000 + y)


def main():
    from shapely.geometry import Point, shape
    from shapely.strtree import STRtree

    pts = {r["address"]: (int(r["pid"]), float(r["lon"]), float(r["lat"])) for r in csv.DictReader(open(DATA / "address_points.csv"))}
    by_street = defaultdict(list)
    for k, v in pts.items():
        m = re.match(r"^(\d+)\s+(.+)$", k)
        if m:
            by_street[m.group(2)].append((int(m.group(1)), v))

    # listings: closed and open, deduplicated by name and address
    g = json.loads((DATA / "google_places.json").read_text())
    listing = {}
    for x in g.values():
        for c in x.get("candidates") or []:
            if c.get("status") in ("OPERATIONAL", "CLOSED_PERMANENTLY") and c.get("address"):
                listing[(c["name"].strip().replace("’", "'").title(), norm(c["address"]))] = c["status"]
    for c in json.loads((DATA / "closures.json").read_text())["closures"]:
        listing[(c["name"].replace("’", "'").title(), norm(c["address"]))] = "CLOSED_PERMANENTLY"
    # trading now at each address: open Google listings and 2026 licences
    trading = defaultdict(set)
    for (n, a), s in listing.items():
        if s == "OPERATIONAL":
            trading[a].add(n.upper())
    for r in csv.DictReader(open(DATA / "city_open_data" / "business_licences_2026_no_personal.csv")):
        if not r["LIC_TYPE"].startswith(("VR-", "BB-", "HO-")):          # not vacation rentals, B&Bs or home businesses
            trading[norm(r["Address"])].add(r["BusName"].upper())

    # parcel evidence
    permits = defaultdict(list)
    for f in json.loads((W / "building_permits.geojson").read_text())["features"]:
        p = f["properties"]
        if (p.get("Year") or 0) >= 2018 and str(p.get("WorkDesc") or "").startswith(LAND_WORK):
            permits[p.get("PID")].append(f"{p['Year']} {p['WorkDesc']}")
    zfeat = [f for f in json.loads((W / "zoning_79200.geojson").read_text())["features"] if f.get("geometry")]
    zgeom = [shape(f["geometry"]) for f in zfeat]
    zt = STRtree(zgeom)
    dev = [(shape(f["geometry"]), f["properties"].get("FileNumber")) for f in json.loads((W / "development_applications.geojson").read_text())["features"] if f.get("geometry")]
    dt = STRtree([d[0] for d in dev])
    court = set()
    for c in json.loads((DATA / "insolvency_cases.json").read_text())["cases"]:
        for part in str(c.get("site", "")).replace(";", ",").split(","):
            a = norm(part.strip())
            if a[:1].isdigit():
                court.add(a)

    rows, unmatched = [], 0
    for (name, a), status in listing.items():
        loc = locate(a, pts, by_street)
        if loc is None:
            unmatched += 1
            continue
        pid, lon, lat = loc
        p = Point(lon, lat)
        zones = [zfeat[k]["properties"] for k in zt.query(p) if zgeom[k].contains(p)]
        zone = str(zones[0].get("ZONE_ABR") or "") if zones else ""
        rez = sorted({y for z in zones if (z.get("AREA_SQM") or 1e9) < SITE_ZONE_MAX_M2 for k in ("BYLAW_NO1", "BYLAW_NO2", "BYLAW_NO3", "BYLAW_NO4")
                      if (y := by_law_year(z.get(k))) and y >= 2019})
        apps = [dev[k][1] for k in dt.query(p.buffer(0.0003)) if dev[k][0].distance(p) < 0.0003]
        ev = {"permits": permits.get(pid, []), "rezoned": rez, "applications": apps, "court": a in court}
        land = bool(ev["permits"] or ev["rezoned"] or ev["applications"] or ev["court"])
        mine = {t for t in re.findall(r"[A-Z0-9']{4,}", name.upper().replace("’", "'")) if t not in COMMON}
        others = {t for t in trading.get(a, ()) if not (mine & set(re.findall(r"[A-Z0-9']{4,}", t.replace("’", "'"))))}
        rows.append({"name": name, "address": a, "closed": status == "CLOSED_PERMANENTLY", "zone": zone,
                     "tourist_zone": zone.split("-")[0] in TOURIST_ZONES, "land": land, "relet": bool(others),
                     "evidence": ev, "trading_now": sorted(others)[:3]})

    def rates(sub):
        n = len(sub)
        return {"n": n, "land_evidence": round(sum(r["land"] for r in sub) / n, 3) if n else None,
                "relet_now": round(sum(r["relet"] for r in sub) / n, 3) if n else None,
                "land_and_not_relet": round(sum(r["land"] and not r["relet"] for r in sub) / n, 3) if n else None}

    for r in rows:
        r["site"] = ("displaced: land evidence, nothing trading there now" if r["land"] and not r["relet"] else
                     "land evidence, but another business trades there now" if r["land"] else
                     "re-let: another business trades there now" if r["relet"] else "no evidence either way")
    closed = [r for r in rows if r["closed"]]
    open_ = [r for r in rows if not r["closed"]]
    out = {"_meta": {"what": __doc__.strip().split("\n\n")[0],
                     "sources": "Google Places listing status (measured third-party, checked 2026-11); City of Niagara Falls building permits, zoning, planning applications and 2026 business licences (government data); court files (data/insolvency_cases.json)",
                     "limits": "Permits stop at 2023 and only current planning applications are published, so land evidence is a floor. Google lists closures it still knows about: old closures on demolished sites drop out of Google, so the closed sample under-counts land closures too. Undated: Google does not say when a place closed.",
                     "matched": len(rows), "unmatched_addresses": unmatched},
           "closed": rates(closed), "open": rates(open_),
           "closed_tourist_zone": rates([r for r in closed if r["tourist_zone"]]),
           "open_tourist_zone": rates([r for r in open_ if r["tourist_zone"]]),
           "closed_elsewhere": rates([r for r in closed if not r["tourist_zone"]]),
           "open_elsewhere": rates([r for r in open_ if not r["tourist_zone"]])}
    tz = [r for r in rows if r["tourist_zone"]]
    el = [r for r in rows if not r["tourist_zone"]]
    out["closure_share_of_listings"] = {"tourist_zone": round(sum(r["closed"] for r in tz) / max(1, len(tz)), 3),
                                        "elsewhere": round(sum(r["closed"] for r in el) / max(1, len(el)), 3),
                                        "on_land_evidence_sites": round(sum(r["closed"] for r in rows if r["land"]) / max(1, sum(r["land"] for r in rows)), 3),
                                        "other_sites": round(sum(r["closed"] for r in rows if not r["land"]) / max(1, sum(not r["land"] for r in rows)), 3)}
    for grp, sub in (("closed_by_site", closed), ("closed_by_site_tourist_zone", [r for r in closed if r["tourist_zone"]]),
                     ("open_by_site", open_)):
        out[grp] = dict(Counter(r["site"] for r in sub).most_common())
    def attributable(sub):
        """Share of closures beyond the closure rate of sites without land evidence: closures on land sites times
        (1 - other-site rate / land-site rate). Comparable with the model's land share of closures."""
        L = [r for r in sub if r["land"]]; O = [r for r in sub if not r["land"]]
        if not L or not O or not any(r["closed"] for r in sub):
            return None
        rl, ro = sum(r["closed"] for r in L) / len(L), sum(r["closed"] for r in O) / len(O)
        share = lambda L, O, sub: (sum(r["closed"] for r in L) / max(1, sum(r["closed"] for r in sub))
                                   * max(0.0, 1 - (sum(r["closed"] for r in O) / len(O)) / max(1e-9, sum(r["closed"] for r in L) / len(L))))
        import random
        rnd, boot = random.Random(1), []
        for _ in range(2000):                                  # bootstrap over listings: 90% range
            b = [rnd.choice(sub) for _ in sub]
            bl, bo = [r for r in b if r["land"]], [r for r in b if not r["land"]]
            if bl and bo:
                boot.append(share(bl, bo, b))
        boot.sort()
        return {"closure_rate_land_sites": round(rl, 3), "closure_rate_other_sites": round(ro, 3),
                "land_share_of_closures": round(share(L, O, sub), 3),
                "range_90pct": [round(boot[int(0.05 * len(boot))], 3), round(boot[int(0.95 * len(boot))], 3)]}
    sv = json.loads((ROOT / "docs" / "survival_check_2020_2026.json").read_text())["land"]["by_year"]
    out["land_share_observed_vs_model"] = {
        "observed_citywide": attributable(rows), "observed_tourist_zone": attributable(tz), "observed_elsewhere": attributable(el),
        "model_citywide_mean_2020_2025": round(sum(v["land_share_of_closures"] for v in sv.values()) / len(sv), 3),
        "model_tourist_core_mean_2020_2025": round(sum(v["land_share_in_tourist_core"] for v in sv.values()) / len(sv), 3),
        "note": "Google's closures are undated, so they are compared with the model's average over 2020-2025."}
    out["kind_of_evidence_on_closed_sites"] = dict(Counter(k for r in closed for k in ("permits", "rezoned", "applications", "court") if r["evidence"][k]))
    out["closed_sites"] = sorted(closed, key=lambda r: (not r["land"], r["relet"], r["address"]))
    (ROOT / "docs" / "closure_causes_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for k in ("closed", "open", "closed_tourist_zone", "open_tourist_zone", "closed_elsewhere", "open_elsewhere", "closure_share_of_listings", "kind_of_evidence_on_closed_sites", "closed_by_site", "closed_by_site_tourist_zone", "open_by_site", "land_share_observed_vs_model"):
        print(k, out[k])
    print("matched", len(rows), "unmatched", unmatched)
    return out


if __name__ == "__main__":
    main()
