"""Are businesses in Niagara closing faster than elsewhere? St. Catharines-Niagara against Ontario, Canada and every
other metro area Statistics Canada publishes, by industry.

Source: Statistics Canada table 33-10-0270-01, experimental estimates for business openings and closures, monthly,
seasonally adjusted (businesses with employees). Government data. Measures used:
- exits: closures with no reopening (permanent), as a share of active businesses, a year;
- entrants: new businesses (not reopenings), as a share, a year;
- active businesses: change from 2019 to the latest twelve months.
For St. Catharines-Niagara Statistics Canada publishes only the all-industry totals (active, opening and closing
businesses; closing includes temporary closures, opening includes reopenings); its industry detail and its exits
and entrants are suppressed. So the metro areas are compared on those totals, and the industry detail is Ontario's.
St. Catharines-Niagara is the metro area (Niagara Falls with St. Catharines, Welland and the rest of the Region):
Niagara Falls alone is not published.

The extract kept in data/business_dynamics_cma.csv holds only the series used (the full table is 330 MB).
Run from prep/: python3 -m nfprep.closure_rates [path to 33100270.csv to refresh the extract]
Writes docs/closure_rates_check.json.
"""
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXTRACT = ROOT / "data" / "business_dynamics_cma.csv"
OUT = ROOT / "docs" / "closure_rates_check.json"
MEASURES = {"Active businesses": "active", "Exits": "exits", "Entrants": "entrants", "Closing businesses": "closing", "Opening businesses": "opening"}
INDUSTRIES = {
    "Business sector industries [T004]": "All business",
    "Tourism industry": "Tourism industry",
    "Accommodation and food services [72]": "Accommodation and food services",
    "Food and beverage services (tourism) [722511, 722512, 722410]": "Restaurants and bars",
    "Accommodation (tourism) [721111, 721112, 721113, 721120, 721114, 721211, 721213, 721191, 721192, 721198, 721212]": "Accommodation",
    "Recreation and entertainment (tourism) [51213, 7111, 7112, 7113, 7115, 7121, 7131, 7132, 713910, 713920, 713930, 713950, 713990]": "Recreation and entertainment",
    "Retail trade [44-45]": "Retail trade",
}
NIAGARA = "St. Catharines - Niagara, Ontario"
PEERS = ["Ontario", "Canada", "Victoria, British Columbia", "Kelowna, British Columbia", "Barrie, Ontario",
         "Kingston, Ontario", "Hamilton, Ontario", "Windsor, Ontario", "Québec, Quebec", "Halifax, Nova Scotia"]


def refresh(src: Path):
    with open(src, encoding="utf-8-sig") as f, open(EXTRACT, "w", newline="") as o:
        w = csv.writer(o)
        w.writerow(["month", "geo", "industry", "measure", "value"])
        for r in csv.DictReader(f):
            if r["Industry"] in INDUSTRIES and r["Business dynamics measure"] in MEASURES and r["VALUE"] not in ("", ".."):
                w.writerow([r["REF_DATE"], r["GEO"].replace("\xa0", "").strip(), INDUSTRIES[r["Industry"]],
                            MEASURES[r["Business dynamics measure"]], r["VALUE"]])


def main():
    if len(sys.argv) > 1:
        refresh(Path(sys.argv[1]))
    S = defaultdict(dict)                    # (geo, industry, measure) -> {month: value}
    for r in csv.DictReader(open(EXTRACT)):
        S[(r["geo"], r["industry"], r["measure"])][r["month"]] = float(r["value"])
    months = sorted({m for v in S.values() for m in v})
    last = months[-24:]
    base = [m for m in months if m.startswith("2019")]
    act_last = months[-12:]

    def rate(g, i, k, ms):
        a, x = S.get((g, i, "active"), {}), S.get((g, i, k), {})
        vals = [x[m] / a[m] for m in ms if m in x and a.get(m)]
        return round(12 * 100 * statistics.mean(vals), 1) if vals and len(vals) >= 0.75 * len(ms) else None

    def change(g, i):
        a = S.get((g, i, "active"), {})
        b0 = [a[m] for m in base if m in a]
        b1 = [a[m] for m in act_last if m in a]
        return round(100 * (statistics.mean(b1) / statistics.mean(b0) - 1), 1) if b0 and b1 else None

    ind = "All business"
    geos = sorted({g for g, i, _ in S if i == ind})
    rows = {}
    for g in geos:
        c, o = rate(g, ind, "closing", last), rate(g, ind, "opening", last)
        if c is None:
            continue
        rows[g] = {"closing_rate": c, "closing_rate_2019": rate(g, ind, "closing", base), "opening_rate": o,
                   "net_rate": round(o - c, 1) if o is not None else None, "active_change_since_2019": change(g, ind),
                   "active_latest": round(statistics.mean([S[(g, ind, "active")][m] for m in act_last if m in S[(g, ind, "active")]]))}
    cmas = [g for g in rows if "," in g]
    rank = lambda key, rev: sorted(cmas, key=lambda g: (rows[g][key] if rows[g][key] is not None else 0) * (-1 if rev else 1))
    by_close, by_growth, by_net = rank("closing_rate", True), rank("active_change_since_2019", False), rank("net_rate", False)
    doc = {"_meta": {"what": __doc__.strip().split("\n\n")[0], "source": "Statistics Canada table 33-10-0270-01 (government data)",
                     "rate_months": f"{last[0]} to {last[-1]}", "active_months": f"{act_last[0]} to {act_last[-1]}",
                     "units": "closing and opening rates: % of active businesses a month, times 12 (a year); change: % from the 2019 average",
                     "note": "St. Catharines-Niagara is the whole Niagara metro area; Niagara Falls alone is not published. Closing includes temporary closures."},
           "niagara": rows[NIAGARA],
           "ranks_among_metro_areas": {"closing_rate": f"{by_close.index(NIAGARA) + 1} of {len(cmas)} (1 = most closings)",
                                       "growth_since_2019": f"{by_growth.index(NIAGARA) + 1} of {len(cmas)} (1 = least growth)",
                                       "net_opening_minus_closing": f"{by_net.index(NIAGARA) + 1} of {len(cmas)} (1 = weakest)"},
           "metro_medians": {k: round(statistics.median(rows[g][k] for g in cmas if rows[g][k] is not None), 1)
                             for k in ("closing_rate", "closing_rate_2019", "opening_rate", "net_rate", "active_change_since_2019")},
           "peers": {g: rows[g] for g in PEERS if g in rows},
           "most_closings": {g: rows[g]["closing_rate"] for g in by_close[:6]},
           "least_growth": {g: rows[g]["active_change_since_2019"] for g in by_growth[:6]},
           "all_metro_areas": {g: rows[g] for g in sorted(cmas)}}
    # Ontario by industry (Niagara's own industry detail is suppressed)
    on = {}
    for i in INDUSTRIES.values():
        if (("Ontario", i, "active")) in S:
            on[i] = {"closing_rate": rate("Ontario", i, "closing", last), "closing_rate_2019": rate("Ontario", i, "closing", base),
                     "exit_rate": rate("Ontario", i, "exits", [m for m in months if m in S.get(("Ontario", i, "exits"), {})][-24:]),
                     "active_change_since_2019": change("Ontario", i)}
    doc["ontario_by_industry"] = on
    OUT.write_text(json.dumps(doc, indent=1, ensure_ascii=False))
    n = rows[NIAGARA]; m = doc["metro_medians"]
    print(f"months {doc['_meta']['rate_months']}")
    print(f"Niagara: closing {n['closing_rate']}%/yr (2019 {n['closing_rate_2019']}), opening {n['opening_rate']}, net {n['net_rate']}, active {n['active_change_since_2019']}% since 2019, {n['active_latest']} businesses")
    print(f"metro medians: {m}")
    print(doc["ranks_among_metro_areas"])
    for g, v in doc["peers"].items():
        print(f"  {g:32s} closing {v['closing_rate']:5.1f} (2019 {v['closing_rate_2019']}) opening {v['opening_rate']} net {v['net_rate']} active {v['active_change_since_2019']}%")
    print("most closings:", doc["most_closings"])
    print("Ontario by industry:", json.dumps(on))


if __name__ == "__main__":
    main()
