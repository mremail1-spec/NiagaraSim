"""Which businesses close in Niagara Falls: size, age, trade and street, from Niagara Region's Employment Inventory.

The Region surveys every business each year (2016-2019, 2022-2025; GOVERNMENT DATA, data/sources/region/
employment_inventory_niagara_falls_2016_2025.csv) and records when one is permanently closed. For each business open
in a survey year, did it close by the next survey? Rates are per year (a gap of three years counts as three).

1. Closure rate by employee band, by years in business, by trade, by district and period.
2. Does the mix of businesses explain the districts? A logistic model on size, age and trade only, fitted on
   2016-2019, predicts 2022-2025 for each district (scaled to the city's 2022-2025 rate, which doubled). A district
   closing more than its mix predicts has something the mix does not: the street itself.

Run from prep/: python3 -m nfprep.closure_factors     Writes docs/closure_factors_check.json.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from nfprep import inventory_check as ic

ROOT = Path(__file__).resolve().parents[2]


def district(x: dict) -> str:
    s = (x["businessstreetname"] or "").upper()
    if "LUNDY" in s:
        return "Lundy's Lane"
    if s.startswith("QUEEN"):
        return "Queen St (downtown)"
    if s.startswith("MAIN"):
        return "Main St (Drummondville)"
    if any(w in s for w in ("CLIFTON", "FALLS AV", "FALLSVIEW", "VICTORIA AV", "STANLEY", "FERRY", "MURRAY", "BUCHANAN", "ROBINSON")):
        return "Tourist strips (Clifton Hill, Fallsview, Victoria, Stanley, Ferry)"
    if any(w in s for w in ("MONTROSE", "MCLEOD", "OAKWOOD", "PIN OAK")):
        return "Big-box (Montrose, McLeod, Oakwood)"
    if any(w in s for w in ("PORTAGE", "DRUMMOND", "THOROLD STONE")):
        return "Neighbourhood arterials (Portage, Drummond, Thorold Stone)"
    return "Elsewhere"


def age_of(x: dict, y0: int):
    try:
        yo = int(float(x["yearopen"]))
    except (TypeError, ValueError):
        return None
    return (y0 - yo) if 1900 < yo <= y0 else None


def age_band(a) -> str:
    if a is None:
        return "unknown"
    return "0-2" if a <= 2 else "3-5" if a <= 5 else "6-10" if a <= 10 else "11-20" if a <= 20 else "21+"


SIZE = {1: "1-4 employees", 2: "5-99 employees", 3: "100-499 employees", 4: "500+ employees"}


def spells(status, rec):
    """(record, start year, end year, closed) for each business open at a survey and seen at the next."""
    for i, st in status.items():
        ys = sorted(st)
        for y0, y1 in zip(ys, ys[1:]):
            if st[y0] == "open" and st[y1] != "unknown" and y1 - y0 <= 3:
                yield rec[i][y0], y0, y1, st[y1] == "closed"


def rates(rows, key) -> dict:
    acc = defaultdict(lambda: [0, 0.0])
    for x, y0, y1, c in rows:
        k = key(x, y0)
        acc[k][0] += 1
        acc[k][1] += c / (y1 - y0)
    return {str(k): {"spells": n, "closure_rate_per_year": round(s / n, 3)} for k, (n, s) in sorted(acc.items(), key=lambda t: str(t[0])) if n >= 30}


def main() -> dict:
    status, rec = ic.load()
    rows = list(spells(status, rec))
    period = lambda y0: "2016-2019" if y0 < 2020 else "2019-2025"
    kinds = sorted({ic.kind_of(x["primarynaics"]) or "other" for x, *_ in rows})

    def feats(x, y0):
        a = age_of(x, y0)
        band = ic.BAND.get(x["sizerangeemployees"], 2)
        k = ic.kind_of(x["primarynaics"]) or "other"
        return [1.0, float(band == 1), float(band >= 3), np.log1p(a) if a is not None else 0.0, float(a is None)] + \
               [float(k == kk) for kk in kinds[1:]]

    def design(lo, hi):
        sel = [(x, y0, y1, c) for x, y0, y1, c in rows if lo <= y0 < hi and y1 - y0 == 1]
        return (np.array([feats(x, y0) for x, y0, _, _ in sel]), np.array([float(c) for *_, c in sel]),
                [district(x) for x, *_ in sel])

    Xa, Ya, _ = design(2016, 2019)
    Xb, Yb, Db = design(2022, 2025)
    w = np.zeros(Xa.shape[1])
    for _ in range(200):                                  # ridge-penalised logistic regression, Newton steps
        p = 1 / (1 + np.exp(-Xa @ w))
        g = Xa.T @ (p - Ya) + np.r_[0, w[1:]]
        H = (Xa * (p * (1 - p))[:, None]).T @ Xa + np.eye(len(w))
        w -= np.linalg.solve(H, g)
    pb = 1 / (1 + np.exp(-Xb @ w))
    scale = Yb.mean() / pb.mean()
    by_district = {}
    for d in sorted(set(Db)):
        ix = [j for j, x in enumerate(Db) if x == d]
        exp_, act = float(pb[ix].mean() * scale), float(Yb[ix].mean())
        by_district[d] = {"spells_2022_2025": len(ix), "actual": round(act, 3), "expected_from_size_age_trade": round(exp_, 3),
                          "actual_over_expected": round(act / exp_, 2),
                          "micro_share": round(float(np.mean([Xb[j][1] for j in ix])), 2)}
    out = {"_meta": {"what": __doc__.strip().split("\n\n")[0],
                     "source": "Niagara Region Employment Inventory 2016-2025 (GOVERNMENT DATA): business, employee band, year opened, NAICS, closed status.",
                     "limits": "Year opened is missing for about a sixth of businesses. The Region's survey can miss a closure for a year; "
                               "2019-2022 is one three-year gap (pandemic). District is by street name."},
           "by_employee_band": rates(rows, lambda x, y0: SIZE.get(ic.BAND.get(x["sizerangeemployees"]), "unknown")),
           "by_years_in_business": rates(rows, lambda x, y0: age_band(age_of(x, y0))),
           "by_trade": rates(rows, lambda x, y0: ic.kind_of(x["primarynaics"]) or "other"),
           "by_survey_year": rates(rows, lambda x, y0: y0),
           "by_district_and_period": rates(rows, lambda x, y0: f"{district(x)} | {period(y0)}"),
           "district_vs_business_mix_2022_2025": {
               "method": "Logistic model on size, years in business and trade fitted on 2016-2019 yearly spells, applied to 2022-2025 spells and scaled to the city's 2022-2025 rate. actual_over_expected above 1: the district closes more than its mix of businesses explains.",
               "city_rate_2016_2019": round(float(Ya.mean()), 3), "city_rate_2022_2025": round(float(Yb.mean()), 3),
               "districts": by_district}}
    (ROOT / "docs" / "closure_factors_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("by_employee_band", "by_years_in_business")}, indent=0))
    print("city", out["district_vs_business_mix_2022_2025"]["city_rate_2016_2019"], "->", out["district_vs_business_mix_2022_2025"]["city_rate_2022_2025"])
    for d, v in by_district.items():
        print(f"{d[:60]:60s} actual {v['actual']:.3f} expected {v['expected_from_size_age_trade']:.3f} ratio {v['actual_over_expected']} micro {v['micro_share']}")
    return out


if __name__ == "__main__":
    main()
