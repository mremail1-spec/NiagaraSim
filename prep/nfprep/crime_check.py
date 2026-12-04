"""Does crime near a business go with closures? Police incidents against the Region's closures, by district and site.

Police incidents: the Niagara Regional Police crime map, 2025-12 to 2026-12 (data/crime_incidents_nrps_2026.json;
GOVERNMENT DATA; a published subset, block-level locations). Closures: Niagara Region's Employment Inventory,
2022-2025 (GOVERNMENT DATA; closure_factors.py).

1. By district: incidents (all, and the street-crime kinds: assault, robbery, theft) per 100 businesses, beside the
   district's closure rate and its closure rate against what its mix of businesses predicts.
2. By site: incidents within 150 m of each business. Does that count predict which businesses closed in 2022-2025,
   on its own (AUC) and added to the size, age and trade model (likelihood-ratio test)?

Limits: the incidents are later (2026) than the closures (2022-2025); a district's crime pattern changes slowly, but
this tests association, not cause. Busy places draw more incidents simply because more people are there, so the
tourist strips are also shown per incident type.

Run from prep/: python3 -m nfprep.crime_check     Writes docs/crime_check.json.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from nfprep import inventory_check as ic
from nfprep.closure_factors import district, spells, age_of

ROOT = Path(__file__).resolve().parents[2]
STREET = {"Assault", "Robbery", "Theft"}
RADIUS = 150


def auc(score, label):
    s, l = np.asarray(score, float), np.asarray(label, bool)
    pos, neg = s[l], s[~l]
    if not len(pos) or not len(neg):
        return None
    gt = (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()
    return round(float(gt), 3)


def logit(X, Y, l2=1.0):
    w = np.zeros(X.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - Y) + l2 * np.r_[0, w[1:]]
        H = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(len(w))
        w -= np.linalg.solve(H, g)
    p = np.clip(1 / (1 + np.exp(-X @ w)), 1e-9, 1 - 1e-9)
    return w, float(np.sum(Y * np.log(p) + (1 - Y) * np.log(1 - p)))


def main() -> dict:
    inc = json.loads((ROOT / "data" / "crime_incidents_nrps_2026.json").read_text())["incidents"]
    ilat = np.array([r["lat"] for r in inc]); ilon = np.array([r["lon"] for r in inc])
    street = np.array([r["group"] in STREET for r in inc])
    status, rec = ic.load()
    rows = [(x, y0, y1, c) for x, y0, y1, c in spells(status, rec) if 2022 <= y0 < 2025 and y1 - y0 == 1 and x["lat"]]

    def near(x):
        d = np.hypot((ilat - float(x["lat"])) * 111_320, (ilon - float(x["lon"])) * 81_200)
        m = d < RADIUS
        return int(m.sum()), int((m & street).sum())

    cache = {}
    for x, *_ in rows:
        k = (x["lat"], x["lon"])
        if k not in cache:
            cache[k] = near(x)
    n_all = np.array([cache[(x["lat"], x["lon"])][0] for x, *_ in rows])
    n_st = np.array([cache[(x["lat"], x["lon"])][1] for x, *_ in rows])
    Y = np.array([float(c) for *_, c in rows])

    # district summary: businesses = 2025 open records; incidents assigned to the district of the nearest business
    biz25 = [rec[i][2025] for i, st in status.items() if st.get(2025) == "open" and rec[i][2025]["lat"]]
    blat = np.array([float(x["lat"]) for x in biz25]); blon = np.array([float(x["lon"]) for x in biz25])
    bd = [district(x) for x in biz25]
    inc_d = defaultdict(lambda: [0, 0])
    for r in inc:
        d = np.hypot((blat - r["lat"]) * 111_320, (blon - r["lon"]) * 81_200)
        j = int(np.argmin(d))
        if d[j] < 300:
            inc_d[bd[j]][0] += 1
            inc_d[bd[j]][1] += r["group"] in STREET
    nb = defaultdict(int)
    for d in bd:
        nb[d] += 1
    cf = json.loads((ROOT / "docs" / "closure_factors_check.json").read_text())["district_vs_business_mix_2022_2025"]["districts"]
    by_d = {}
    for d in sorted(nb):
        ix = [j for j, (x, *_) in enumerate(rows) if district(x) == d]
        by_d[d] = {"businesses_2025": nb[d], "incidents_per_100_businesses": round(100 * inc_d[d][0] / nb[d], 1),
                   "street_crime_per_100_businesses": round(100 * inc_d[d][1] / nb[d], 1),
                   "median_incidents_within_150m": float(np.median(n_all[ix])) if ix else None,
                   "closure_rate_2022_2025": cf.get(d, {}).get("actual"),
                   "closures_vs_business_mix": cf.get(d, {}).get("actual_over_expected")}
    ds = [d for d in by_d if by_d[d]["closures_vs_business_mix"]]
    rank = lambda v: np.argsort(np.argsort(v))
    rho = float(np.corrcoef(rank([by_d[d]["street_crime_per_100_businesses"] for d in ds]),
                            rank([by_d[d]["closures_vs_business_mix"] for d in ds]))[0, 1])

    # site level: add log(1 + incidents nearby) to the size, age and trade model
    kinds = sorted({ic.kind_of(x["primarynaics"]) or "other" for x, *_ in rows})

    def base(x, y0):
        a = age_of(x, y0)
        band = ic.BAND.get(x["sizerangeemployees"], 2)
        k = ic.kind_of(x["primarynaics"]) or "other"
        return [1.0, float(band == 1), float(band >= 3), np.log1p(a) if a is not None else 0.0, float(a is None)] + \
               [float(k == kk) for kk in kinds[1:]]

    X0 = np.array([base(x, y0) for x, y0, *_ in rows])
    w0, ll0 = logit(X0, Y)
    res = {}
    for name, v in (("all_incidents", n_all), ("street_crime", n_st)):
        f = np.log1p(v)
        f = (f - f.mean()) / f.std()
        w1, ll1 = logit(np.c_[X0, f], Y)
        lr = 2 * (ll1 - ll0)
        res[name] = {"auc_alone": auc(v, Y), "odds_ratio_per_sd_given_size_age_trade": round(float(np.exp(w1[-1])), 2),
                     "likelihood_ratio": round(lr, 2), "significant_at_5pct": bool(lr > 3.84)}
    out = {"_meta": {"what": __doc__.strip().split("\n\n")[0], "incidents": len(inc), "spells": len(rows),
                     "radius_m": RADIUS, "label": "Both inputs are GOVERNMENT DATA (Niagara Regional Police; Niagara Region)."},
           "by_district": by_d,
           "district_rank_correlation_street_crime_vs_excess_closures": round(rho, 2),
           "site_level_2022_2025": res}
    (ROOT / "docs" / "crime_check.json").write_text(json.dumps(out, indent=1))
    for d, v in by_d.items():
        print(f"{d[:58]:58s} biz {v['businesses_2025']:4d} incidents/100 {v['incidents_per_100_businesses']:5.1f} street/100 {v['street_crime_per_100_businesses']:5.1f} "
              f"closure {v['closure_rate_2022_2025']} vs mix {v['closures_vs_business_mix']}")
    print("district rank correlation", round(rho, 2))
    print("site level", res)
    return out


if __name__ == "__main__":
    main()
