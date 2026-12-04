"""How spread out are simulated sales among independent businesses, against Statistics Canada's small businesses?

For each trade: the simulated 2025 sales of open, independent (non-chain) businesses in the default-scenario engine
run (build/city_2025/parking_check_revenue.csv), their 25th, 50th and 75th percentiles and total, against Statistics
Canada's Financial Performance Data for Ontario urban small businesses (data/business_revenue_benchmarks.csv:
revenue quartile cut-offs and average; businesses with $30,000 to $5 million revenue; government data).

Limits: Statistics Canada's figures cover every small business, including tiny home-based ones the map misses, and
none over $5 million; the city's mapped independents should sit somewhat above them, not far below or many times over.
Trades led by large stores (clothing, general merchandise) are reported but not judged.

Run from prep/: python3 -m nfprep.sales_spread_check     Writes docs/sales_spread_check.json.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CITY = ROOT / "build" / "city_2025"
TRADES = {"722": ("Restaurants, cafes and bars", {"restaurant", "fast_food", "cafe", "bar_pub", "nightlife"}, True),
          "445": ("Food stores", {"grocery_food"}, True),
          "812": ("Personal services (hair, nails, spas)", {"personal_services"}, True),
          "811": ("Vehicle repair", {"auto_service"}, True),
          "459": ("Other retail (gifts, hobby, souvenirs)", {"retail_other", "souvenir_gift", "craft", "pet", "tobacco_cannabis"}, False),
          "458": ("Clothing", {"apparel"}, False)}


def q(v, p):
    return round(v[int(p * (len(v) - 1))]) if v else None


def main():
    rev = {r["business"]: float(r["revenue"]) for r in csv.DictReader(open(CITY / "parking_check_revenue.csv"))}
    bm = {r["naics"]: r for r in csv.DictReader(open(ROOT / "data" / "business_revenue_benchmarks.csv"))}
    biz = list(csv.DictReader(open(CITY / "businesses.csv")))
    out = {"_meta": {"what": __doc__.strip().split("\n\n")[0],
                     "rule": "judged trades pass if the simulated median is within half to twice Statistics Canada's median"}, "trades": {}}
    for code, (label, cats, judged) in TRADES.items():
        v = sorted(rev.get(b["business_id"], 0.0) for b in biz
                   if b["sim_category"] in cats and not b["brand"] and not b["closed_from"])
        s = bm[code]
        med = q(v, 0.5)
        ratio = round(med / float(s["median_cutoff"]), 2) if med else None
        out["trades"][code] = {"label": label, "n": len(v),
                               "simulated": {"p25": q(v, 0.25), "median": med, "p75": q(v, 0.75), "mean": round(sum(v) / max(1, len(v))),
                                             "zero_sales": sum(x == 0 for x in v), "total": round(sum(v))},
                               "statcan_ontario_small": {"p25": float(s["q1_q2_cutoff"]), "median": float(s["median_cutoff"]),
                                                         "p75": float(s["q3_q4_cutoff"]), "mean": float(s["avg_revenue"])},
                               "median_ratio": ratio, "judged": judged,
                               "pass": (0.5 <= ratio <= 2.0) if (judged and ratio) else None}
    (ROOT / "docs" / "sales_spread_check.json").write_text(json.dumps(out, indent=1))
    for code, t in out["trades"].items():
        print(f"{code} {t['label'][:32]:32s} n={t['n']:4d} sim {t['simulated']['p25']}/{t['simulated']['median']}/{t['simulated']['p75']} "
              f"StatCan {t['statcan_ontario_small']['p25']:.0f}/{t['statcan_ontario_small']['median']:.0f}/{t['statcan_ontario_small']['p75']:.0f} "
              f"ratio {t['median_ratio']} {'PASS' if t['pass'] else 'FAIL' if t['pass'] is False else '(not judged)'}")
    return out


if __name__ == "__main__":
    main()
