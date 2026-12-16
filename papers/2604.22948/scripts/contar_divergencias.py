import json, sys, math
d = json.load(open(sys.argv[1]))
for k, rows in d["raw"].items():
    v = [r["res"]["100000"]["mse_mean_dim"] for r in rows]
    bad = sum(1 for x in v if not math.isfinite(x) or x > 1e3)
    good = sorted(x for x in v if math.isfinite(x) and x <= 1e3)
    med = good[len(good)//2] if good else None
    print(f"{k:10s} divergentes={bad}/{len(v)}  mediana_no_div={med}")
