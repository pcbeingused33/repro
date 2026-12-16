import json, sys, statistics as st
r = json.load(open(sys.argv[1]))
for a, n in [(3.0, 100000), (1.53, 4000)]:
    rows = [x for x in r if x["alpha"] == a]
    u = [x["ula"]["first_cross_x>0"] for x in rows]; s = [x["sr"]["first_cross_x>0"] for x in rows]
    print(f"alpha={a} N={n}: ULA escapa en {sum(v is not None for v in u)}/10 semillas; SR-ULA escapa en {sum(v is not None for v in s)}/10")
    sv = sorted(v for v in s if v is not None)
    print("  SR primer cruce x>0:", sv, " mediana:", st.median(sv) if sv else None)
    print("  SR en [1k,3k]:", sum(1 for v in sv if 1000 <= v <= 3000), " <=3k:", sum(1 for v in sv if v <= 3000))
    print("  SR escapa antes que ULA (o ULA no escapa):", sum(1 for a_, b_ in zip(u, s) if b_ is not None and (a_ is None or b_ < a_)))
    print("  |theta_N| SR:", [round(x["sr"]["theta_final_norm"], 3) for x in rows])
    print("  frac_right SR:", [round(x["sr"]["frac_right"], 2) for x in rows], " (verdad ~0.195)")
    print("  frac_right ULA:", [round(x["ula"]["frac_right"], 2) for x in rows])
    print("  media x1 SR:", [round(x["sr"]["mean"][0], 2) for x in rows], " (verdad -1.2)")
