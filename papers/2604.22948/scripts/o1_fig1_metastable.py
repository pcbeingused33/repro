"""O1: Figure 1 / Appendix A metastable demo, using the repo's simulate_langevin unchanged,
with the Appendix-A hyper-parameters (alpha=3, N=100k) and the repo-script ones (alpha=1.53, N=4k).
Written by the reproducer (not repo code)."""
import sys, json, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, "/work/experiments")
from figure1_metastable_demo import simulate_langevin, mixture_logp_grad_hess, comps

def first_cross(traj, thr=0.0):
    idx = np.nonzero(traj[:, 0] > thr)[0]
    return int(idx[0]) if idx.size else None

def job(args):
    seed, alpha, n = args
    out = {"seed": seed, "alpha": alpha, "n": n}
    for adaptive in (False, True):
        tr, th = simulate_langevin(n, 0.01, seed=seed, adaptive=adaptive, alpha=alpha, gamma=0.01)
        _, s, _ = mixture_logp_grad_hess(tr[-2000:], comps)
        k = "sr" if adaptive else "ula"
        out[k] = {
            "first_cross_x>0": first_cross(tr),
            "first_cross_x>1": first_cross(tr, 1.0),
            "frac_right": float(np.mean(tr[1:, 0] > 0)),
            "mean": tr[1:].mean(0).tolist(),
            "theta_final_norm": float(np.linalg.norm(th[-1])),
            "score_norm_median_last2k": float(np.median(np.linalg.norm(s, axis=1))),
            "theta_norm_at": {str(m): float(np.linalg.norm(th[m])) for m in (1000, 2000, 3000) if m <= n},
        }
    return out

if __name__ == "__main__":
    t0 = time.time()
    tasks = [(s, 3.0, 100_000) for s in range(1, 11)] + [(s, 1.53, 4000) for s in range(1, 11)]
    res = []
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv) > 1 else 2) as ex:
        for r in ex.map(job, tasks):
            res.append(r)
            u, a = r["ula"], r["sr"]
            print(f"alpha={r['alpha']} N={r['n']} seed={r['seed']:2d} | ULA cross>0={u['first_cross_x>0']} frac_right={u['frac_right']:.3f} "
                  f"| SR cross>0={a['first_cross_x>0']} cross>1={a['first_cross_x>1']} frac_right={a['frac_right']:.3f} "
                  f"mean=({a['mean'][0]:.2f},{a['mean'][1]:.2f}) |theta_N|={a['theta_final_norm']:.3f} med|s|={a['score_norm_median_last2k']:.2f}", flush=True)
    json.dump(res, open("/work/.home/o1.json", "w"))
    print(f"total wall {time.time()-t0:.0f}s")
