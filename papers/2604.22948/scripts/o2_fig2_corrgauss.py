"""O2: Figure 2 top row (correlated Gaussian D=10) with the paper's stated hyper-parameters,
using the repo's samplers/potentials unchanged. Written by the reproducer (not repo code)."""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, "/work")
from potentials import CorrelatedGaussian
from samplers import MALA, HMC, ScoreTiltedMCMC, ScoreTiltedHMC

NREP = int(sys.argv[1]) if len(sys.argv) > 1 else 30
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
MALA_STEP = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01
OUT = sys.argv[4] if len(sys.argv) > 4 else "/work/.home/o2.json"
L = int(sys.argv[5]) if len(sys.argv) > 5 else 10
COV = sys.argv[6] if len(sys.argv) > 6 else "repo"  # "repo" = equicorrelated (potentials.py); "toeplitz" = paper Eq. (83)

def make_target():
    t = CorrelatedGaussian(dim=10, rho=0.9)
    if COV == "toeplitz":
        idx = np.arange(10)
        t.cov = 0.9 ** np.abs(idx[:, None] - idx[None, :])
        t.inv_cov = np.linalg.inv(t.cov)
        _, logdet = np.linalg.slogdet(t.cov)
        t.log_norm_const = -0.5 * (logdet + 10 * np.log(2 * np.pi))
    return t
ALPHAS = [0.0, 0.01, 0.1, 1.0, 2.0, 5.0]
TOTAL = 100_000; BURN_FRAC = 0.3; HMC_STEP = 0.2
CHECK = [40_000, 60_000, 80_000, 100_000]  # gradient-eval budget checkpoints

def run(task):
    alg, alpha, seed, x0 = task
    tgt = make_target()
    rng = np.random.default_rng(seed)
    x0 = np.asarray(x0)
    if alg == "MALA":
        n = TOTAL
        s = MALA(tgt, step_size=MALA_STEP, rng=rng) if alpha == 0 else ScoreTiltedMCMC(
            tgt, step_size=MALA_STEP, alpha=alpha, theta_step=1.0, use_shifted_gradient=True, rng=rng)
        per = 1
    else:
        n = TOTAL // L
        s = HMC(tgt, step_size=HMC_STEP, n_leapfrog=L, rng=rng) if alpha == 0 else ScoreTiltedHMC(
            tgt, step_size=HMC_STEP, alpha=alpha, theta_step=1.0, n_leapfrog=L, use_shifted_gradient=True, rng=rng)
        per = L
    burn = int(round(BURN_FRAC * n))
    samples, d = s.run(x0, n_steps=n, burn_in=burn)
    cs = np.cumsum(samples, axis=0)
    res = {}
    for c in CHECK:
        k = c // per - burn
        m = cs[k - 1] / k
        res[c] = {"mse_mean_dim": float(np.mean(m**2)), "mse_sum": float(np.sum(m**2))}
    return alg, alpha, res, d.acceptance_rate, d.runtime

if __name__ == "__main__":
    t0 = time.time()
    print(f"config: nrep={NREP} mala_step={MALA_STEP} hmc_step={HMC_STEP} L={L} cov={COV}", flush=True)
    tgt = make_target()
    x0s = np.random.default_rng(2026032701).multivariate_normal(np.zeros(10), tgt.cov, size=NREP)
    seeds = [int(s) for s in np.random.default_rng(20260327).integers(0, 2**32 - 1, size=NREP)]
    tasks = [(alg, a, seeds[r], x0s[r].tolist()) for alg in ["HMC", "MALA"] for a in ALPHAS for r in range(NREP)]
    out = {}
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        for alg, a, res, acc, rt in ex.map(run, tasks, chunksize=2):
            out.setdefault(f"{alg}|{a}", []).append({"res": res, "acc": acc, "rt": rt})
    summary = {}
    for key, rows in out.items():
        summ = {"n": len(rows), "acc": float(np.mean([r["acc"] for r in rows])), "runtime": float(np.mean([r["rt"] for r in rows]))}
        for c in CHECK:
            v = np.array([r["res"][c]["mse_mean_dim"] for r in rows]); w = np.array([r["res"][c]["mse_sum"] for r in rows])
            summ[c] = {"mse_mean_dim": float(v.mean()), "ci95": float(1.96 * v.std() / np.sqrt(len(v))), "mse_sum": float(w.mean())}
        summary[key] = summ
        print(f"{key:12s} n={summ['n']} acc={summ['acc']:.3f} rt={summ['runtime']:.1f}s  "
              + "  ".join(f"{c//1000}k:{summ[c]['mse_mean_dim']:.2e}±{summ[c]['ci95']:.1e}" for c in CHECK)
              + f"  sum@100k:{summ[100000]['mse_sum']:.2e}", flush=True)
    json.dump({"mala_step": MALA_STEP, "L": L, "cov": COV, "nrep": NREP, "summary": summary, "raw": out}, open(OUT, "w"))
    print(f"total wall {time.time()-t0:.0f}s")
