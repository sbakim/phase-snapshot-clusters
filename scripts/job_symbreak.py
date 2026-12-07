"""Symmetry breaking of the balanced two-cluster state (b=2, gamma=0.5).
(1) First-harmonic gain G(K) = R1(r1=delta, r2=r2bal, p=0.5)/delta, delta = 1e-3 and 3e-3, where R1 is the self-consistent first harmonic
    produced by a small first-harmonic field with the bistable locked oscillators split equally (p = 0.5); G > 1 means the balanced state
    feeds a first-harmonic perturbation back with gain above one, so a symmetry-broken stationary branch with p = 0.5 exists.
(2) Symmetry-broken stationary states with p = 0.5 (r1 > 0) for K between K2c and the gain crossing.
(3) r1 of stationary states at K = 0.55 against the bistable split p near 0.5.
(4) Folds of partially one-sided families p = 0.75 and 0.9 (continuation in r1, solving for K and r2)."""
import numpy as np, json, sys
from scipy.optimize import fsolve, brentq
sys.path.insert(0, ".")
from job_selfconsistency import averages
out = {}
G = []
for K in np.round(np.arange(0.505, 1.001, 0.025), 4):
    r2b = np.sqrt(1 - 0.5 / K)
    g = [averages(d, r2b, K, 0.5)[0].real / d for d in (1e-3, 3e-3)]
    G.append((float(K), float(g[0]), float(g[1]))); print("gain", K, np.round(g, 4), flush=True)
out["gain"] = G
br = []
for K in np.round(np.arange(0.51, 0.70, 0.01), 3):
    best = None
    for x0 in (0.01, 0.03, 0.08):
        f = lambda y: [averages(y[0], y[1], K, 0.5)[0].real - y[0], averages(y[0], y[1], K, 0.5)[1].real - y[1]]
        sol, info, ier, msg = fsolve(f, [x0, np.sqrt(1 - 0.5 / K)], full_output=True, xtol=1e-9)
        if ier == 1 and sol[0] > 2e-3 and max(abs(np.array(f(sol)))) < 1e-6: best = sol; break
    br.append((float(K), float(best[0]) if best is not None else 0.0, float(best[1]) if best is not None else float(np.sqrt(1 - 0.5 / K))))
    print("broken branch", K, br[-1], flush=True)
out["broken_p05"] = br
fam = []; x = None
for p in (0.6, 0.55, 0.53, 0.52, 0.51, 0.505, 0.5):
    K = 0.55; f = lambda y: [averages(y[0], y[1], K, p)[0].real - y[0], averages(y[0], y[1], K, p)[1].real - y[1]]
    starts = ([x] if x is not None else []) + [[0.2, 0.4], [0.1, 0.35], [0.03, 0.31]]
    for s0 in starts:
        sol, info, ier, msg = fsolve(f, s0, full_output=True, xtol=1e-9)
        if ier == 1 and max(abs(np.array(f(sol)))) < 1e-6 and sol[0] > 1e-3: break
    z1, z2, sp, fl = averages(sol[0], sol[1], K, p, True); x = sol
    fam.append((p, float(sol[0]), float(sol[1]), float(sp), float(fl), bool(ier == 1))); print("family K=0.55", fam[-1], flush=True)
out["family_K055"] = fam
folds = {}
for p in (0.9, 0.75):
    cur = []; x = np.array([0.40, 0.30])
    for r1 in np.linspace(0.45, 0.03, 15):
        f = lambda y: [averages(r1, y[1], y[0], p)[0].real - r1, averages(r1, y[1], y[0], p)[1].real - y[1]]
        sol, info, ier, msg = fsolve(f, x, full_output=True, xtol=1e-8)
        if ier == 1: x = sol; cur.append((float(r1), float(sol[0]), float(sol[1])))
        print("fold p", p, r1, np.round(sol, 4), ier == 1, flush=True)
    folds[str(p)] = cur
out["folds"] = folds
json.dump(out, open("out/symbreak.json", "w"), indent=1)
