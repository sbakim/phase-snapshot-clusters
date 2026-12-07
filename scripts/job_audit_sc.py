"""Audit of stationary self-consistent states with the accurate solver (sc_accurate.py). Writes audit_sc.json.
(0) checks: balanced branch residuals, one-sided state at K=0.40, outer-quadrature convergence (panel width halved);
(1) gain G(K, delta) = R1(delta, r2_bal, K, p=0.5)/delta and the predicted log coefficient K g(K b r2)/2;
(2) equal-split symmetry-broken states (p=0.5): r1 > 0 solving both conditions, solved in log r1, K=0.52..0.75;
(3) the 55% split at K=0.55;
(4) one-sided family p=1: K(r1) along the branch and the fold by bounded minimization; partial families p=0.9, 0.75."""
import numpy as np, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.optimize import fsolve, minimize_scalar
import sc_accurate as S
out = {}; t0 = time.time()

def solve(f, x0):
    sol, info, ier, msg = fsolve(f, x0, full_output=True, xtol=1e-13)
    return sol, float(np.max(np.abs(f(sol)))), int(ier)

# (0)
chk = {}
chk["balanced"] = [(K, float(abs(S.Rm(0.0, np.sqrt(1 - 0.5 / K), K, 0.5)[1] - np.sqrt(1 - 0.5 / K)))) for K in (0.52, 0.55, 0.6, 0.7, 0.9)]
sol, res, ier = solve(lambda y: S.Rm(y[0], y[1], 0.40, 1.0) - y, [0.382, 0.269]); chk["onesided_K040"] = (list(map(float, sol)), res, ier)
R_a = S.Rm(1e-6, np.sqrt(1 - 0.5 / 0.55), 0.55, 0.5)
edges = np.arange(np.log(1e-13), np.log(1e7) + 1e-9, 0.25); gx, gw = np.polynomial.legendre.leggauss(60)
saveN, saveW = S.S_NODES, S.S_WEIGHTS
S.S_NODES = np.concatenate([0.5 * (b - a) * gx + 0.5 * (a + b) for a, b in zip(edges[:-1], edges[1:])])
S.S_WEIGHTS = np.concatenate([0.5 * (b - a) * gw for a, b in zip(edges[:-1], edges[1:])])
R_b = S.Rm(1e-6, np.sqrt(1 - 0.5 / 0.55), 0.55, 0.5); S.S_NODES, S.S_WEIGHTS = saveN, saveW
chk["quadrature_refinement_rel_change_R1"] = float(abs(R_a[0] - R_b[0]) / abs(R_b[0]))
out["checks"] = chk; print("checks", chk, f"{time.time()-t0:.1f}s", flush=True)

# (1)
deltas = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]; rows = []
for K in np.round(np.arange(0.51, 0.751, 0.02), 3):
    r2 = np.sqrt(1 - 0.5 / K); G = [float(S.Rm(d, r2, K, 0.5, ms=(1,))[0] / d) for d in deltas]
    c_pred = K * S.g(K * S.B * r2) / 2; c_num = (G[-1] - G[-2]) / np.log(10)
    G0 = G[-1] - c_pred * np.log(1 / deltas[-1])
    rows.append(dict(K=float(K), G=G, c_pred=float(c_pred), c_num=float(c_num), G0=float(G0)))
    print("gain", K, np.round(G, 4), "c", round(c_pred, 6), round(c_num, 6), flush=True)
out["gain"] = dict(deltas=deltas, rows=rows)

# (2)
sb = []; x = None
for K in (0.52, 0.53, 0.55, 0.58, 0.60, 0.62, 0.65, 0.70, 0.75):
    r2b = np.sqrt(1 - 0.5 / K); row = next(r for r in rows if abs(r["K"] - K) < 1e-9) if any(abs(r["K"] - K) < 1e-9 for r in rows) else None
    G0 = row["G0"] if row else None; c = K * S.g(K * S.B * r2b) / 2
    guess = np.exp(-(1 - G0) / c) if G0 is not None else (0.02 if K < 0.56 else 1e-3)
    guess = min(max(guess, 1e-12), 0.1)
    f = lambda y: np.array([np.log(S.Rm(np.exp(y[0]), y[1], K, 0.5, ms=(1,))[0]) - y[0], S.Rm(np.exp(y[0]), y[1], K, 0.5, ms=(2,))[0] - y[1]])
    sol, res, ier = solve(f, [np.log(guess), r2b])
    r1 = float(np.exp(sol[0])); R = S.Rm(r1, sol[1], K, 0.5)
    sb.append(dict(K=K, r1=r1, r2=float(sol[1]), r2_bal=float(r2b), rel_res_R1=float(abs(R[0] - r1) / r1), res_R2=float(abs(R[1] - sol[1])), ier=ier,
                   r1_fixed_r2_estimate=float(guess)))
    print("symbreak", sb[-1], flush=True)
out["symbreak_equal_split"] = sb

# (3)
sol, res, ier = solve(lambda y: S.Rm(abs(y[0]), y[1], 0.55, 0.55) - np.array([abs(y[0]), y[1]]), [0.13, 0.30])
out["split55_K055"] = dict(r1=float(abs(sol[0])), r2=float(sol[1]), res=res, ier=ier); print("split55", out["split55_K055"], flush=True)

# (4)
def K_of_r1(r1, p, x0):
    f = lambda y: np.array([S.Rm(r1, y[1], y[0], p)[0] - r1, S.Rm(r1, y[1], y[0], p)[1] - y[1]])
    return solve(f, x0)
fam = {}
for p in (1.0, 0.9, 0.75):
    curve = []; x = np.array([0.40, 0.27]) if p == 1.0 else np.array([0.42, 0.30])
    for r1 in np.r_[np.linspace(0.40, 0.04, 37), [0.03, 0.02, 0.015, 0.01]]:
        sol, res, ier = K_of_r1(r1, p, x); curve.append((float(r1), float(sol[0]), float(sol[1]), res, ier))
        if ier == 1 and res < 1e-10: x = sol
    ok = [c for c in curve if c[4] == 1 and c[3] < 1e-10]
    i = int(np.argmin([c[1] for c in ok])); lo = ok[max(i - 1, 0)][0]; hi = ok[min(i + 1, len(ok) - 1)][0]
    xs = np.array(ok[i][1:3])
    best = minimize_scalar(lambda r1: K_of_r1(r1, p, xs)[0][0], bounds=(min(lo, hi), max(lo, hi)), method="bounded", options=dict(xatol=1e-7))
    sol, res, ier = K_of_r1(best.x, p, xs)
    fam[str(p)] = dict(curve=curve, fold=dict(r1=float(best.x), K=float(sol[0]), K_over_K2c=float(sol[0] / 0.5), r2=float(sol[1]), residual=res, ier=ier),
                       small_end=[c for c in ok if c[0] <= 0.02])
    print("family", p, fam[str(p)]["fold"], "small end", [(round(c[0], 3), round(c[1], 5)) for c in ok if c[0] <= 0.03], f"{time.time()-t0:.0f}s", flush=True)
out["families"] = fam
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "audit_sc.json"), "w"), indent=1)
print("done", f"{time.time()-t0:.0f}s")
