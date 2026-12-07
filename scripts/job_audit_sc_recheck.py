"""Re-solves the equal-split states for which fsolve returned ier = 5 with Levenberg-Marquardt, and compares the one-sided
family of the 3000-quantile solver (selfconsistency_v2.json) with that of sc_accurate.py (audit_sc.json). Writes audit_sc_recheck.json.
Run from work/audit (after job_audit_sc.py); reads ../rev/out/selfconsistency_v2.json."""
import sys, os, json, numpy as np, warnings; warnings.filterwarnings("ignore")
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import sc_accurate as S
from scipy.optimize import root
d = json.load(open(os.path.join(here, "audit_sc.json")))
chk = []
for row in d["symbreak_equal_split"]:
    if row["ier"] != 5: continue
    K = row["K"]
    f = lambda y: np.array([np.log(S.Rm(np.exp(y[0]), y[1], K, 0.5, ms=(1,))[0]) - y[0], S.Rm(np.exp(y[0]), y[1], K, 0.5, ms=(2,))[0] - y[1]])
    sol = root(f, [np.log(row["r1"]) + 0.3, row["r2"] + 1e-3], method="lm", options=dict(xtol=1e-14, ftol=1e-14))
    r1 = float(np.exp(sol.x[0])); chk.append(dict(K=K, r1_hybr=row["r1"], r1_lm=r1, rel_diff=abs(r1 - row["r1"]) / row["r1"], max_res=float(np.abs(sol.fun).max()), success=bool(sol.success)))
    print(chk[-1])
old = json.load(open(os.path.join(here, "..", "rev", "out", "selfconsistency_v2.json")))["curve"]
new = np.array([(c[0], c[1], c[2]) for c in d["families"]["1.0"]["curve"] if c[4] == 1 and c[3] < 1e-10])
o = np.array(old); m = (o[:, 0] <= new[:, 0].max()) & (o[:, 0] >= new[:, 0].min()); idx = np.argsort(new[:, 0])
Kn = np.interp(o[m, 0], new[idx, 0], new[idx, 1]); r2n = np.interp(o[m, 0], new[idx, 0], new[idx, 2])
json.dump(dict(ier5_recheck=chk, fig3_curve_max_dK=float(np.abs(Kn - o[m, 1]).max()), fig3_curve_max_dr2=float(np.abs(r2n - o[m, 2]).max()), n_points=int(m.sum())),
          open(os.path.join(here, "audit_sc_recheck.json"), "w"), indent=1)
