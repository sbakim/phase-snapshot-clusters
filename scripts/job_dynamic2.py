"""Round 2 for the 80 dynamical states: (1) add the two KDE counters, calibrated at N=200 on 1000 uniform snapshots;
(2) robustness of the reference count (concentration 30/60/120, minimum mass 0.03/0.05/0.10);
(3) stationarity: re-simulate every state to t=100 (same coupling, initial phases and frequencies) and compare counts with t=120."""
import numpy as np, json, time, os, sys
sys.path.insert(0, "."); sys.path.insert(0, "../stage3")
import common as C, dyn_helpers as H
from job_dynamic_ref import kde_reference
T2 = 2 * np.pi; N = 200; ALPHA = 0.05; T0 = time.time()
d = json.load(open("out/dynamic_rev.json")); st = d["states"]; eps = d["eps"]; gate = d["gate"]
crng = np.random.default_rng(11)
cal = []
for _ in range(1000):
    th = crng.uniform(0, T2, N); c = C.lcv_concentration(th)
    cal.append((C.kde_density(th, 1 / eps ** 2).max(), C.kde_density(th, c).max()))
cal = np.array(cal); thr_eps, thr_lcv = np.quantile(cal[:, 0], 1 - ALPHA), np.quantile(cal[:, 1], 1 - ALPHA)
fresh = []
for _ in range(1000):
    th = crng.uniform(0, T2, N)
    fresh.append((C.kde_peaks(C.kde_density(th, 1 / eps ** 2), thr_eps) > 0, C.kde_peaks(C.kde_density(th, C.lcv_concentration(th)), thr_lcv) > 0))
size = np.array(fresh).mean(0); print("KDE sizes", size, f"{time.time()-T0:.0f}s", flush=True)
for s in st:
    th = np.array(s["theta"])
    s["H_eps"] = C.kde_peaks(C.kde_density(th, 1 / eps ** 2), thr_eps)
    s["H_lcv"] = C.kde_peaks(C.kde_density(th, C.lcv_concentration(th)), thr_lcv)
    s["ref_grid"] = {f"{c}_{f}": kde_reference(th, conc=c, frac=f)[0] for c in (30, 60, 120) for f in (0.03, 0.05, 0.10)}
methods = ("harmonic", "H_eps", "H_lcv", "mix", "graph_md", "graph_md_dense")
def uneven(s, key=None):
    return s["ref"] >= 2 and s["ref_dev"] > 20
un = [s for s in st if uneven(s)]; ev = [s for s in st if not uneven(s)]
summary = {sub: dict(n=len(ss), **{m: int(sum(s[m] == s["ref"] for s in ss)) for m in methods}) for sub, ss in (("uneven", un), ("other", ev))}
print(json.dumps(summary), flush=True)
# robustness: agreement with each alternative reference, on the states that are unequally spaced under the main reference
rob = {}
for key in st[0]["ref_grid"]:
    rob[key] = {m: int(sum(s[m] == s["ref_grid"][key] for s in un)) for m in methods}
print("robustness", json.dumps(rob), flush=True)
# stationarity: replay the rng of job_dynamic.py to recover initial phases
rng = np.random.default_rng(42); stat = []
for trial in range(80):
    coef = [(1.0, rng.uniform(-np.pi / 2, np.pi / 2)), (rng.uniform(0, 3), rng.uniform(-np.pi, np.pi)), (rng.uniform(0, 3), rng.uniform(-np.pi, np.pi))]
    th0 = rng.uniform(0, T2, N)
    assert np.allclose([c for pair in coef for c in pair], [c for pair in st[trial]["coef"] for c in pair])
    th100 = H.simulate3(N, 0.02, 2.0, coef, th0, T=100.0, seed=trial)
    th120 = np.array(st[trial]["theta"])
    stat.append(dict(trial=trial, ref100=kde_reference(th100)[0], ref120=st[trial]["ref"],
                     graph100=C.graph_count(th100, eps, gate), graph120=st[trial]["graph_md"]))
print("stationarity: ref same in", sum(x["ref100"] == x["ref120"] for x in stat), "/80; graph same in", sum(x["graph100"] == x["graph120"] for x in stat), "/80", f"{time.time()-T0:.0f}s", flush=True)
json.dump(dict(thr_eps=thr_eps, thr_lcv=thr_lcv, kde_size=size.tolist(), summary=summary, robustness=rob, stationarity=stat,
               per_state=[{k: s[k] for k in ("trial", "ref", "ref_dev", "H_eps", "H_lcv", "ref_grid")} for s in st]),
          open("out/dynamic_rev2.json", "w"), default=float)
