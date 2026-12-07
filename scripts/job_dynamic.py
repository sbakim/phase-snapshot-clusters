"""All 80 three-harmonic coupling functions (same seed and protocol as before), final states kept.
Reference count: von Mises KDE (concentration 60), peaks holding >= 5% of the mass between minima
(independent of the graph). Uneven subset: reference count >= 2 and peak spacing deviating > 20 deg
from equal spacing, measured on the KDE peak positions. Methods at N=200 with alpha = 0.05:
harmonic scan, calibrated graph (mean-degree gate, with and without the dense rule), and the
von Mises mixture with a calibrated BIC gain."""
import numpy as np, json, time, os, sys
sys.path.insert(0, "."); sys.path.insert(0, "../stage3")
import common as C, dyn_helpers as H

T2 = 2 * np.pi; N = 200; ALPHA = 0.05
grid = np.linspace(0, T2, 1440, endpoint=False)

def kde_reference(th, conc=60.0, frac=0.05):
    f = np.exp(conc * (np.cos(grid[:, None] - th[None, :]) - 1)).sum(1)
    mins = np.where((f <= np.roll(f, 1)) & (f < np.roll(f, -1)))[0]
    if len(mins) == 0:
        return 1, [float(grid[np.argmax(f)])]
    peaks = []
    for a, b in zip(mins, np.r_[mins[1:], mins[0]]):
        lo, hi = grid[a], grid[b]
        width = (hi - lo) % T2 if b != a else T2
        inside = ((th - lo) % T2) < width
        if inside.mean() >= frac:
            seg = (np.arange(a, a + ((b - a) % len(grid) or len(grid)))) % len(grid)
            peaks.append(float(grid[seg[np.argmax(f[seg])]]))
    return max(len(peaks), 1), sorted(peaks)

T0 = time.time()
rng = np.random.default_rng(42)
states = []
for trial in range(80):
    coef = [(1.0, rng.uniform(-np.pi / 2, np.pi / 2)), (rng.uniform(0, 3), rng.uniform(-np.pi, np.pi)), (rng.uniform(0, 3), rng.uniform(-np.pi, np.pi))]
    th = H.simulate3(N, 0.02, 2.0, coef, rng.uniform(0, T2, N), seed=trial)
    states.append(dict(trial=trial, coef=[list(c) for c in coef], theta=th.tolist()))
print("simulated", f"{time.time()-T0:.0f}s", flush=True)

eps = C.eps_null(N, ALPHA); gate = C.meandeg_gate(N, eps, ALPHA); dense = C.dense_threshold(N, eps, ALPHA)
crng = np.random.default_rng(7)
mix_thr = float(np.quantile([C.mixture_bic_gain(crng.uniform(0, T2, N), rng=crng)[0] for _ in range(500)], 1 - ALPHA))
print("eps", round(eps, 4), "gate", round(gate, 3), "dense", dense, "mix_thr", round(mix_thr, 2), f"{time.time()-T0:.0f}s", flush=True)

for s in states:
    th = np.array(s["theta"])
    ref, peaks = kde_reference(th)
    if ref >= 2:
        sp = np.rad2deg(np.diff(np.r_[peaks, peaks[0] + T2]))
        s["ref_dev"] = float(np.max(np.abs(sp - 360 / ref)))
        s["ref_seps"] = sp.tolist()
    else:
        s["ref_dev"] = 0.0
    s["ref"] = ref
    s["harmonic"] = C.harmonic_count(th, ALPHA)
    s["rm"] = C.rm(th).tolist()
    s["graph_md"] = C.graph_count(th, eps, gate)
    s["graph_md_dense"] = C.graph_count(th, eps, gate, dense=dense)
    g, k = C.mixture_bic_gain(th, rng=crng); s["mix"] = 0 if g <= mix_thr else k
uneven = [s for s in states if s["ref"] >= 2 and s["ref_dev"] > 20]
summary = {}
for subset, ss in (("all", states), ("uneven", uneven), ("even_or_single", [s for s in states if s not in uneven])):
    summary[subset] = dict(n=len(ss), **{m: int(sum(s[m] == s["ref"] for s in ss)) for m in ("harmonic", "graph_md", "graph_md_dense", "mix")})
print(json.dumps(summary), flush=True)
print("ref count distribution:", {c: sum(s["ref"] == c for s in states) for c in range(1, 7)})
os.makedirs("out", exist_ok=True)
json.dump(dict(eps=eps, gate=gate, dense=dense, mix_thr=mix_thr, summary=summary, states=states), open("out/dynamic_rev.json", "w"))
