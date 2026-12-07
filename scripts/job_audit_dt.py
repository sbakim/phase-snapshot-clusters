"""Time-step and protocol robustness checks (biharmonic b=2, gamma=0.5 unless stated). Writes audit_dt.json.
A relaxation from full synchrony (N=9600, regular frequencies), K=0.38, 0.40, dt=0.02 vs 0.01, T=300, average over last 100.
B imbalance at K=0.55 (N=9600, controlled start q=0.49): regular dt=0.02 vs 0.01; random sample 0 with and without clipping |omega|<=25.
C growth rate of |Z2| from the prepared start (N=20000), K=0.55, 0.65, 0.75, dt=0.02 vs 0.01.
D false alarms at K=0.4, b=2 (N=500, 20 runs, 10 snapshots in 50<t<=100): dt=0.05 vs 0.025, graph gate as in the benchmark.
E down sweep from the one-sided state near the fold (N=9600): 150 vs 300 time units per coupling, K=0.44..0.34.
F 20 three-harmonic states (N=200): graph and density-reference counts at t=300 with dt=0.01 vs the stored dt=0.02 counts."""
import numpy as np, json, time, sys, os
here = os.path.dirname(os.path.abspath(__file__)); rev = os.path.join(here, "..", "rev")
sys.path.insert(0, rev); sys.path.insert(0, os.path.join(here, "..", "stage3"))
import common as C
from job_dynamic_ref import kde_reference
G, B = 0.5, 2.0; T2 = 2 * np.pi; t0 = time.time(); out = {}
def det_freqs(N): return G * np.tan(np.pi * (np.arange(1, N + 1) - 0.5) / N - np.pi / 2)
def integ(th, om, K, T, dt, b=B, rec=None):
    def dv(t):
        e = np.exp(1j * t); z1 = e.mean(); z2 = (e * e).mean()
        return om + K * (np.imag(z1 * np.conj(e)) + b * np.imag(z2 * np.conj(e) ** 2))
    n = int(round(T / dt)); hist = []
    for s in range(n):
        k1 = dv(th); k2 = dv(th + .5 * dt * k1); k3 = dv(th + .5 * dt * k2); k4 = dv(th + dt * k3); th = th + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if rec is not None and (s + 1) % rec == 0:
            e = np.exp(1j * th); hist.append(((s + 1) * dt, abs(e.mean()), abs((e * e).mean())))
    return th, np.array(hist)
# A
N = 9600; om = det_freqs(N); A = []
for K in (0.38, 0.40):
    for dt in (0.02, 0.01):
        _, h = integ(np.zeros(N), om, K, 300.0, dt, rec=int(round(1 / dt)))
        m = h[:, 0] > 200; A.append((K, dt, float(h[m, 1].mean()), float(h[m, 2].mean()))); print("A", A[-1], f"{time.time()-t0:.0f}s", flush=True)
out["A_relax"] = A
# B
sys.argv = ["x", "9600"]; src = open(os.path.join(rev, "job_imbalance2.py")).read().split("res = []")[0]; g = {}; exec(src, g)
Bres = []
for label, dt, clip in (("regular", 0.02, None), ("regular", 0.01, None), ("random0", 0.02, None), ("random0", 0.02, 25.0)):
    omB = g["det_freqs"](N) if label == "regular" else G * np.random.default_rng(1000).standard_cauchy(N)
    if clip: omB = np.clip(omB, -clip, clip)
    th, nl, qa = g["init_state"](omB, 0.55, 0.49, np.random.default_rng(3000))
    _, h = integ(th, omB, 0.55, 300.0, dt, rec=int(round(1 / dt)))
    Bres.append((label, dt, clip, float(h[-100:, 1].mean()), float(h[-100:, 2].mean()))); print("B", Bres[-1], f"{time.time()-t0:.0f}s", flush=True)
out["B_imbalance"] = Bres
# C
N = 20000; om = det_freqs(N); Cres = []
for K in (0.55, 0.65, 0.75):
    for dt in (0.02, 0.01):
        th = np.mod(np.arange(N) * T2 * 0.6180339887498949, T2); th = th + 0.01 * np.sin(2 * th)
        _, h = integ(th, om, K, 25.0, dt, rec=int(round(0.2 / dt)))
        m = (h[:, 0] >= 3) & (h[:, 2] > 1e-3) & (h[:, 2] < 0.15)
        Cres.append((K, dt, float(np.polyfit(h[m, 0], np.log(h[m, 2]), 1)[0]))); print("C", Cres[-1], flush=True)
out["C_growth"] = Cres
# D
bm = json.load(open(os.path.join(rev, "out", "benchmark_rev2.json"))); thr = bm["calibration"]["500"]
Dres = {}
for dt in (0.05, 0.025):
    rng = np.random.default_rng(77); fa = []
    for r in range(20):
        omD = G * rng.standard_cauchy(500); th = rng.uniform(0, T2, 500); dets = []
        n = int(round(100 / dt)); step = int(round(5 / dt))
        def dv(t):
            e = np.exp(1j * t); z1 = e.mean(); z2 = (e * e).mean(); return omD + 0.4 * (np.imag(z1 * np.conj(e)) + 2.0 * np.imag(z2 * np.conj(e) ** 2))
        for s in range(n):
            k1 = dv(th); k2 = dv(th + .5 * dt * k1); k3 = dv(th + .5 * dt * k2); k4 = dv(th + dt * k3); th = th + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            if (s + 1) * dt > 50 and (s + 1) % step == 0: dets.append(C.graph_count(np.mod(th, T2), thr["eps"], thr["md"]) > 0)
        fa.append(np.mean(dets))
    Dres[str(dt)] = dict(mean=float(np.mean(fa)), per_run=[float(x) for x in fa]); print("D", dt, np.mean(fa), flush=True)
out["D_falsealarm"] = Dres
# E
N = 9600; om = det_freqs(N); Eres = {}
for per in (150.0, 300.0):
    th, _ = integ(np.zeros(N), om, 0.44, 300.0, 0.02); rows = []
    for K in (0.44, 0.42, 0.40, 0.38, 0.36, 0.34):
        th, h = integ(th, om, K, per, 0.02, rec=50); m = h[:, 0] > per - 50
        rows.append((K, float(h[m, 1].mean()), float(h[m, 2].mean())))
    Eres[str(per)] = rows; print("E", per, rows, f"{time.time()-t0:.0f}s", flush=True)
out["E_sweep"] = Eres
# F
d3 = {s["trial"]: s for s in json.load(open(os.path.join(rev, "out", "dynamic_rev3.json")))["states"]}
d = json.load(open(os.path.join(rev, "out", "dynamic_rev.json"))); eps = d["eps"]; gate = json.load(open(os.path.join(rev, "out", "dynamic_rev3.json")))["gate"]
rng = np.random.default_rng(42); Fres = []
for trial in range(80):
    coef = [(1.0, rng.uniform(-np.pi / 2, np.pi / 2)), (rng.uniform(0, 3), rng.uniform(-np.pi, np.pi)), (rng.uniform(0, 3), rng.uniform(-np.pi, np.pi))]
    th0 = rng.uniform(0, T2, 200)
    if trial % 4: continue
    r_ = np.random.default_rng(trial); omF = np.clip(0.02 * r_.standard_cauchy(200), -5, 5); th = th0.copy(); dt = 0.01
    def dv(t):
        e = np.exp(1j * t); o = omF.copy()
        for m, (a, ph) in enumerate(coef, start=1): o = o + 2.0 * a * np.imag((e ** m).mean() * np.exp(1j * ph) * np.conj(e) ** m)
        return o
    for s in range(int(300 / dt)):
        k1 = dv(th); k2 = dv(th + .5 * dt * k1); k3 = dv(th + .5 * dt * k2); k4 = dv(th + dt * k3); th = th + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    th = np.mod(th, T2)
    Fres.append((trial, C.graph_count(th, eps, gate), d3[trial]["graph"]["300.0"], kde_reference(th)[0], d3[trial]["ref"]["300.0"]))
print("F agreement graph", sum(a == b for _, a, b, _, _ in Fres), "/", len(Fres), "ref", sum(c == e for _, _, _, c, e in Fres), flush=True)
out["F_dynamic"] = Fres
json.dump(out, open(os.path.join(here, "audit_dt.json"), "w"), indent=1, default=float)
