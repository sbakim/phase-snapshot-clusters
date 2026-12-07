"""40 runs of Eq. (1) at K=0.4, b=2, N=500, random Cauchy frequencies, uniform random phases, dt=0.05, T=100; eleven snapshots at t = 50, 55, ..., 100.
Records the time-averaged r1 and the detection rates of the graph gate and the harmonic scan. Writes out/null_K04_b2_check.json."""
import sys, numpy as np, json
sys.path.insert(0, "."); import common as C
T2 = 2 * np.pi; N = 500; G = 0.5
bm = json.load(open("out/benchmark_rev2.json")); thr = bm["calibration"]["500"]; eps = thr["eps"]
def run(K, b, seed, T=100.0, dt=0.05):
    r = np.random.default_rng(seed); om = G * r.standard_cauchy(N); th = r.uniform(0, T2, N)
    def dv(t):
        e = np.exp(1j * t); z1 = e.mean(); z2 = (e * e).mean(); return om + K * (np.imag(z1 * np.conj(e)) + b * np.imag(z2 * np.conj(e) ** 2))
    snaps = []; r1 = []
    for s in range(int(T / dt)):
        k1 = dv(th); k2 = dv(th + .5 * dt * k1); k3 = dv(th + .5 * dt * k2); k4 = dv(th + dt * k3); th = th + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t = (s + 1) * dt
        if t >= 50 and abs(t / 5 - round(t / 5)) < 1e-9: snaps.append(np.mod(th, T2)); r1.append(abs(np.exp(1j * th).mean()))
    return snaps, np.array(r1)
out = []
for seed in range(40):
    sn, r1 = run(0.4, 2.0, 5000 + seed)
    out.append(dict(seed=seed, r1_mean=float(r1.mean()), r1_last=float(r1[-1]), graph_fa=float(np.mean([C.graph_count(s, eps, thr["md"]) > 0 for s in sn])),
                    harm_fa=float(np.mean([C.harmonic_count(s) > 0 for s in sn]))))
json.dump(out, open("out/null_K04_b2_check.json", "w"))
