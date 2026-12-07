"""Time-averaged onset protocol with two averaging windows (45<t<70 and 150<t<250) and both fit forms.
Usage: python job_onset2.py N. Regular (quantile) frequencies and three random Cauchy samples (seeds 100-102,
as in job_onset.py). Records time-averaged r2 and r1 in both windows."""
import numpy as np, json, time, os, sys
GAMMA, B = 0.5, 2.0
Ks = np.linspace(0.30, 1.00, 36)
N = int(sys.argv[1])
WIN = {"w45_70": (45.0, 70.0), "w150_250": (150.0, 250.0)}

def det_freqs(N):
    j = np.arange(1, N + 1)
    return GAMMA * np.tan(np.pi * (j - 0.5) / N - np.pi / 2)

def run(om, th0, T=250.0, dt=0.02):
    K = Ks[:, None]; th = np.tile(th0, (len(Ks), 1))
    acc = {w: [np.zeros(len(Ks)), np.zeros(len(Ks)), 0] for w in WIN}
    def dv(t):
        e = np.exp(1j * t); z1 = e.mean(1, keepdims=True); z2 = (e ** 2).mean(1, keepdims=True)
        return om + K * (np.imag(z1 * np.conj(e)) + B * np.imag(z2 * np.conj(e) ** 2))
    for s in range(int(T / dt)):
        k1 = dv(th); k2 = dv(th + .5 * dt * k1); k3 = dv(th + .5 * dt * k2); k4 = dv(th + dt * k3)
        th = th + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t = (s + 1) * dt
        for w, (a, b) in WIN.items():
            if a < t <= b:
                e = np.exp(1j * th); acc[w][0] += np.abs((e ** 2).mean(1)); acc[w][1] += np.abs(e.mean(1)); acc[w][2] += 1
    return {w: (v[0] / v[2], v[1] / v[2]) for w, v in acc.items()}

def fits(r2):
    out = {}
    m = (r2 > 0.08) & (r2 < 0.6)
    out["n_fit"] = int(m.sum())
    if m.sum() >= 3:
        x, y = 1 / Ks[m], r2[m] ** 2
        c = np.polyfit(x, y, 1); out["free"] = float(-c[0] / c[1]); out["intercept"] = float(c[1])
        out["constrained"] = float(np.sum(x * (1 - y)) / np.sum(x * x))
    m = (r2 > 0.08) & (r2 < 0.42)
    if m.sum() >= 3:
        c = np.polyfit(Ks[m], r2[m] ** 2, 1); out["lin_K"] = float(-c[1] / c[0]); out["n_lin_K"] = int(m.sum())
    return out

res = []; t0 = time.time()
sets = [("quantile", None)] + [("random", s) for s in range(3)]
for freqs, seed in sets:
    if freqs == "quantile":
        rng = np.random.default_rng(7); om = det_freqs(N); th0 = rng.uniform(0, 2 * np.pi, N)
    else:
        rng = np.random.default_rng(100 + seed); om = GAMMA * rng.standard_cauchy(N); th0 = rng.uniform(0, 2 * np.pi, N)
    out = run(om, th0)
    for w, (r2, r1) in out.items():
        res.append(dict(freqs=freqs, N=N, seed=seed, window=w, r2=r2.tolist(), r1=r1.tolist(), **fits(r2)))
        print(freqs, seed, w, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in fits(r2).items()}, "r1max %.3f" % r1.max(), f"{time.time()-t0:.0f}s", flush=True)
os.makedirs("out", exist_ok=True)
json.dump(dict(K=Ks.tolist(), runs=res), open(f"out/onset2_N{N}.json", "w"))
