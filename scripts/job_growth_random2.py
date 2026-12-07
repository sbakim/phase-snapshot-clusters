"""Growth-rate onset protocol with random ingredients: N=20000, random Cauchy frequency samples (3 seeds) or regular
frequencies, with uniform random initial phases (no seeding perturbation). Rate = least-squares slope of ln|Z2| over the
interval from t=1 until |Z2| first exceeds 0.15 (at least 3 time units required); the z2 series are stored."""
import numpy as np, json
G, B, N, DT = 0.5, 2.0, 20000, 0.02
Ks = np.array([0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80])
def run(om, th0, T=40.0):
    K = Ks[:, None]; th = np.tile(th0, (len(Ks), 1)); ts = []; z2 = []
    def dv(t):
        e = np.exp(1j * t); z1 = e.mean(1, keepdims=True); zz = (e * e).mean(1, keepdims=True)
        return om + K * (np.imag(z1 * np.conj(e)) + B * np.imag(zz * np.conj(e) ** 2))
    for s in range(int(T / DT)):
        k1 = dv(th); k2 = dv(th + .5 * DT * k1); k3 = dv(th + .5 * DT * k2); k4 = dv(th + DT * k3); th = th + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if s % 10 == 9: ts.append((s + 1) * DT); z2.append(np.abs(np.exp(2j * th).mean(1)))
    ts = np.array(ts); z2 = np.array(z2).T; rates = []
    for zk in z2:
        hit = np.where(zk > 0.15)[0]; end = ts[hit[0]] if len(hit) else ts[-1]
        m = (ts >= 1) & (ts <= end)
        rates.append(float(np.polyfit(ts[m], np.log(zk[m]), 1)[0]) if (end - 1) >= 3 else np.nan)
    return rates, z2.tolist(), ts.tolist()
out = []
for label, seed in (("regular", None), ("random", 0), ("random", 1), ("random", 2)):
    rng = np.random.default_rng(200 + (seed if seed is not None else 99))
    om = G * np.tan(np.pi * (np.arange(1, N + 1) - 0.5) / N - np.pi / 2) if label == "regular" else G * rng.standard_cauchy(N)
    rates, zs, tss = run(om, rng.uniform(0, 2 * np.pi, N)); m = np.isfinite(rates)
    c = np.polyfit(Ks[m], np.array(rates)[m], 1)
    out.append(dict(freqs=label, seed=seed, rates=rates, slope=float(c[0]), intercept=float(c[1]), onset=float(-c[1] / c[0]), z2=zs, t=tss))
    print(label, seed, np.round(rates, 3), "onset %.4f slope %.3f" % (-c[1] / c[0], c[0]), flush=True)
json.dump(dict(K=Ks.tolist(), runs=out), open("out/growth_random2.json", "w"))
