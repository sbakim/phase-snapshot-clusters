"""Multistability of the biharmonic model (b=2, gamma=0.5), N=9600, regular (quantile) Lorentzian frequencies.
(a) relaxation from a fully synchronized start (all phases 0) at fixed K, T=500;
(b) adiabatic sweeps, T=150 per coupling value (averages over the last 50): up from a golden-ratio incoherent state,
    down continuing from the end of the up sweep, and down from a one-sided state prepared at K=0.70."""
import numpy as np, json, time, os
G, B, N, DT = 0.5, 2.0, 9600, 0.02
om = G * np.tan(np.pi * (np.arange(1, N + 1) - 0.5) / N - np.pi / 2)
def dv(th, K):
    e = np.exp(1j * th); z1 = e.mean(); z2 = (e * e).mean()
    return om + K * (np.imag(z1 * np.conj(e)) + B * np.imag(z2 * np.conj(e) ** 2))
def integrate(th, K, T, avg_from):
    acc = np.zeros(2); n = 0; steps = int(T / DT)
    for s in range(steps):
        k1 = dv(th, K); k2 = dv(th + .5 * DT * k1, K); k3 = dv(th + .5 * DT * k2, K); k4 = dv(th + DT * k3, K)
        th = th + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if (s + 1) * DT > avg_from and s % 10 == 0:
            e = np.exp(1j * th); acc += (abs(e.mean()), abs((e * e).mean())); n += 1
    return th, acc / n
res = dict(relax=[], up=[], down_from_up=[], down_from_onesided=[]); t0 = time.time()
for K in (0.30, 0.34, 0.36, 0.38, 0.40, 0.45, 0.48):
    _, r = integrate(np.zeros(N), K, 500.0, 400.0); res["relax"].append((K, *r)); print("relax", K, np.round(r, 4), f"{time.time()-t0:.0f}s", flush=True)
Ks = np.round(np.arange(0.30, 0.701, 0.02), 3)
th = np.mod(np.arange(N) * 2 * np.pi * 0.6180339887498949, 2 * np.pi)
for K in Ks:
    th, r = integrate(th, K, 150.0, 100.0); res["up"].append((float(K), *r)); print("up", K, np.round(r, 4), flush=True)
for K in Ks[::-1]:
    th, r = integrate(th, K, 150.0, 100.0); res["down_from_up"].append((float(K), *r)); print("down(up)", K, np.round(r, 4), flush=True)
th, _ = integrate(np.zeros(N), 0.70, 150.0, 100.0)
for K in Ks[::-1]:
    th, r = integrate(th, K, 150.0, 100.0); res["down_from_onesided"].append((float(K), *r)); print("down(1s)", K, np.round(r, 4), f"{time.time()-t0:.0f}s", flush=True)
os.makedirs("out", exist_ok=True); json.dump(res, open("out/multistab.json", "w"))
