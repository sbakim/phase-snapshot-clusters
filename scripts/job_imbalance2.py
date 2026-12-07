"""Stability of the balanced antiphase state, controlled design. Usage: python job_imbalance2.py N.
Start from the stationary balanced state: oscillators with |omega| < K b r2* (r2*^2 = 1 - K2c/K) are placed at their
locked positions theta = arcsin(omega/(K b r2*))/2 in cluster A (near 0) or B (near pi); the sorted locked set is
split between A and B by a low-discrepancy rule with fraction q in A, so both clusters have matched frequency
composition; unlocked oscillators are placed uniformly. q in {0.47, 0.50, 0.53}. Split s = (n_A - n_B)/(n_A + n_B)
of oscillators within 0.5 rad of psi2/2 and psi2/2 + pi, oriented so that A is the cluster that started near 0."""
import numpy as np, json, time, os, sys
GAMMA, B = 0.5, 2.0
N = int(sys.argv[1]); T = 1000.0; DT = 0.02; EVERY = 50

def det_freqs(N):
    j = np.arange(1, N + 1)
    return GAMMA * np.tan(np.pi * (j - 0.5) / N - np.pi / 2)

def init_state(om, K, q, rng):
    r2s = np.sqrt(1 - (2 * GAMMA / B) / K)
    th = rng.uniform(0, 2 * np.pi, len(om))
    lock = np.where(np.abs(om) < K * B * r2s)[0]
    lock = lock[np.argsort(om[lock])]
    j = np.arange(len(lock)); inA = np.floor((j + 1) * q) > np.floor(j * q)
    base = 0.5 * np.arcsin(om[lock] / (K * B * r2s))
    th[lock] = base + np.where(inA, 0.0, np.pi)
    return th, len(lock), float(inA.mean())

def run(om, th, K):
    out = dict(t=[], r1=[], r2=[], split=[])
    ref = None
    def dv(t):
        e = np.exp(1j * t); z1 = e.mean(); z2 = (e ** 2).mean()
        return om + K * (np.imag(z1 * np.conj(e)) + B * np.imag(z2 * np.conj(e) ** 2))
    for s in range(int(T / DT) + 1):
        if s % EVERY == 0:
            e = np.exp(1j * th); z2 = (e ** 2).mean(); psi = np.angle(z2) / 2
            if ref is None: ref = 0.0
            # orient: cluster A is the one whose centre is closer to the tracked centre of A
            c = np.exp(1j * psi)
            if np.real(c * np.exp(-1j * ref)) < 0: psi += np.pi
            ref = psi
            d = np.angle(np.exp(1j * (th - psi)))
            a = int((np.abs(d) < 0.5).sum()); b = int((np.abs(np.abs(d) - np.pi) < 0.5).sum())
            out["t"].append(s * DT); out["r1"].append(float(abs(e.mean()))); out["r2"].append(float(abs(z2)))
            out["split"].append((a - b) / max(a + b, 1))
        k1 = dv(th); k2 = dv(th + .5 * DT * k1); k3 = dv(th + .5 * DT * k2); k4 = dv(th + DT * k3)
        th = th + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return out

res = []; t0 = time.time()
for K in (0.55, 0.7, 0.9):
    for freqs, seed in (("quantile", 0), ("random", 0), ("random", 1)):
        om = det_freqs(N) if freqs == "quantile" else GAMMA * np.random.default_rng(1000 + seed).standard_cauchy(N)
        for q in (0.47, 0.50, 0.53):
            th, nl, qa = init_state(om, K, q, np.random.default_rng(3000 + seed))
            o = run(om, th, K)
            res.append(dict(K=K, N=N, freqs=freqs, seed=seed, q=q, n_locked=nl, q_actual=qa, **o))
            sp = np.array(o["split"]); t = np.array(o["t"])
            print(f"K={K} {freqs} {seed} q={q}: split t=20 {sp[t.searchsorted(20)]:+.3f} t=200 {sp[t.searchsorted(200)]:+.3f} t=1000 {sp[-1]:+.3f} r1 end {o['r1'][-1]:.3f} r2 end {o['r2'][-1]:.3f} {time.time()-t0:.0f}s", flush=True)
os.makedirs("out", exist_ok=True)
json.dump(res, open(f"out/imbalance2_N{N}.json", "w"))
