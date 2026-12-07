"""Graded imbalance at K=0.55, N=9600. Same controlled start as job_imbalance2.py with q in {0.50, 0.495, 0.49, 0.48, 0.47}.
Tracks r1, r2, the split s of all oscillators within 0.5 rad of the cluster centres, and the locked split s_L of the
initially locked oscillators (assigned to the cluster whose centre is within pi/2)."""
import numpy as np, json, time, sys
sys.argv = ["x", "9600"]
src = open("job_imbalance2.py").read().split("res = []")[0]; exec(src)
T = 600.0
def run2(om, th, K, lock):
    out = dict(t=[], r1=[], r2=[], split=[], split_locked=[]); ref = 0.0
    def dv(t):
        e = np.exp(1j * t); z1 = e.mean(); z2 = (e ** 2).mean()
        return om + K * (np.imag(z1 * np.conj(e)) + B * np.imag(z2 * np.conj(e) ** 2))
    for s in range(int(T / DT) + 1):
        if s % EVERY == 0:
            e = np.exp(1j * th); z2 = (e ** 2).mean(); psi = np.angle(z2) / 2
            if np.real(np.exp(1j * (psi - ref))) < 0: psi += np.pi
            ref = psi; dd = np.angle(np.exp(1j * (th - psi)))
            a = int((np.abs(dd) < 0.5).sum()); b = int((np.abs(np.abs(dd) - np.pi) < 0.5).sum())
            aL = int((np.abs(dd[lock]) < np.pi / 2).sum()); bL = len(lock) - aL
            out["t"].append(s * DT); out["r1"].append(float(abs(e.mean()))); out["r2"].append(float(abs(z2)))
            out["split"].append((a - b) / max(a + b, 1)); out["split_locked"].append((aL - bL) / len(lock))
        k1 = dv(th); k2 = dv(th + .5 * DT * k1); k3 = dv(th + .5 * DT * k2); k4 = dv(th + DT * k3); th = th + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return out
K = 0.55; res = []; t0 = time.time()
for freqs, seed in (("quantile", 0), ("random", 0)):
    om = det_freqs(N) if freqs == "quantile" else GAMMA * np.random.default_rng(1000 + seed).standard_cauchy(N)
    r2s = np.sqrt(1 - (2 * GAMMA / B) / K); lock = np.where(np.abs(om) < K * B * r2s)[0]
    for q in (0.50, 0.495, 0.49, 0.48, 0.47):
        th, nl, qa = init_state(om, K, q, np.random.default_rng(3000 + seed)); o = run2(om, th, K, lock)
        res.append(dict(K=K, N=N, freqs=freqs, seed=seed, q=q, q_actual=qa, **o))
        sl = np.array(o["split_locked"]); r1 = np.array(o["r1"])
        print(freqs, q, "sL0 %+.4f sL300 %+.4f sL600 %+.4f max|sL| %.4f r1 end %.3f r2 end %.3f" % (sl[0], sl[300], sl[-1], np.abs(sl).max(), r1[-1], o["r2"][-1]), f"{time.time()-t0:.0f}s", flush=True)
json.dump(res, open("out/imbalance3_K055.json", "w"))
