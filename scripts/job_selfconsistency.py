"""Stationary self-consistent states of the biharmonic model (b=2, Lorentzian gamma=0.5).
Writes out/selfconsistency_v1.json (one-sided p=1 and balanced p=0.5 families continued in K) and
out/selfconsistency_v2.json (one-sided family continued in r1 through the fold; partially one-sided states at K=0.55, 0.7, 0.9).
Oscillators lock at stable zeros of omega - K(r1 sin th + b r2 sin 2th); where two stable zeros exist, a fraction p is placed at the
one nearer 0; drifting oscillators contribute their time averages (density proportional to 1/|velocity|)."""
import numpy as np, json
from scipy.optimize import fsolve
G = 0.5; B = 2.0
M = 4096; th = np.linspace(0, 2 * np.pi, M, endpoint=False)
U = 3000; u = (np.arange(U) + 0.5) / U; om = G * np.tan(np.pi * (u - 0.5))
E1 = np.exp(1j * th); E2 = E1 ** 2
def averages(r1, r2, K, p, ret_split=False):
    F = K * (r1 * np.sin(th) + B * r2 * np.sin(2 * th)); dF = K * (r1 * np.cos(th) + 2 * B * r2 * np.cos(2 * th))
    z1 = np.zeros(U, complex); z2 = np.zeros(U, complex); nA = nB = nL = 0.0
    D = om[:, None] - F[None, :]; s = np.sign(D); cross = (s != np.roll(s, -1, axis=1))
    for k in range(U):
        idx = np.where(cross[k])[0]
        if len(idx) == 0:
            w = 1 / np.abs(D[k]); w /= w.sum(); z1[k] = (w * E1).sum(); z2[k] = (w * E2).sum(); continue
        j2 = (idx + 1) % M; d0 = D[k, idx]; d1 = D[k, j2]; tr = th[idx] + d0 / (d0 - d1) * (2 * np.pi / M)
        st = tr[np.interp(tr, np.r_[th, 2 * np.pi], np.r_[dF, dF[0]]) > 0]
        if len(st) == 0:
            w = 1 / np.abs(D[k]); w /= w.sum(); z1[k] = (w * E1).sum(); z2[k] = (w * E2).sum(); continue
        if len(st) == 1:
            z1[k] = np.exp(1j * st[0]); z2[k] = np.exp(2j * st[0]); nL += 1; nA += np.cos(st[0]) > 0; nB += np.cos(st[0]) <= 0
        else:
            c = np.cos(st); a = st[np.argmax(c)]; bb = st[np.argmin(c)]
            z1[k] = p * np.exp(1j * a) + (1 - p) * np.exp(1j * bb); z2[k] = p * np.exp(2j * a) + (1 - p) * np.exp(2j * bb); nL += 1; nA += p; nB += 1 - p
    if ret_split: return z1.mean(), z2.mean(), (nA - nB) / max(nL, 1), nL / U
    return z1.mean(), z2.mean()
if __name__ == "__main__":
    v1 = {}
    for p in (1.0, 0.5):
        br = []; x = np.array([0.6, 0.5]) if p == 1.0 else np.array([0.0, 0.6])
        for K in np.round(np.arange(1.0, 0.29, -0.02), 3):
            f = lambda y: [averages(y[0], y[1], K, p)[0].real - y[0], averages(y[0], y[1], K, p)[1].real - y[1]]
            sol, info, ier, msg = fsolve(f, x, full_output=True, xtol=1e-7)
            ok = ier == 1 and max(abs(np.array(f(sol)))) < 1e-5 and (sol[0] > 1e-3 or p == 0.5) and sol[1] > 1e-3
            br.append((float(K), float(sol[0]), float(sol[1]), bool(ok)))
            if not ok: break
            x = sol
        v1[str(p)] = br
    json.dump(v1, open("out/selfconsistency_v1.json", "w"))
    curve = []; x = np.array([0.38, 0.27])
    for r1 in np.linspace(0.40, 0.02, 20):
        f = lambda y: [averages(r1, y[1], y[0], 1.0)[0].real - r1, averages(r1, y[1], y[0], 1.0)[1].real - y[1]]
        sol, info, ier, msg = fsolve(f, x, full_output=True, xtol=1e-8)
        curve.append([float(r1), float(sol[0]), float(sol[1])])
        if ier == 1: x = sol
    pst = []
    for K in (0.55, 0.7, 0.9):
        x = np.array([0.05, np.sqrt(1 - 0.5 / K)])
        for p in (0.5, 0.55, 0.6, 0.7, 0.8, 0.9, 1.0):
            f = lambda y: [averages(y[0], y[1], K, p)[0].real - y[0], averages(y[0], y[1], K, p)[1].real - y[1]]
            sol, info, ier, msg = fsolve(f, x, full_output=True, xtol=1e-8)
            if ier == 1:
                z1, z2, sp, fl = averages(sol[0], sol[1], K, p, True); pst.append([K, p, float(sol[0]), float(sol[1]), float(sp), float(fl)]); x = sol
    json.dump(dict(curve=curve, pstates=pst), open("out/selfconsistency_v2.json", "w"), indent=1)
