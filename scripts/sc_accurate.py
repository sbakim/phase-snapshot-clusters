"""Accurate self-consistency map for stationary states of the biharmonic model with Lorentzian frequencies.

Field F(th) = K (r1 sin th + b r2 sin 2th); an oscillator with natural frequency w obeys dth/dt = w - F(th).
Locked oscillators (min F <= w <= max F) sit at stable zeros (F' > 0). Where two stable zeros exist, a fraction p
sits at the one with the larger cos th (the one nearer 0), as in job_selfconsistency.py. Drifting oscillators
contribute time averages, with density proportional to 1/|w - F|.

Rm(r1, r2, K, p) returns (R1, R2) = (int g <cos th>, int g <cos 2th>), so stationary states solve R1 = r1, R2 = r2.

Method (as implemented below):
- Locked part: integrated over th along each increasing arc of F (w = F(th), dw = F'(th) dth) with adaptive quadrature
  (scipy quad_vec, epsabs 1e-14, epsrel 1e-12); breakpoints where the number of stable zeros changes (bistable range).
- Drifting part: time averages <cos m th> are evaluated exactly by residues (drift_avgs): with z = e^{i th},
  z^2 (w - F) is a quartic P(z), and int h dth/(w - F) is a sum of residues inside |z| < 1 (roots from companion
  matrices, polished by two Newton steps). The integral over w is taken over x = w - max F (and min F - w) with
  x = e^s, s from ln(1e-13) to ln(1e7), by composite 40-point Gauss-Legendre quadrature on panels of width 0.5 in s;
  this resolves the logarithmic behaviour near the locking edges. Refining to 60-point panels of width 0.25 changes R1 by 3e-12 (relative).
- Field.drift_avg (adaptive quadrature in th) is kept only as an independent cross-check of drift_avgs.
Roots of the self-consistency conditions are found with scipy fsolve (hybr) in job_audit_sc.py. fsolve may return
ier = 5 ("not making good progress") when the residual is already at round-off level; such points are accepted only
if the residuals stored with them are at round-off level (relative < 2e-12), and four of them were re-solved with
Levenberg-Marquardt (audit_sc_recheck.json), which reproduced r1 to a relative 1.5e-9 or better.
"""
import numpy as np
from scipy.integrate import quad, quad_vec
from scipy.optimize import brentq

GAMMA, B = 0.5, 2.0
TPI = 2 * np.pi


def g(w, gamma=GAMMA):
    return gamma / (np.pi * (w * w + gamma * gamma))


class Field:
    def __init__(self, r1, r2, K, b=B):
        self.r1, self.r2, self.K, self.b = r1, r2, K, b
        a, bb, c = 4 * b * r2, r1, -2 * b * r2           # F'(th)/K = r1 cos + 2 b r2 cos 2th = a c^2 + bb c + c0 with c = cos th
        if abs(a) < 1e-300:
            cs = [0.0] if r1 != 0 else []
        else:
            disc = bb * bb - 4 * a * c
            cs = [(-bb + s * np.sqrt(disc)) / (2 * a) for s in (1, -1)] if disc >= 0 else []
        crit = []
        for cc in cs:
            if -1 <= cc <= 1:
                t = np.arccos(cc); crit += [t % TPI, (-t) % TPI]
        self.crit = np.array(sorted(set(np.round(crit, 15))))
        # increasing arcs: from a local minimum to the next local maximum
        vals = self.F(self.crit); n = len(self.crit); self.arcs = []
        for i in range(n):
            t0, t1 = self.crit[i], self.crit[(i + 1) % n]
            if t1 <= t0: t1 += TPI
            if self.dF(0.5 * (t0 + t1)) > 0:
                self.arcs.append((t0, t1, self.F(t0), self.F(t1)))
        self.Fmax = max(vals); self.Fmin = min(vals)
        self.tmax = self.crit[np.argmax(vals)]; self.tmin = self.crit[np.argmin(vals)]

    def F(self, t):
        return self.K * (self.r1 * np.sin(t) + self.b * self.r2 * np.sin(2 * t))

    def dF(self, t):
        return self.K * (self.r1 * np.cos(t) + 2 * self.b * self.r2 * np.cos(2 * t))

    def drift_avg(self, w, ms):
        """time averages <cos m th> for a drifting oscillator with frequency w"""
        pts = list(self.crit)
        f = lambda t: np.array([1.0] + [np.cos(m * t) for m in ms]) / abs(w - self.F(t))
        val, err = quad_vec(f, 0.0, TPI, points=pts, epsabs=1e-14, epsrel=1e-12, limit=400)
        return val[1:] / val[0]


_gl_x, _gl_w = np.polynomial.legendre.leggauss(40)
_edges = np.arange(np.log(1e-13), np.log(1e7) + 1e-9, 0.5)
S_NODES = np.concatenate([0.5 * (b - a) * _gl_x + 0.5 * (a + b) for a, b in zip(_edges[:-1], _edges[1:])])
S_WEIGHTS = np.concatenate([0.5 * (b - a) * _gl_w for a, b in zip(_edges[:-1], _edges[1:])])


def drift_avgs(fl, w, ms):
    """Exact time averages <cos m th> (m in ms) for drifting oscillators with frequencies w (array), by residues:
    with z = e^{i th}, z^2 (w - F) = P(z), a quartic; int h dth/(w - F) is a sum of residues inside |z| < 1."""
    w = np.atleast_1d(np.asarray(w, float)); K, r1, r2, b = fl.K, fl.r1, fl.r2, fl.b
    c = K / 2j
    a4 = -c * b * r2; a3 = -c * r1; a1 = c * r1; a0 = c * b * r2
    n = len(w); C = np.zeros((n, 4, 4), complex)
    C[:, 0, :] = -np.stack([np.full(n, a3), w.astype(complex), np.full(n, a1), np.full(n, a0)], axis=1) / a4
    C[:, 1, 0] = C[:, 2, 1] = C[:, 3, 2] = 1.0
    z = np.linalg.eigvals(C)
    P = lambda z: (((a4 * z + a3) * z + w[:, None]) * z + a1) * z + a0
    dP = lambda z: ((4 * a4 * z + 3 * a3) * z + 2 * w[:, None]) * z + a1
    for _ in range(2):
        z = z - P(z) / dP(z)
    inside = np.abs(z) < 1.0
    d = np.where(inside, 1.0 / dP(z), 0.0)
    I0 = 2 * np.pi * np.sum(z * d, axis=1)
    res = []
    for m in ms:
        if m == 1: Im = np.pi * np.sum((z * z + 1) * d, axis=1)
        elif m == 2: Im = np.pi * np.sum((z ** 3 + np.where(inside, 1 / z, 0)) * d, axis=1) + np.pi / a0
        else: raise ValueError("m must be 1 or 2")
        res.append((Im / I0).real)
    return np.array(res).T


def Rm(r1, r2, K, p, gamma=GAMMA, b=B, ms=(1, 2), return_split=False):
    fl = Field(r1, r2, K, b); ms = tuple(ms); out = np.zeros(len(ms))
    arcs = fl.arcs
    # ---- locked part
    if len(arcs) == 1:
        a0, a1, lo, hi = arcs[0]
        f = lambda t: g(fl.F(t), gamma) * fl.dF(t) * np.array([np.cos(m * t) for m in ms])
        out += quad_vec(f, a0, a1, epsabs=1e-14, epsrel=1e-12, limit=400)[0]
        locked = quad(lambda t: g(fl.F(t), gamma) * fl.dF(t), a0, a1, epsabs=1e-14, limit=400)[0]; split = np.nan
    else:
        # two arcs; the one whose midpoint has larger cos gets weight p in the bistable range
        mids = [np.cos(0.5 * (a[0] + a[1])) for a in arcs]
        order = np.argsort(mids)[::-1]
        locked = 0.0; nA = nB = 0.0
        for rank, ia in enumerate(order):
            a0, a1, lo, hi = arcs[ia]; olo, ohi = arcs[order[1 - rank]][2:]
            wbi = p if rank == 0 else 1 - p
            bps = [a0, a1]
            for v in (olo, ohi):
                if lo < v < hi: bps.append(brentq(lambda t: fl.F(t) - v, a0, a1, xtol=1e-15, rtol=1e-15))
            bps = sorted(bps)
            for s0, s1 in zip(bps[:-1], bps[1:]):
                wm = fl.F(0.5 * (s0 + s1)); wt = wbi if (olo < wm < ohi) else 1.0
                f = lambda t: g(fl.F(t), gamma) * fl.dF(t) * np.array([np.cos(m * t) for m in ms])
                out += wt * quad_vec(f, s0, s1, epsabs=1e-14, epsrel=1e-12, limit=400)[0]
                mass = quad(lambda t: g(fl.F(t), gamma) * fl.dF(t), s0, s1, epsabs=1e-14, limit=400)[0]
                if rank == 0: nA += wt * mass
                else: nB += wt * mass
                locked += wt * mass
        split = (nA - nB) / locked if locked > 0 else np.nan
    # ---- drifting part: w = Fmax + e^s and w = Fmin - e^s, Gauss-Legendre panels in s
    for sgn, edge in ((1, fl.Fmax), (-1, fl.Fmin)):
        x = np.exp(S_NODES); w = edge + sgn * x
        out += (g(w, gamma) * x * S_WEIGHTS) @ drift_avgs(fl, w, ms)
    if return_split:
        return out, split, locked
    return out
