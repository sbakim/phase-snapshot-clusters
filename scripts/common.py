"""Shared definitions for the revised analyses (phase-proximity graph, nulls, competitors).

All functions take phases in radians. The circular distance is d(a,b) = min(|a-b|, 2pi-|a-b|),
and two oscillators are linked when d < eps.
"""
import numpy as np
from math import comb
from decimal import Decimal, getcontext
from scipy.optimize import brentq
from scipy.special import ive
from scipy.stats import binom, norm

TWO_PI = 2 * np.pi
_PI_D = Decimal("3.14159265358979323846264338327950288419716939937510582097494459230781640628620899862803482534211706798")


# ---------------------------------------------------------------- graph
def degrees(th, eps):
    d = np.abs(th[:, None] - th[None, :])
    d = np.minimum(d, TWO_PI - d)
    A = d < eps
    np.fill_diagonal(A, False)
    return A.sum(1)


def component_labels(th, eps):
    """Components of the phase-proximity graph via the gap rule (Proposition 1)."""
    n = len(th)
    o = np.argsort(th)
    s = th[o]
    g = np.diff(np.r_[s, s[0] + TWO_PI])
    cut = np.where(g >= eps)[0]
    lab = np.zeros(n, int)
    if len(cut) < 2:
        return lab
    start = (cut[0] + 1) % n
    c = 0
    cutset = set(cut.tolist())
    for i in range(n):
        j = (start + i) % n
        lab[o[j]] = c
        if j in cutset:
            c += 1
    return lab % c


# ---------------------------------------------------------------- exact nulls
def p_ge2(N, eps):
    """Exact P(>= 2 components) for N uniform phases (Stevens' law of spacings)."""
    getcontext().prec = int(60 + 0.32 * N)
    x = Decimal(repr(float(eps))) / (2 * _PI_D)
    K = int(1 / x)

    def pm(m):
        s = Decimal(0)
        for k in range(m, min(K, N) + 1):
            s += (-1) ** (k - m) * comb(k, m) * comb(N, k) * (1 - k * x) ** (N - 1)
        return s

    return min(1.0, max(0.0, float(1 - pm(0) - pm(1))))


def eps_null(N, alpha=0.05):
    return brentq(lambda e: p_ge2(N, e) - alpha, 0.005, 3.0, xtol=1e-7)


def meandeg_gate(N, eps, alpha=0.05):
    """Upper alpha-quantile of the mean degree under uniform phases (normal approximation,
    exact mean (N-1)p and exact variance 2(N-1)p(1-p)/N from pairwise independence)."""
    p = eps / np.pi
    mu = (N - 1) * p
    sd = np.sqrt(2 * (N - 1) * p * (1 - p) / N)
    return mu + norm.ppf(1 - alpha) * sd


def dense_threshold(N, eps, alpha=0.05):
    """Upper alpha-quantile of a single node's degree under uniform phases: Binomial(N-1, eps/pi)."""
    return binom.ppf(1 - alpha, N - 1, eps / np.pi)


def graph_count(th, eps, gate, dense=None, frac=0.05):
    """Number of groups: 0 if the mean degree does not exceed the gate; otherwise the number of
    macroscopic components (>= frac*N, at least 3), restricted to components whose mean degree
    exceeds `dense` when it is given; at least 1 once the gate is passed."""
    N = len(th)
    k = degrees(th, eps)
    if k.mean() <= gate:
        return 0
    lab = component_labels(th, eps)
    sizes = np.bincount(lab)
    macro = [c for c in range(len(sizes)) if sizes[c] >= max(frac * N, 3)]
    if dense is not None:
        macro = [c for c in macro if k[lab == c].mean() > dense]
    return max(1, len(macro))


# ---------------------------------------------------------------- harmonic scan
def rm(th, M=6):
    return np.array([abs(np.mean(np.exp(1j * m * th))) for m in range(1, M + 1)])


def harmonic_count(th, alpha=0.05, M=6):
    N = len(th)
    r = rm(th, M)
    thr = np.sqrt(-np.log(alpha / M) / N)
    return 0 if r.max() < thr else int(np.argmax(r)) + 1


# ---------------------------------------------------------------- circular KDE
_GRID = np.linspace(0, TWO_PI, 720, endpoint=False)


def a1inv(R):
    R = min(max(R, 1e-6), 0.999)
    if R < 0.53:
        return 2 * R + R ** 3 + 5 * R ** 5 / 6
    if R < 0.85:
        return -0.4 + 1.39 * R + 0.43 / (1 - R)
    return 1 / (R ** 3 - 4 * R ** 2 + 3 * R)


def taylor_concentration(th):
    """Plug-in von Mises kernel concentration of Taylor (2008), von Mises reference density."""
    n = len(th)
    k = a1inv(abs(np.mean(np.exp(1j * th))))
    k = max(k, 1e-3)
    # I_2(2k)/I_0(k)^2 with exponential scaling: ive(2,2k)*e^{2k} / (ive(0,k)*e^k)^2 = ive(2,2k)/ive(0,k)^2
    return (3 * n * k ** 2 * ive(2, 2 * k) / (4 * np.sqrt(np.pi) * ive(0, k) ** 2)) ** 0.4


def kde(th, conc):
    return np.exp(conc * (np.cos(_GRID[:, None] - th[None, :]) - 1)).mean(1)


def kde_peaks(f, thr):
    l, r = np.roll(f, 1), np.roll(f, -1)
    return int(((f > l) & (f >= r) & (f > thr)).sum())


# ---------------------------------------------------------------- von Mises mixture + uniform, BIC
def _vm_logpdf(x, mu, k):
    return k * (np.cos(x - mu) - 1) - np.log(TWO_PI * ive(0, k))


def fit_vm_mixture(th, K, n_init=4, iters=150, rng=None):
    """EM for K von Mises components plus one uniform component. Returns (loglik, params)."""
    rng = np.random.default_rng() if rng is None else rng
    N = len(th)
    best = (-np.inf, None)
    for _ in range(n_init):
        mu = rng.choice(th, K, replace=False)
        kap = np.full(K, 5.0)
        w = np.full(K + 1, 1.0 / (K + 1))
        ll_old = -np.inf
        for _ in range(iters):
            L = np.empty((K + 1, N))
            for j in range(K):
                L[j] = np.log(w[j]) + _vm_logpdf(th, mu[j], kap[j])
            L[K] = np.log(w[K]) - np.log(TWO_PI)
            m = L.max(0)
            ll = float(np.sum(m + np.log(np.exp(L - m).sum(0))))
            R = np.exp(L - m)
            R /= R.sum(0)
            w = np.clip(R.mean(1), 1e-6, None)
            w /= w.sum()
            for j in range(K):
                z = np.sum(R[j] * np.exp(1j * th))
                mu[j] = np.angle(z)
                kap[j] = min(a1inv(abs(z) / max(R[j].sum(), 1e-9)), 500.0)
            if ll - ll_old < 1e-6 * abs(ll):
                break
            ll_old = ll
        if ll > best[0]:
            best = (ll, dict(mu=mu.copy(), kappa=kap.copy(), w=w.copy()))
    return best


def mixture_bic_gain(th, Kmax=5, rng=None, min_conc=2.0, min_w=0.05):
    """BIC of the uniform model minus the best mixture BIC, and the number of clusters of the best
    mixture (components with concentration >= min_conc and weight >= min_w)."""
    N = len(th)
    bic0 = 2 * N * np.log(TWO_PI)          # -2 loglik of the uniform model, 0 parameters
    best = (np.inf, 0)
    for K in range(1, Kmax + 1):
        ll, p = fit_vm_mixture(th, K, rng=rng)
        bic = -2 * ll + 3 * K * np.log(N)
        if bic < best[0]:
            n = int(np.sum((p["kappa"] >= min_conc) & (p["w"][:K] >= min_w)))
            best = (bic, max(n, 1))
    return bic0 - best[0], best[1]


# ---------------------------------------------------------------- synthetic cases
CASES = {
    "V0": ([], [], 0),
    "V1": ([0, np.pi], [.5, .5], 2),
    "V2": ([0, np.pi], [.7, .3], 2),
    "V3": ([0, 2 * np.pi / 3], [.5, .5], 2),
    "V4": ([0, np.deg2rad(100), np.deg2rad(230)], [.5, .3, .2], 3),
    "V5": ([0], [.4], 1),
}


def sample_case(case, N, c, rng):
    locs, w, _ = CASES[case]
    if case == "V0":
        return rng.uniform(0, TWO_PI, N)
    if case == "V5":
        n1 = int(round(.4 * N))
        return np.mod(np.r_[rng.vonmises(0, c, n1), rng.uniform(0, TWO_PI, N - n1)], TWO_PI)
    lab = rng.choice(len(locs), N, p=w)
    return np.mod(rng.vonmises(np.array(locs)[lab], c), TWO_PI)


def lcv_concentration(th, grid=np.geomspace(1, 1000, 16)):
    """Likelihood cross-validated von Mises kernel concentration (leave-one-out)."""
    N = len(th)
    c = np.cos(th[:, None] - th[None, :])
    best, arg = -np.inf, grid[0]
    for k in grid:
        Kmat = np.exp(k * (c - 1)) / (TWO_PI * ive(0, k))
        np.fill_diagonal(Kmat, 0.0)
        f = Kmat.sum(1) / (N - 1)
        ll = np.sum(np.log(np.maximum(f, 1e-300)))
        if ll > best:
            best, arg = ll, k
    return arg


def kde_density(th, conc):
    """Normalised von Mises KDE on the grid (density units, uniform = 1/2pi)."""
    return np.exp(conc * (np.cos(_GRID[:, None] - th[None, :]) - 1)).mean(1) / (TWO_PI * ive(0, conc))
