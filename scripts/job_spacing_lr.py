"""(1) Detection power of the graph gate, max r_m, Rao's spacing statistic and the largest gap, all calibrated at 5% on 20 000 uniform
snapshots (200 draws per synthetic setting). (2) Linear-response prediction of false alarms at N=500: phases drawn independently from
densities with random harmonic modulation such that E|Z_m|^2 = F_m/N, F_m = 1/(1 - lambda-ratio). Writes out/spacing_and_lr.json."""
import sys, json, numpy as np
sys.path.insert(0, "."); import common as C
T2 = 2 * np.pi; rng = np.random.default_rng(8)
bm = json.load(open("out/benchmark_rev2.json"))
def fast_kbar(th, eps):
    s_ = np.sort(th); n = len(s_); ext = np.r_[s_, s_ + T2]; return 2.0 * (np.searchsorted(ext, s_ + eps, "left") - (np.arange(n) + 1)).sum() / n
def gaps(th): s_ = np.sort(th); return np.diff(np.r_[s_, s_[0] + T2])
def rao(th): g = gaps(th); return 0.5 * np.abs(g - T2 / len(th)).sum()
def maxgap(th): return gaps(th).max()
def rayl(th): return C.rm(th).max()
out5 = {}
for N in (30, 100, 500):
    eps = bm["calibration"][str(N)]["eps"]; gate = bm["calibration"][str(N)]["md"]
    null = {k: [] for k in ("rao", "maxgap", "rayl")}
    for _ in range(20000):
        th = rng.uniform(0, T2, N); null["rao"].append(rao(th)); null["maxgap"].append(maxgap(th)); null["rayl"].append(rayl(th))
    thr = {k: np.quantile(v, 0.95) for k, v in null.items()}; res = {}
    for case in ("V1", "V2", "V3", "V4", "V5"):
        for c in (8, 25, 80):
            det = {k: 0 for k in ("graph", "rao", "maxgap", "harmonic_max")}
            for _ in range(200):
                th = C.sample_case(case, N, c, rng)
                det["graph"] += fast_kbar(th, eps) > gate; det["rao"] += rao(th) > thr["rao"]; det["maxgap"] += maxgap(th) > thr["maxgap"]; det["harmonic_max"] += rayl(th) > thr["rayl"]
            res[f"{case}_{c}"] = {k: v / 200 for k, v in det.items()}
    out5[N] = res
N = 500; eps = bm["calibration"]["500"]["eps"]; gate = bm["calibration"]["500"]["md"]
def lr_snapshot(F):
    cm = {m: (np.sqrt((F[m] - 1) / N / 2) * (rng.normal() + 1j * rng.normal())) for m in F}; th = []
    while len(th) < N:
        x = rng.uniform(0, T2, 4 * N); dens = 1 + 2 * sum(np.real(c * np.exp(-1j * m * x)) for m, c in cm.items())
        acc = rng.uniform(0, 1 + 2 * sum(abs(c) for c in cm.values()), 4 * N) < dens; th.extend(x[acc].tolist())
    return np.array(th[:N])
out4 = {}
for name, (K, b) in {"K0.5_b0": (0.5, 0), "K0.8_b0": (0.8, 0), "K0.4_b2": (0.4, 2.0)}.items():
    F = {1: 1 / (1 - K / 1.0)}
    if b > 0: F[2] = 1 / (1 - K * b / (2 * 0.5))
    snaps = [lr_snapshot(F) for _ in range(4000)]
    out4[name] = dict(F=F, graph=float(np.mean([fast_kbar(s, eps) > gate for s in snaps])), harmonic=float(np.mean([C.harmonic_count(s) > 0 for s in snaps])))
json.dump(dict(power=out5, linear_response=out4), open("out/spacing_and_lr.json", "w"), default=float)
