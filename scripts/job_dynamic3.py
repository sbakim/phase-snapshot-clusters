"""Dynamical ground truth for the 80 three-harmonic states. Re-simulate each state (same coupling, initial phases and
frequencies as job_dynamic.py) to t=500. Ground truth: oscillators i, j are co-moving if their circular phase distance stays
below delta at every sampled time in 300 <= t <= 500 (sampled every 1 time unit); clusters are connected components of this
relation holding >= 5% of N. Snapshot methods are applied to the phases at t=500. Also records the counts at t=300 and 400."""
import numpy as np, json, time, sys
sys.path.insert(0, "."); import common as C
from job_dynamic_ref import kde_reference
T2 = 2 * np.pi; N = 200; G = 0.02; KC = 2.0; DT = 0.02
d = json.load(open("out/dynamic_rev.json")); d2 = json.load(open("out/dynamic_rev2.json"))
eps, dense, mix_thr = d["eps"], d["dense"], d["mix_thr"]; thr_eps, thr_lcv = d2["thr_eps"], d2["thr_lcv"]
g = np.random.default_rng(777)
def fast_kbar(th):
    s_ = np.sort(th); ext = np.r_[s_, s_ + T2]; return 2.0 * (np.searchsorted(ext, s_ + eps, "left") - (np.arange(N) + 1)).sum() / N
gate = float(np.quantile([fast_kbar(g.uniform(0, T2, N)) for _ in range(20000)], 0.95, method="higher"))
def sim(coef, th0, seed):
    rng = np.random.default_rng(seed); om = np.clip(G * rng.standard_cauchy(N), -5, 5); th = th0.copy()
    def dv(t):
        e = np.exp(1j * t); out = om.copy()
        for m, (a, ph) in enumerate(coef, start=1):
            out = out + KC * a * np.imag((e ** m).mean() * np.exp(1j * ph) * np.conj(e) ** m)
        return out
    traj = []; snaps = {}
    for s in range(int(500 / DT)):
        k1 = dv(th); k2 = dv(th + .5 * DT * k1); k3 = dv(th + .5 * DT * k2); k4 = dv(th + DT * k3); th = th + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t = round((s + 1) * DT, 6)
        if t >= 300 and abs(t - round(t)) < 1e-9: traj.append(np.mod(th, T2))
        if t in (300.0, 400.0, 500.0): snaps[t] = np.mod(th, T2)
    return np.array(traj), snaps
def comoving(traj, delta):
    D = np.zeros((N, N))
    for x in traj:
        dd = np.abs(x[:, None] - x[None, :]); dd = np.minimum(dd, T2 - dd); D = np.maximum(D, dd)
    A = D < delta; lab = -np.ones(N, int); c = 0
    for i in range(N):
        if lab[i] >= 0: continue
        stack = [i]; lab[i] = c
        while stack:
            j = stack.pop()
            for k in np.where(A[j] & (lab < 0))[0]: lab[k] = c; stack.append(k)
        c += 1
    sizes = np.bincount(lab); return int((sizes >= 0.05 * N).sum()), sizes
rng = np.random.default_rng(42); res = []; t0 = time.time()
for trial in range(80):
    coef = [(1.0, rng.uniform(-np.pi / 2, np.pi / 2)), (rng.uniform(0, 3), rng.uniform(-np.pi, np.pi)), (rng.uniform(0, 3), rng.uniform(-np.pi, np.pi))]
    th0 = rng.uniform(0, T2, N)
    traj, sn = sim(coef, th0, trial)
    gt = {str(dl): comoving(traj, dl)[0] for dl in (0.2, 0.35, 0.5)}
    th = sn[500.0]; r = dict(trial=trial, gt=gt, frac_in_clusters=float(comoving(traj, 0.35)[1][comoving(traj, 0.35)[1] >= 0.05 * N].sum() / N))
    r["ref"] = {str(t): kde_reference(sn[t])[0] for t in sn}
    r["graph"] = {str(t): C.graph_count(sn[t], eps, gate) for t in sn}
    _, peaks = kde_reference(th)
    if len(peaks) >= 2:
        sp = np.rad2deg(np.diff(np.r_[peaks, peaks[0] + T2])); r["ref_dev"] = float(np.max(np.abs(sp - 360 / len(peaks))))
    else: r["ref_dev"] = 0.0
    r["harmonic"] = C.harmonic_count(th); r["graph_md"] = C.graph_count(th, eps, gate); r["graph_md_dense"] = C.graph_count(th, eps, gate, dense=dense)
    r["H_eps"] = C.kde_peaks(C.kde_density(th, 1 / eps ** 2), thr_eps); r["H_lcv"] = C.kde_peaks(C.kde_density(th, C.lcv_concentration(th)), thr_lcv)
    gn, k = C.mixture_bic_gain(th, rng=np.random.default_rng(trial)); r["mix"] = 0 if gn <= mix_thr else k
    r["theta500"] = th.tolist(); res.append(r)
    print(trial, gt, r["ref"]["500.0"], r["graph_md"], r["H_lcv"], f"{time.time()-t0:.0f}s", flush=True)
json.dump(dict(gate=gate, states=res), open("out/dynamic_rev3.json", "w"))
