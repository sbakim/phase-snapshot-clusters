"""Round 4: alternative ground truths (complete linkage on the time-maximal distance; frequency-locked groups) and a 20-restart mixture.
Based on: Dynamical ground truth for the 80 three-harmonic states. Re-simulate each state (same coupling, initial phases and
frequencies as job_dynamic.py) to t=500. Ground truth: oscillators i, j are co-moving if their circular phase distance stays
below delta at every sampled time in 300 <= t <= 500 (sampled every 1 time unit); clusters are connected components of this
relation holding >= 5% of N. Snapshot methods are applied to the phases at t=500. Also records the counts at t=300 and 400."""
import numpy as np, json, time, sys
sys.path.insert(0, "."); import common as C
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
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
    traj = []; snaps = {}; un = {}
    for s in range(int(500 / DT)):
        k1 = dv(th); k2 = dv(th + .5 * DT * k1); k3 = dv(th + .5 * DT * k2); k4 = dv(th + DT * k3); th = th + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t = round((s + 1) * DT, 6)
        if t >= 300 and abs(t - round(t)) < 1e-9: traj.append(np.mod(th, T2))
        if t in (300.0, 400.0, 500.0): snaps[t] = np.mod(th, T2); un[t] = th.copy()
    return np.array(traj), snaps, (un[500.0] - un[300.0]) / 200.0
def maxdist(traj):
    D = np.zeros((N, N))
    for x in traj:
        dd = np.abs(x[:, None] - x[None, :]); dd = np.minimum(dd, T2 - dd); D = np.maximum(D, dd)
    return D
def complete_gt(D, delta):
    Z = linkage(squareform(D, checks=False), method="complete"); lab = fcluster(Z, t=delta, criterion="distance")
    sizes = np.bincount(lab); return int((sizes >= 0.05 * N).sum())
def comoving(traj, delta):
    D = maxdist(traj)
    A = D < delta; lab = -np.ones(N, int); c = 0
    for i in range(N):
        if lab[i] >= 0: continue
        stack = [i]; lab[i] = c
        while stack:
            j = stack.pop()
            for k in np.where(A[j] & (lab < 0))[0]: lab[k] = c; stack.append(k)
        c += 1
    sizes = np.bincount(lab); return int((sizes >= 0.05 * N).sum()), sizes
def freq_gt(nu, D, tol=2e-3, delta=1.0):
    order = np.argsort(nu); groups = []; cur = [order[0]]
    for a, b in zip(order[:-1], order[1:]):
        if nu[b] - nu[a] < tol: cur.append(b)
        else: groups.append(cur); cur = [b]
    groups.append(cur); n = 0
    for g in groups:
        if len(g) < 0.05 * N: continue
        sub = D[np.ix_(g, g)]
        if len(g) > 1:
            lab = fcluster(linkage(squareform(sub, checks=False), method="complete"), t=delta, criterion="distance"); sz = np.bincount(lab)
            n += int((sz >= 0.05 * N).sum())
        else: n += 1
    return n
rng = np.random.default_rng(42); res = []; t0 = time.time()
for trial in range(80):
    coef = [(1.0, rng.uniform(-np.pi / 2, np.pi / 2)), (rng.uniform(0, 3), rng.uniform(-np.pi, np.pi)), (rng.uniform(0, 3), rng.uniform(-np.pi, np.pi))]
    th0 = rng.uniform(0, T2, N)
    traj, sn, nu = sim(coef, th0, trial); D = maxdist(traj); th = sn[500.0]
    r = dict(trial=trial, gt_complete={str(dl): complete_gt(D, dl) for dl in (0.35, 0.5, 1.0)}, gt_freq=freq_gt(nu, D))
    gn, k = C.mixture_bic_gain(th, rng=np.random.default_rng(1000 + trial), **({}))
    r["mix20"] = None
    best = (np.inf, 0); N_ = len(th); bic0 = 2 * N_ * np.log(T2)
    for Kc in range(1, 6):
        ll, p = C.fit_vm_mixture(th, Kc, n_init=20, rng=np.random.default_rng(2000 + trial)); bic = -2 * ll + 3 * Kc * np.log(N_)
        if bic < best[0]: best = (bic, max(int(np.sum((p["kappa"] >= 2.0) & (p["w"][:Kc] >= 0.05))), 1))
    r["mix20_gain"] = float(bic0 - best[0]); r["mix20_k"] = best[1]
    res.append(r); print(trial, r["gt_complete"], r["gt_freq"], r["mix20_k"], f"{time.time()-t0:.0f}s", flush=True)
# null threshold for the 20-restart mixture gain at N=200
g = np.random.default_rng(31); null = []
for _ in range(200):
    x = g.uniform(0, T2, N); best = np.inf
    for Kc in range(1, 6):
        ll, p = C.fit_vm_mixture(x, Kc, n_init=20, rng=g); best = min(best, -2 * ll + 3 * Kc * np.log(N))
    null.append(2 * N * np.log(T2) - best)
thr = float(np.quantile(null, 0.95))
for r in res: r["mix20"] = 0 if r["mix20_gain"] <= thr else r["mix20_k"]
json.dump(dict(mix20_thr=thr, states=res), open("out/dynamic_rev4.json", "w"))
