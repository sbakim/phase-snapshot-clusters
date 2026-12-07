"""Detector statistics for the 80 three-harmonic states and the 40-run false-alarm check. Writes audit_detectors.json.
For each reference (co-moving single linkage at delta = 0.2, 0.35, 0.5; frequency groups split by complete linkage at 1 rad;
complete linkage at delta = 0.5): number of agreeing states per method, Wilson 95% intervals for the graph and the
cross-validated kernel estimate, an exact two-sided McNemar test between them, and their over/under-counts.
For the 40 runs at K = 0.4, b = 2 (11 snapshots each): escaped runs (time-averaged r1 > 0.15) and run-bootstrap 95% intervals."""
import numpy as np, json, os
from scipy.stats import binomtest
here = os.path.dirname(os.path.abspath(__file__)); out_dir = os.path.join(here, "..", "rev", "out")
d3 = json.load(open(os.path.join(out_dir, "dynamic_rev3.json")))["states"]
d4 = {s["trial"]: s for s in json.load(open(os.path.join(out_dir, "dynamic_rev4.json")))["states"]}
def wilson(k, n, z=1.959964):
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n); return [round(c - h, 3), round(c + h, 3)]
refs = {"single_0.2": lambda s: s["gt"]["0.2"], "single_0.35": lambda s: s["gt"]["0.35"], "single_0.5": lambda s: s["gt"]["0.5"],
        "freq_complete": lambda s: d4[s["trial"]]["gt_freq"], "complete_0.5": lambda s: d4[s["trial"]]["gt_complete"]["0.5"]}
methods = ["graph_md", "H_lcv", "H_eps", "graph_md_dense", "harmonic", "mix"]
res = {}
for name, f in refs.items():
    gt = np.array([f(s) for s in d3]); n = len(gt)
    acc = {m: int(sum(s[m] == g for s, g in zip(d3, gt))) for m in methods}
    acc["mix20"] = int(sum(d4[s["trial"]]["mix20"] == g for s, g in zip(d3, gt)))
    g_ok = np.array([s["graph_md"] == g for s, g in zip(d3, gt)]); k_ok = np.array([s["H_lcv"] == g for s, g in zip(d3, gt)])
    b = int(np.sum(g_ok & ~k_ok)); c = int(np.sum(~g_ok & k_ok)); p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    gv = np.array([s["graph_md"] for s in d3]); kv = np.array([s["H_lcv"] for s in d3])
    res[name] = dict(acc=acc, ci_graph=wilson(acc["graph_md"], n), ci_kde=wilson(acc["H_lcv"], n), mcnemar=[b, c, round(float(p), 3)],
                     graph_over_under=[int(np.sum(gv > gt)), int(np.sum(gv < gt))], kde_over_under=[int(np.sum(kv > gt)), int(np.sum(kv < gt))])
    print(name, res[name])
runs = json.load(open(os.path.join(out_dir, "null_K04_b2_check.json")))
esc = np.array([r["r1_mean"] > 0.15 for r in runs]); gfa = np.array([r["graph_fa"] for r in runs]); hfa = np.array([r["harm_fa"] for r in runs])
rng = np.random.default_rng(0)
def boot(x, B=20000):
    m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]); return [round(float(x.mean()), 3), round(float(np.quantile(m, 0.025)), 3), round(float(np.quantile(m, 0.975)), 3)]
res["null40"] = dict(escaped=int(esc.sum()), r1_escaped=sorted(round(r["r1_mean"], 3) for r in runs if r["r1_mean"] > 0.15),
                     graph_escaped=round(float(gfa[esc].mean()), 3), graph_all=boot(gfa), graph_nonesc=boot(gfa[~esc]), harm_all=boot(hfa), harm_nonesc=boot(hfa[~esc]))
print("null40", res["null40"])
json.dump(res, open(os.path.join(here, "audit_detectors.json"), "w"), indent=1)
