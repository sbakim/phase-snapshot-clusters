exec(open("rev/fig_threshold.py").read().split("apply_figure_style(sizes=(9,8,7))")[0])
apply_figure_style(sizes=(9,8,7))
import numpy as np, matplotlib.pyplot as plt, json
d = json.load(open("rev/out/audit_sc.json"))
# Methods: fig_loggain.png
# 1. Stationary self-consistency map of the biharmonic model (b = 2, Lorentzian gamma = 0.5) evaluated with sc_accurate.py
#    (locked oscillators integrated along the stable branches of the field; drift averages exact by residues).
# 2. a: gain R1/r1 of the balanced state (equal split, r2 fixed at sqrt(1 - K2c/K)) for an imposed r1 = 1e-2 ... 1e-8 (points);
#    lines: G0 + (K g(K b r2)/2) ln(1/r1), the asymptote of Eq. (10), with G0 taken from the smallest r1; dotted: gain 1.
# 3. b: r1 of the equal-split stationary states solving both self-consistency conditions (points; relative residuals < 2e-12);
#    grey line: exp[-(1 - G0)/c], the r1 at which the asymptotic gain with r2 held at the balanced value equals 1;
#    dashed: finite-size level N^(-1/2) for N = 9600.
fig, (a, b) = plt.subplots(2, 1, figsize=(3.4, 4.6), gridspec_kw=dict(hspace=0.55))
deltas = np.array(d["gain"]["deltas"]); x = np.log(1 / deltas)
cols = {0.55: "#9ecae1", 0.65: "#4292c6", 0.75: "#08306b"}
for K, col in cols.items():
    row = next(r for r in d["gain"]["rows"] if abs(r["K"] - K) < 1e-9)
    xx = np.linspace(x.min() - 0.3, x.max() + 0.3, 50)
    a.plot(xx, row["G0"] + row["c_pred"] * xx, color=col, lw=1.0, zorder=1)
    a.plot(x, row["G"], "o", ms=3.8, color=col, zorder=2)
    a.text(xx[-1] + 0.4, row["G0"] + row["c_pred"] * xx[-1], f"K = {K:.2f}", color=col, va="center", fontsize=8)
a.axhline(1.0, color="0.5", lw=0.7, ls=":")
a.set_xlabel(r"$\ln(1/r_1)$"); a.set_ylabel(r"stationary gain $R_1/r_1$")
a.set_xlim(3.8, 22.5); a.set_xticks([5, 10, 15, 20])
a.set_title("Gain grows linearly in ln(1/r$_1$)", loc="left")
sb = d["symbreak_equal_split"]
Ks = np.array([r["K"] for r in sb]); r1 = np.array([r["r1"] for r in sb])
rows = d["gain"]["rows"]; Kg = np.array([r["K"] for r in rows]); est = np.array([np.exp(-(1 - r["G0"]) / r["c_pred"]) if r["G0"] < 1 else np.nan for r in rows])
b.plot(Kg, est, color="0.6", lw=1.0, zorder=1)
b.plot(Ks, r1, "o", ms=4, color="#08306b", zorder=2)
b.axhline(9600 ** -0.5, color="0.3", lw=0.8, ls="--")
b.text(0.745, 9600 ** -0.5 * 1.6, r"$N^{-1/2}$, $N=9600$", ha="right", va="bottom", fontsize=8, color="0.3")
b.set_yscale("log"); b.set_ylim(1e-6, 0.12)
b.set_yticks([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]); b.set_yticklabels(["$10^{-6}$", "$10^{-5}$", "$10^{-4}$", "$10^{-3}$", "$10^{-2}$", "$10^{-1}$"])
b.set_xlabel("coupling K"); b.set_ylabel(r"$r_1$ at equal split")
b.set_xlim(0.505, 0.765)
b.set_title("Symmetry-broken stationary states", loc="left")
panel_letter(a, "a", dx=-0.2); panel_letter(b, "b", dx=-0.2)
fig.savefig("manuscript/figures/fig_loggain.png")
