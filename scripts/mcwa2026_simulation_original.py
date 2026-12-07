#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reproduction code for
"Graph-Theoretic Detection of Antiphase Synchronization in Oscillator Networks"
S. Bakim, KTO Karatay University -- MCWA-2026

This single script regenerates the four paper figures and prints every
numerical value quoted in the text (incoherent baseline, largest adjacency
eigenvalues, matched mean degrees, K=3 component fractions and algebraic
connectivity, the two-cluster thresholds, and the epsilon-robustness table).

Run:
    pip install numpy scipy networkx matplotlib
    python mcwa2026_simulation.py

Reproducibility: each experiment uses its own seeded generator, so results
are independent of call order. Networks use seed=1 (and seed=2 for the second
realization). Parameters follow Table 1 of the paper.
"""

import numpy as np
import networkx as nx
from scipy.sparse.csgraph import connected_components, laplacian
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# GLOBAL PARAMETERS  (Table 1)
# ----------------------------------------------------------------------
N_DEFAULT = 500      # network size; the mean-field threshold test uses 1200
KBAR      = 12       # target mean degree <k>
GAMMA     = 0.5      # Lorentzian half-width  ->  K1c = 2*GAMMA = 1.0
DT        = 0.05     # RK4 step for the network runs (mean field uses 0.02)

NAVY, RED, GREEN = "#1f4e79", "#C0392B", "#2e8b57"


# ----------------------------------------------------------------------
# CORE MODEL AND MEASUREMENTS
# ----------------------------------------------------------------------
def giant_component(G):
    c = max(nx.connected_components(G), key=len)
    return nx.convert_node_labels_to_integers(G.subgraph(c).copy())


def make_network(kind, N=N_DEFAULT, seed=1):
    """ER / WS / BA / SBM network with mean degree ~ KBAR.

    ER  : Erdos-Renyi, edge probability p_ER = <k>/(N-1)
    WS  : Watts-Strogatz ring, 12 neighbours, rewiring probability 0.1
    BA  : Barabasi-Albert, growth parameter m = KBAR//2 = 6
    SBM : four equal communities, intra-prob 0.085, inter-prob 0.006
    """
    if kind == "ER":
        G = nx.gnp_random_graph(N, KBAR / (N - 1), seed=seed)
    elif kind == "WS":
        G = nx.watts_strogatz_graph(N, KBAR, 0.1, seed=seed)
    elif kind == "BA":
        G = nx.barabasi_albert_graph(N, KBAR // 2, seed=seed)
    elif kind == "SBM":
        sizes = [N // 4] * 4
        P = np.full((4, 4), 0.006)
        np.fill_diagonal(P, 0.085)
        G = nx.stochastic_block_model(sizes, P, seed=seed)
    else:
        raise ValueError(kind)
    return giant_component(G)


def kuramoto_rhs(theta, omega, A, K, kbar, b=0.0):
    """dtheta/dt with optional b-weighted second-harmonic (biharmonic) term."""
    s, c = np.sin(theta), np.cos(theta)
    term1 = c * (A @ s) - s * (A @ c)                 # sum_j A_ij sin(th_j-th_i)
    if b == 0.0:
        return omega + (K / kbar) * term1
    s2, c2 = np.sin(2 * theta), np.cos(2 * theta)
    term2 = c2 * (A @ s2) - s2 * (A @ c2)             # sum_j A_ij sin 2(th_j-th_i)
    return omega + (K / kbar) * (term1 + b * term2)


def integrate(omega, A, kbar, K, theta0,
              T=60.0, t_trans=42.0, snap_every=30, b=0.0):
    """RK4 integration; returns steady-state snapshots.

    Network protocol: T=60, t_trans=42, snap_every=30 -> 12 snapshots.
    Each coupling value is restarted from the SAME supplied theta0
    (the same independently drawn initial phase vector), i.e. not continued
    from the previous coupling value.
    """
    theta = theta0.copy()
    n_steps = int(T / DT)
    tr = int(t_trans / DT)
    snaps = []
    for step in range(n_steps):
        k1 = kuramoto_rhs(theta,             omega, A, K, kbar, b)
        k2 = kuramoto_rhs(theta + 0.5*DT*k1, omega, A, K, kbar, b)
        k3 = kuramoto_rhs(theta + 0.5*DT*k2, omega, A, K, kbar, b)
        k4 = kuramoto_rhs(theta + DT*k3,     omega, A, K, kbar, b)
        theta = theta + (DT / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        if step >= tr and (step - tr) % snap_every == 0:
            snaps.append(np.mod(theta, 2 * np.pi))
    return snaps


def order_param(theta, m=1):
    """Generalized (Daido) order parameter r_m = |<e^{i m theta}>|."""
    return np.abs(np.mean(np.exp(1j * m * theta)))


def phase_adjacency(theta, eps):
    d = np.abs(theta[:, None] - theta[None, :])
    d = np.minimum(d, 2 * np.pi - d)                  # circular distance
    A = (d < eps).astype(float)
    np.fill_diagonal(A, 0.0)
    return A


def algebraic_connectivity(A):
    """Fiedler value (2nd-smallest Laplacian eigenvalue) of the phase graph.
    Equals 0 whenever the graph is disconnected (e.g. two antiphase clusters)."""
    L = laplacian(A, normed=False)
    w = np.linalg.eigvalsh(L)
    w = np.sort(w)
    return float(w[1]) if len(w) > 1 else 0.0


def phase_graph_metrics(theta, eps, macro_frac=0.05, with_fiedler=False):
    """Metrics of the phase-proximity graph at threshold eps.

    Returns: kappa (degree heterogeneity <k^2>/<k>^2), S1 (giant-component
    fraction), kbar (mean degree), ncomp_macro (components with >= macro_frac
    of the nodes), macro_fracs (their size fractions), and optionally the
    algebraic connectivity a2.
    """
    A = phase_adjacency(theta, eps)
    deg = A.sum(1)
    _, lab = connected_components(A, directed=False)
    sizes = np.sort(np.bincount(lab))[::-1]
    n = len(theta)
    macro = sizes[sizes >= macro_frac * n] / n
    kbar = deg.mean()
    kappa = (deg ** 2).mean() / kbar ** 2 if kbar > 0 else 0.0
    out = dict(kappa=kappa, S1=sizes[0] / n, kbar=kbar,
               ncomp_macro=len(macro), macro_fracs=macro)
    if with_fiedler:
        out["a2"] = algebraic_connectivity(A)
    return out


def finite_N_baseline(eps, N=N_DEFAULT):
    """Finite-N incoherent heterogeneity of the circular RGG:
        kappa_inc = 1 + (1-p)/((N-1) p),   p = eps/pi.
    (Poisson value 1 is recovered as N->inf.)"""
    p = eps / np.pi
    return 1.0 + (1.0 - p) / ((N - 1) * p)


# ----------------------------------------------------------------------
# FIGURE 1 -- incoherent baseline (circular random geometric graph)
# ----------------------------------------------------------------------
def figure1_baseline(n_real=60):
    rng = np.random.default_rng(11)
    eps_list = np.array([0.05, 0.10, 0.20, 0.30])
    N = N_DEFAULT

    # mean degree vs eps, averaged over n_real uniform-phase draws
    meas_deg = []
    for e in eps_list:
        ds = [phase_graph_metrics(rng.uniform(0, 2*np.pi, N), e)["kbar"]
              for _ in range(n_real)]
        meas_deg.append(np.mean(ds))
    analytic = (N - 1) * eps_list / np.pi
    rel_err = np.abs(np.array(meas_deg) - analytic) / analytic

    # incoherent kappa at eps=0.10, one bar per "topology" slot (topology
    # is irrelevant at K=0: phases are uniform), averaged over n_real draws
    kap = {t: np.mean([phase_graph_metrics(rng.uniform(0, 2*np.pi, N), 0.10)["kappa"]
                       for _ in range(n_real)]) for t in ["ER", "WS", "BA", "SBM"]}
    base = finite_N_baseline(0.10, N)

    print("[Fig 1] analytic <k_G>   :", np.round(analytic, 3))
    print("[Fig 1] measured <k_G>   :", np.round(meas_deg, 3))
    print("[Fig 1] relative error   :", np.round(rel_err, 4), " (max %.2f%%)" % (100*rel_err.max()))
    print("[Fig 1] finite-N baseline kappa_inc(eps=0.10) = %.3f" % base)
    print("[Fig 1] measured kappa   :", {k: round(v, 3) for k, v in kap.items()})

    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.6))
    a.plot(eps_list, analytic, "-k", label=r"analytic $(N-1)\varepsilon/\pi$")
    a.plot(eps_list, meas_deg, "o", color=RED, ms=7, label="measured (K=0)")
    a.set_xlabel(r"$\varepsilon$ (rad)")
    a.set_ylabel(r"incoherent mean degree $\langle k_G\rangle$")
    a.set_title("Incoherent baseline: theory vs. simulation"); a.legend(fontsize=8)
    xs = np.arange(4)
    b.bar(xs, [kap[t] for t in ["ER", "WS", "BA", "SBM"]], color=NAVY, width=0.6)
    b.axhline(base, ls="--", color="k", label=r"finite-$N$ baseline $\kappa_{\rm inc}=%.3f$" % base)
    b.set_xticks(xs); b.set_xticklabels(["ER", "WS", "BA", "SBM"])
    b.set_ylim(1.0, 1.12); b.set_ylabel(r"$\kappa$ at $K=0$")
    b.set_title(r"Incoherent heterogeneity $\approx$ finite-$N$ baseline")
    b.legend(fontsize=8)
    fig.tight_layout(); fig.savefig("fig1_baseline.png", dpi=150); plt.close(fig)


# ----------------------------------------------------------------------
# FIGURE 2 -- r and kappa across topologies (two realizations averaged)
# ----------------------------------------------------------------------
def figure2_r_vs_kappa(realizations=(1, 2)):
    K_LIST = np.linspace(0.0, 4.0, 21)                # Delta K = 0.2
    EPS = 0.10
    TOPOS = ["ER", "WS", "BA", "SBM"]
    labels = {"ER": "Erdos-Renyi", "WS": "Watts-Strogatz",
              "BA": "Barabasi-Albert", "SBM": "Modular (SBM)"}
    base = finite_N_baseline(EPS)
    lam_report = {}

    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4))
    for ax, topo in zip(axes.ravel(), TOPOS):
        rr_all, kk_all, lam_list = [], [], []
        for s in realizations:                         # two independent realizations
            rng = np.random.default_rng(100 + s)
            G = make_network(topo, seed=s); A = nx.to_numpy_array(G)
            n = len(A); kb = A.sum(1).mean()
            lam_list.append(float(np.max(np.linalg.eigvalsh(A))))
            om = GAMMA * rng.standard_cauchy(n)        # frequency realization
            th0 = rng.uniform(0, 2*np.pi, n)           # initial phase vector
            rr, kk = [], []
            for K in K_LIST:
                snaps = integrate(om, A, kb, K, th0)   # ordinary Kuramoto (b=0)
                rr.append(np.mean([order_param(s_, 1) for s_ in snaps]))
                kk.append(np.mean([phase_graph_metrics(s_, EPS)["kappa"] for s_ in snaps]))
            rr_all.append(rr); kk_all.append(kk)
        rr = np.mean(rr_all, 0); kk = np.mean(kk_all, 0)
        rr_sd = np.std(rr_all, 0); kk_sd = np.std(kk_all, 0)
        lam_report[topo] = lam_list[0]                 # representative (seed=1)

        ax.errorbar(K_LIST, rr, yerr=rr_sd, fmt="o-", color=NAVY, ms=4,
                    capsize=2, label="order param. r")
        axk = ax.twinx()
        axk.errorbar(K_LIST, kk, yerr=kk_sd, fmt="s--", color=RED, ms=4,
                     capsize=2, label=r"$\kappa$ phase-graph")
        axk.axhline(base, ls=":", color=RED, alpha=0.6)
        ax.set_title(rf"{labels[topo]} ($\lambda_{{\max}}\approx${lam_list[0]:.1f})")
        ax.set_ylabel("r"); axk.set_ylabel(r"$\kappa$")
        if topo in ("SBM", "BA"): ax.set_xlabel("coupling K")
    fig.tight_layout(); fig.savefig("fig2_r_vs_kappa.png", dpi=150); plt.close(fig)
    print("[Fig 2] lambda_max (seed=1):", {k: round(v, 1) for k, v in lam_report.items()})
    return lam_report


# ----------------------------------------------------------------------
# FIGURE 3 -- biharmonic hidden two-cluster state + K=3 diagnostics
# ----------------------------------------------------------------------
def figure3_biharmonic():
    rng = np.random.default_rng(7)
    b = 2.0; eps = 0.30
    G = make_network("ER", seed=1); A = nx.to_numpy_array(G)
    n = len(A); kb = A.sum(1).mean()
    om = GAMMA * rng.standard_cauchy(n)
    th0 = rng.uniform(0, 2*np.pi, n)
    Kg = np.linspace(0.0, 4.0, 21)                     # Delta K = 0.2 (as Fig 2)
    R1, R2, S = [], [], []
    for K in Kg:
        snaps = integrate(om, A, kb, K, th0, b=b)
        R1.append(np.mean([order_param(s_, 1) for s_ in snaps]))
        R2.append(np.mean([order_param(s_, 2) for s_ in snaps]))
        S.append(np.mean([phase_graph_metrics(s_, eps)["S1"] for s_ in snaps]))

    snap = integrate(om, A, kb, 3.0, th0, b=b)[-1]     # K=3.0 diagnostics
    m = phase_graph_metrics(snap, eps, with_fiedler=True)
    print("[Fig 3] K=3.0: r1=%.3f  r2=%.3f  C_macro=%d  fracs=%s  a2=%.4f"
          % (order_param(snap, 1), order_param(snap, 2), m["ncomp_macro"],
             np.round(m["macro_fracs"], 3), m["a2"]))

    fig, (a, bx) = plt.subplots(1, 2, figsize=(9, 3.8))
    a.plot(Kg, R1, "o-", color=NAVY, ms=4, label=r"$r_1$")
    a.plot(Kg, R2, "s-", color=RED, ms=4, label=r"$r_2$")
    a.plot(Kg, S,  "^-", color=GREEN, ms=4, label=r"$S_1$")
    a.set_xlabel("coupling K"); a.set_ylabel("value")
    a.set_title(r"$r_1$ blind; graph sees two clusters ($\gamma=0.5,\ b=2$)")
    a.legend(fontsize=8, loc="center right")
    bx.hist(snap, bins=40, color="#555", alpha=0.85)
    bx.set_xlabel(r"phase $\theta_i$ at $K=3$"); bx.set_ylabel("count")
    bx.set_title("Bimodal distribution (antiphase)")
    fig.tight_layout(); fig.savefig("fig3_biharmonic.png", dpi=150); plt.close(fig)
    return m


# ----------------------------------------------------------------------
# FIGURE 4 -- mean-field threshold validation  K2c = 2 gamma / b
# ----------------------------------------------------------------------
def mf_run(K, b, gam, om, th0, T=70.0, t_trans=45.0, dt=0.02):
    """All-to-all (mean-field) biharmonic Kuramoto.
    Mean-field protocol: T=70, transient=45, and r2 averaged over ALL
    post-transient integration steps (no snapshot subsampling)."""
    th = th0.copy(); ns = int(T / dt); tr = int(t_trans / dt); r2 = []; r1 = []
    def dv(t):
        z1 = np.mean(np.exp(1j*t)); z2 = np.mean(np.exp(2j*t))
        return om + K*(np.imag(z1*np.exp(-1j*t)) + b*np.imag(z2*np.exp(-2j*t)))
    for st in range(ns):
        k1 = dv(th); k2 = dv(th+0.5*dt*k1); k3 = dv(th+0.5*dt*k2); k4 = dv(th+dt*k3)
        th = th + (dt/6)*(k1 + 2*k2 + 2*k3 + k4)
        if st >= tr:
            r2.append(np.abs(np.mean(np.exp(2j*th))))
            r1.append(np.abs(np.mean(np.exp(1j*th))))   # first harmonic stays ~0 (antiphase)
    return np.mean(r2), np.mean(r1)


def figure4_threshold():
    rng = np.random.default_rng(7)
    Nmf = 1200
    om = GAMMA * rng.standard_cauchy(Nmf)
    th0 = rng.uniform(0, 2*np.pi, Nmf)
    bs = [2.0, 3.0, 4.0, 5.0]
    meas, pred, curves, r1max = [], [], {}, []
    for b in bs:
        # 30 equally spaced couplings from 0.05 to 3*K2c_pred(b) for each b
        Kg = np.linspace(0.05, 3 * (2 * GAMMA / b), 30)
        res = [mf_run(K, b, GAMMA, om, th0) for K in Kg]
        R2 = np.array([r[0] for r in res]); R1 = np.array([r[1] for r in res])
        curves[b] = (Kg, R2); r1max.append(R1.max())
        y = R2 ** 2
        mask = (R2 > 0.08) & (R2 < 0.42)               # linear-fit window
        coef = np.polyfit(Kg[mask], y[mask], 1)        # fit r2^2 vs K
        meas.append(-coef[1] / coef[0])                # extrapolate to r2^2 = 0
        pred.append(2 * GAMMA / b)
    err = [abs(m-p)/p for m, p in zip(meas, pred)]
    slope = float(np.dot(pred, meas) / np.dot(pred, pred))   # origin-constrained slope
    print("[Fig 4] predicted 2g/b :", [round(p, 3) for p in pred])
    print("[Fig 4] measured  K2c  :", [round(m, 3) for m in meas])
    print("[Fig 4] rel. error     :", [round(100*e, 1) for e in err], "%")
    print("[Fig 4] origin slope   :", round(slope, 3))
    print("[Fig 4] max r1 (sweeps):", round(max(r1max), 3))

    fig, (a, bx) = plt.subplots(1, 2, figsize=(9, 3.8))
    for b in bs:
        Kgb, R2b = curves[b]
        a.plot(Kgb, R2b**2, "o-", ms=3, label=f"b={int(b)}")
        # fit line over the window, for visual reference
        y = R2b**2; mask = (R2b > 0.08) & (R2b < 0.42)
        c = np.polyfit(Kgb[mask], y[mask], 1)
        xf = np.linspace(-c[1]/c[0], Kgb[mask].max(), 20)
        a.plot(xf, c[0]*xf + c[1], "-", lw=1, alpha=0.5, color="gray")
        a.axvline(2*GAMMA/b, ls=":", alpha=0.4)
    a.set_xlabel("coupling K"); a.set_ylabel(r"$r_2^2$")
    a.set_title(r"$r_2^2$ linear above onset (fit lines)"); a.legend(fontsize=8)
    bx.plot(pred, meas, "o", color=RED, ms=8)
    lim = [0, max(pred)*1.1]; bx.plot(lim, lim, "-k", alpha=0.6, label="identity")
    xs = np.linspace(0, max(pred)*1.1, 20)
    bx.plot(xs, slope*xs, "--", color=RED, alpha=0.85, label=f"slope {slope:.2f}")
    bx.set_xlabel(r"predicted $2\gamma/b$"); bx.set_ylabel(r"measured $K_{2c}$")
    bx.set_title("Threshold validation"); bx.legend(fontsize=8)
    fig.tight_layout(); fig.savefig("fig4_threshold.png", dpi=150); plt.close(fig)
    return list(zip(bs, pred, meas))


# ----------------------------------------------------------------------
# EPSILON-ROBUSTNESS of the cluster conclusion (K=3, b=2, ER)
# ----------------------------------------------------------------------
def epsilon_robustness():
    rng = np.random.default_rng(7)
    G = make_network("ER", seed=1); A = nx.to_numpy_array(G)
    n = len(A); kb = A.sum(1).mean()
    om = GAMMA * rng.standard_cauchy(n)
    th0 = rng.uniform(0, 2*np.pi, n)
    snap = integrate(om, A, kb, 3.0, th0, b=2.0)[-1]   # fixed two-cluster state
    print("[eps-robustness] K=3.0, b=2, ER  (state fixed; vary only eps):")
    print("   eps  C_macro   N1/N   N2/N")
    for eps in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
        m = phase_graph_metrics(snap, eps)
        fr = m["macro_fracs"]
        f1 = fr[0] if len(fr) > 0 else 0.0
        f2 = fr[1] if len(fr) > 1 else 0.0
        print("  %.2f     %d      %.3f  %.3f" % (eps, m["ncomp_macro"], f1, f2))


# ----------------------------------------------------------------------
def mean_degrees():
    print("[mean degrees] (seed=1):",
          {t: round(make_network(t, seed=1).number_of_edges()*2/make_network(t, seed=1).number_of_nodes(), 3)
           for t in ["ER", "WS", "BA", "SBM"]})


if __name__ == "__main__":
    print("=== MCWA-2026 reproduction ===")
    mean_degrees()
    figure1_baseline()
    figure2_r_vs_kappa()
    figure3_biharmonic()
    epsilon_robustness()
    figure4_threshold()
    print("=== done: four figures written ===")
