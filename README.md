# Code and data: Counting clusters in phase snapshots of multistable oscillator populations

Sumeyye Bakim, Nurten Urlu Ozalan, Erdi Gulbahce (KTO Karatay University, Konya, Turkiye)

Code and data that reproduce every figure, table and quoted number of the article
"Counting clusters in phase snapshots of multistable oscillator populations" (submitted to Physical Review E).
If you use this material, please cite the archived release (DOI on the Zenodo record) and the article.

Python 3.13 with numpy, scipy, pandas, matplotlib (`pip install -r requirements.txt`; versions in `VERSIONS.txt`). Run `sh setup_layout.sh` to recreate the folder layout that the scripts expect
(jobs run from `work/rev`, figure scripts from `work/`). `scripts/common.py` holds the null law, calibrated threshold, mean-degree
moments, gap-rule components and all counting methods. `full_analysis_notebook.ipynb` records every computation in the order it was run.

## Map from the paper to scripts and outputs

| Paper item | Script | Output |
|---|---|---|
| Fig. 1, Sec. III A (spacing law, thresholds, Monte Carlo 0.01120) | `re_fig_fourier_bispectrum.py` (null part); notebook | `null_calibration_values.json`, `out_small_checks.json` |
| Sec. III B (gate moments, sizes 0.064/0.043 etc.) | `job_benchmark2.py` | `benchmark_rev2.json` (`gate_size_20000`) |
| Fig. 2, Sec. III C (Fourier and cubic identities, homometric pair) | `re_fig_fourier_bispectrum.py`; notebook | `fourier_identity_points.json`, `out_fourier_check2.json`, `out_identity_checks.json`, `homometric.csv` |
| Sec. III D, Fig. 7 (fragmentation) | `re_fig_detectability.py` | `detectability_check.csv`, `out_small_checks.json` |
| Fig. 3 (a, b), Sec. IV A-B (self-consistent families, fold) | `job_selfconsistency.py` | `selfconsistency_v1.json`, `selfconsistency_v2.json` |
| Fig. 3 (a, b) symbols, Sec. IV B (sweeps, relaxation) | `job_multistab.py` | `multistab.json` |
| Sec. IV B (escapes from incoherence in onset runs) | `job_onset2.py` | `onset2_N*.json` |
| Sec. IV B (folds of the one-sided and partial families), Sec. IV C (gain, symmetry-broken states) | `job_audit_sc.py` (uses `sc_accurate.py`); earlier grid estimates in `job_symbreak.py` | `audit_sc.json`; `symbreak.json` |
| Sec. IV A-C, Fig. 4, Appendix B (high-accuracy solver: balanced branch, fold, logarithmic stationary gain of Eq. (10), symmetry-broken states at equal split and at a 55% split) | `sc_accurate.py`, `job_audit_sc.py`, `fig_loggain.py` | `audit_sc.json` |
| Sec. IV A (agreement of the 3000-quantile and high-accuracy one-sided families; Levenberg-Marquardt re-solution of the ier = 5 points) | `job_audit_sc_recheck.py` | `audit_sc_recheck.json` |
| Sec. II A, IV B (time-step halving, clipping of Cauchy samples, 150 vs 300 time units per sweep step, cluster counts at dt = 0.01) | `job_audit_dt.py` | `audit_dt.json` |
| Sec. V A (40-run check, escape criterion, run-bootstrap intervals), Sec. V C (reference sensitivity, Wilson intervals, McNemar tests) | `job_null_K04_b2.py`, `job_audit_detectors.py` | `null_K04_b2_check.json`, `audit_detectors.json` |
| Fig. 3 (c), Sec. IV C (imbalance) | `job_imbalance3.py` (K = 0.55), `job_imbalance2.py` (K = 0.7, 0.9) | `imbalance3_K055.json`, `imbalance2_N*.json` |
| Table II, Sec. V A (false alarms, linear response) | `job_benchmark2.py`, `job_spacing_lr.py` | `benchmark_rev2.json`, `spacing_and_lr.json`, `null_K04_b2_check.json` |
| Fig. 5 (a), Sec. V B (growth rates) | notebook (prepared start); `job_growth_random2.py` (random start) | `growth_rates.json`, `growth_random2.json` |
| Fig. 5 (b), Sec. V B (time-averaged onset) | `job_onset2.py` | `onset2_N*.json` |
| Fig. 6, Sec. V C (dynamical states, co-moving ground truth) | `job_dynamic.py`, `job_dynamic2.py` (calibration thresholds), `job_dynamic3.py` (co-moving ground truth, snapshot counts at t = 500), `fig_dynamical_gt.py` | `dynamic_rev3.json` (thresholds read from `dynamic_rev.json`, `dynamic_rev2.json`) |
| Sec. V C (frequency-locked + complete-linkage ground truth; 20-restart mixture) | `job_dynamic4.py` | `dynamic_rev4.json` |
| Fig. 8, Appendix A (synthetic benchmark, spacing tests) | `job_benchmark2.py`, `fig_benchmark.py`, `job_spacing_lr.py` | `benchmark_rev2.json`, `spacing_and_lr.json` |
| Fig. 3 / 4 / 5 / 6 drawing | `fig_bifurcation.py`, `fig_loggain.py`, `fig_onset.py` (saves `fig_threshold.png`), `fig_dynamical_gt.py` | `figures/` |
| Preliminary study (MCWA 2026), reproduced unchanged | `mcwa2026_simulation_original.py` | measured onsets 0.430, 0.279, 0.216, 0.169 for b = 2-5 |

`outputs/superseded/` holds outputs of earlier protocol versions (normal-approximation gate; uncontrolled imbalance start; single-window
onset fits). They are not used in the paper and are kept for transparency.

Notes.
- The `job_audit_*.py` scripts run from `work/audit` (created by `setup_layout.sh`); `job_audit_sc.py` needs only `sc_accurate.py`.
  The curves of Fig. 3 come from the 3000-quantile solver in `job_selfconsistency.py`; they agree with the high-accuracy solver to
  2e-4 in K along the one-sided family (`audit_sc_recheck.json`). `sc_accurate.py` integrates the locked oscillators along the
  stable branches of the field by adaptive quadrature, evaluates the time averages of drifting oscillators exactly by residues, and
  integrates over the logarithm of the distance from the locking edges with composite Gauss-Legendre quadrature (details in its docstring).
- In `audit_sc.json`, some roots carry the scipy `fsolve` flag `ier = 5` ("not making good progress"). This flag appears when the
  iteration has already reached round-off: the stored relative residuals of these points are below 2e-12, and re-solving them with
  Levenberg-Marquardt (`job_audit_sc_recheck.py`) reproduces r1 to a relative 1.5e-9 or better.
- `symbreak.json` holds the earlier grid-solver estimates of the gain and of the symmetry-broken states; the paper quotes the
  adaptive-quadrature values in `audit_sc.json`, which replace them (the grid solver could not resolve the logarithmic gain).
- In `graph_count` (`common.py`) a snapshot that passes the gate but has no macroscopic component is counted as one cluster.
- `dynamic_rev.json` and `dynamic_rev2.json` also contain counts for the final states at t = 120 against a kernel-density reference
  (33 unequally spaced states); the paper uses the snapshots at t = 500 and the dynamical ground truths in `dynamic_rev3.json` and
  `dynamic_rev4.json` (27 and 29 unequally spaced states).
- Figure scripts first try to load an optional plotting-style helper; when it is absent they fall back to matplotlib defaults
  (the try/except block at the top), so figures differ only in styling. `fig_threshold.py` is used only as the source of that
  loader block; Fig. 4 is drawn by `fig_onset.py`.
- Package versions used: see `VERSIONS.txt`.
