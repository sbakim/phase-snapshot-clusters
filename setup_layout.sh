#!/bin/sh
# Recreate the folder layout the scripts expect: rev/ (scripts) with rev/out/ (outputs), stage2/, stage4/, figures_paper/, manuscript/figures/.
set -e
mkdir -p work/audit work/rev/out work/stage2 work/stage3 work/stage4 work/figures_paper work/manuscript/figures
cp scripts/*.py work/rev/; cp scripts/dyn_helpers.py work/stage3/
for f in outputs/*.json; do cp "$f" work/rev/out/; done
mv work/rev/out/out_small_checks.json work/rev/out/out_identity_checks.json work/rev/out/out_fourier_check2.json work/rev/ 2>/dev/null || true
cp outputs/homometric.csv outputs/detectability_check.csv work/stage2/
mv work/rev/out/growth_rates.json work/stage4/
mv work/rev/out/fourier_identity_points.json work/rev/out/null_calibration_values.json work/figures_paper/
cp scripts/sc_accurate.py scripts/job_audit_*.py work/audit/; cp outputs/audit_sc.json work/audit/ 2>/dev/null || true
echo "Run jobs from work/rev (python job_xxx.py); run figure scripts from work/ (python rev/fig_xxx.py); audit jobs from work/audit."
