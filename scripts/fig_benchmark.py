import glob as _glob, os, pathlib
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = lambda *a, **k: None
    panel_crops = lambda *a, **k: {}
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())
import numpy as np, matplotlib.pyplot as plt, json, pandas as pd
apply_figure_style(sizes=(9,8,7))
b=json.load(open("rev/out/benchmark_rev2.json")); df=pd.DataFrame(b["cases"])
meth=[("R","harmonic scan"),("H_eps",r"KDE, $1/\varepsilon^2$"),("H_lcv","KDE, CV"),("MIX","vM mixture"),("G_kappa",r"graph, $\kappa$ gate"),("G_md",r"graph, $\bar k$ gate"),("G_md_dense",r"graph, $\bar k$ + dense")]
rows=[("V0",None)]+[(c,k) for c in ["V1","V2","V3","V4","V5"] for k in (8,25,80)]
lab={"V0":"uniform (no false alarm)","V1":"50/50 at 0°, 180°","V2":"70/30 at 0°, 180°","V3":"50/50 at 0°, 120°","V4":"3 groups, uneven","V5":"1 cluster + background"}
# Methods: fig_benchmark.png
# 1. Synthetic snapshots of N = 30, 100, 500 phases: von Mises clusters (concentration c = 8, 25, 80) in five arrangements, 50 draws per cell.
# 2. Every method calibrated to a 5% false-alarm rate on 1000 uniform snapshots: harmonic scan (Bonferroni-Rayleigh threshold, count = dominant m),
#    von Mises KDE with concentration 1/eps^2 or leave-one-out CV (maxima above the null 95th percentile of the maximum density),
#    von Mises mixture + uniform by EM with BIC (gain over uniform above its null 95th percentile), graph at the exact eps_0.05(N) with a kappa gate,
#    a mean-degree gate (95th percentile of the mean degree in 20 000 uniform snapshots), or the same gate counting only components denser than an incoherent neighbourhood.
# 3. Cell: fraction of draws whose cluster count equals the true count; first row: 1 - false-alarm rate on 1000 fresh uniform snapshots.
fig,axs=plt.subplots(1,3,figsize=(6.45,4.9),sharey=True,gridspec_kw=dict(wspace=0.05))
for ax,N in zip(axs,(30,100,500)):
    M=[]
    for c,k in rows:
        if c=="V0": M.append([1-b["size"][str(N)][m] for m,_ in meth])
        else: M.append([df[(df.N==N)&(df.case==c)&(df.c==k)&(df.method==m)].correct.values[0] for m,_ in meth])
    M=np.array(M); im=ax.imshow(M,cmap="Blues",vmin=0,vmax=1,aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            s=f"{M[i,j]:.2f}"; s={"1.00":"1","0.00":"0"}.get(s,s.lstrip("0"))
            ax.text(j,i,s,ha="center",va="center",fontsize=7,color="white" if M[i,j]>0.6 else "#0b2545")
    ax.set_xticks(range(len(meth))); ax.set_xticklabels([m[1] for m in meth],rotation=55,ha="right"); ax.set_title(f"N = {N}",loc="center")
    ax.axhline(0.5,color="white",lw=2)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([lab[c] if c=="V0" else (lab[c]+", c = "+str(k) if k==8 else f"c = {k}") for c,k in rows])
    ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
cb=fig.colorbar(im,ax=axs,fraction=0.02,pad=0.015); cb.set_label("fraction counted correctly")
for ax_,l in zip(axs,"abc"): panel_letter(ax_,l,dx=-0.06,dy=1.03)
fig.savefig("manuscript/figures/fig_benchmark.png")
f2=render_check(fig,final_width_in=7.2,min_pt=7); print({k:(v[:3],len(v)) for k,v in f2.items() if v})
from PIL import Image; print(Image.open("manuscript/figures/fig_benchmark.png").size[0]/400)
plt.close(fig)