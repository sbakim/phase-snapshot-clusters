exec(open("rev/fig_threshold.py").read().split("apply_figure_style(sizes=(9,8,7))")[0])
apply_figure_style(sizes=(9,8,7))
import numpy as np, matplotlib.pyplot as plt, json
d=json.load(open("rev/out/dynamic_rev3.json")); st=d["states"]; pick={s["trial"]:s for s in st}
# Methods: fig_dynamical_clusters.png
# 1. Mean-field phase oscillators with three-harmonic coupling (random amplitudes and phase lags, seed 42), N = 200, Lorentzian gamma = 0.02,
#    K = 2, integrated to t = 500 from uniform random phases; 80 coupling functions.
# 2. Ground truth: oscillators co-moving (circular phase distance < 0.35 rad at every unit time in 300 <= t <= 500); clusters = connected
#    components holding >= 5% of N. Unequally spaced: >= 2 clusters and density-peak spacing deviating > 20 deg from equal spacing.
# 3. Methods applied to the snapshot at t = 500, all calibrated at alpha = 0.05 on uniform snapshots of N = 200.
# 4. a, b: snapshot histograms (72 bins) with ground-truth count and each method's count; c: fraction of states whose count equals the ground truth.
names=[("harmonic","harmonic scan"),("H_eps",r"KDE, $1/\varepsilon^2$"),("H_lcv","KDE, CV"),("mix","vM mixture"),("graph_md","graph"),("graph_md_dense","graph, dense rule")]
gt=lambda s:s["gt"]["0.35"]
un=[s for s in st if gt(s)>=2 and s["ref_dev"]>20]; ev=[s for s in st if s not in un]
fig=plt.figure(figsize=(7.2,2.9)); gs=fig.add_gridspec(1,3,width_ratios=[1,1,1.35],wspace=0.5)
for col,tr in enumerate((14,44)):
    s=pick[tr]; th=np.array(s["theta500"])
    ax=fig.add_subplot(gs[0,col]); ax.hist(np.rad2deg(th),bins=72,range=(0,360),color="#2c6aa0",lw=0)
    ax.set_xlim(0,360); ax.set_xticks([0,120,240,360]); ax.set_xlabel("phase (deg)"); ax.set_ylabel("oscillators")
    txt="\n".join([f"co-moving groups: {gt(s)}"]+[f"{lab}: {s[k]}" for k,lab in names])
    ax.text(0.98,0.97,txt,transform=ax.transAxes,ha="right",va="top",fontsize=7,linespacing=1.2)
    ax.set_ylim(0,ax.get_ylim()[1]*2.3); panel_letter(ax,"ab"[col],dx=-0.3)
axc=fig.add_subplot(gs[0,2]); x=np.arange(len(names)); w=0.38
for off,ss,colr,lab in ((-w/2,un,"#0b2545",f"unequally spaced (n = {len(un)})"),(w/2,ev,"#8fb0d8",f"other states (n = {len(ev)})")):
    k=[sum(s[m]==gt(s) for s in ss) for m,_ in names]; axc.bar(x+off,np.array(k)/len(ss),w,color=colr,label=lab)
    for xi,ki in zip(x+off,k): axc.text(xi,ki/len(ss)+0.02,str(ki),ha="center",va="bottom",fontsize=7,rotation=90)
axc.set_xticks(x); axc.set_xticklabels([lab for _,lab in names],rotation=40,ha="right"); axc.set_ylim(0,1.45); axc.set_yticks([0,0.5,1])
axc.spines["left"].set_bounds(0,1); axc.set_ylabel("agrees with ground truth"); axc.legend(loc="upper left",fontsize=7,bbox_to_anchor=(0,1.02)); panel_letter(axc,"c",dx=-0.22)
fig.savefig("manuscript/figures/fig_dynamical_clusters.png")
f1=render_check(fig,final_width_in=7.2,min_pt=7); print({k:v for k,v in f1.items() if v})
plt.close(fig)
