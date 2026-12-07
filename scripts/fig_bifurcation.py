exec(open("rev/fig_threshold.py").read().split("apply_figure_style(sizes=(9,8,7))")[0])
apply_figure_style(sizes=(9,8,7))
import numpy as np, matplotlib.pyplot as plt, json
v1=json.load(open("rev/out/selfconsistency_v1.json")); v2=json.load(open("rev/out/selfconsistency_v2.json")); ms=json.load(open("rev/out/multistab.json"))
im3=json.load(open("rev/out/imbalance3_K055.json")); im2=json.load(open("rev/out/imbalance2_N9600.json"))
# Methods: fig_bifurcation.png
# 1. Biharmonic mean-field model, b = 2, Lorentzian gamma = 0.5. Lines: stationary self-consistent states computed with 3000 frequency quantiles
#    and a 4096-point phase grid; one-sided family (all bistable locked oscillators on the branch near 0) continued in K and, near the fold,
#    in r1 (dashed: part beyond the fold); balanced family (equal split, Z1 = 0); incoherence (solid where linearly stable, K < 0.5).
# 2. Symbols: simulations with N = 9600 regular frequencies; relaxation from a fully synchronized start (T = 500, average over the last 100);
#    adiabatic sweeps with 150 time units per coupling (average over the last 50) up from incoherence, down from the end of that sweep,
#    and down from a one-sided state prepared at K = 0.70.
# 3. c: N = 9600, controlled balanced start with an imposed locked split |1-2q|; r1 averaged over the last 100 time units
#    (K = 0.55: t = 500-600, graded q; K = 0.7, 0.9: t = 900-1000, q = 0.47, 0.50, 0.53); regular (open) and random (filled) frequencies.
fig,axs=plt.subplots(1,3,figsize=(7.2,2.7),gridspec_kw=dict(wspace=0.5))
a,bx,c=axs
one=np.array([r[:3] for r in v1["1.0"] if r[3]]); bal=np.array(sorted([r[:3] for r in v1["0.5"] if r[3]]))
cur=np.array(v2["curve"])  # r1, K, r2
low=cur[cur[:,0]<=0.10]; up_join=cur[cur[:,0]>=0.10]
for ax,col in ((a,1),(bx,2)):
    ax.plot(one[:,0],one[:,col],color="#c0392b",lw=1.6,label="one-sided")
    ax.plot(up_join[:,1],up_join[:,col if col==2 else 0] if col==2 else up_join[:,0],color="#c0392b",lw=1.6)
    ax.plot(low[:,1],low[:,2] if col==2 else low[:,0],color="#c0392b",lw=1.2,ls="--")
    if col==2: ax.plot(np.r_[0.5,bal[:,0]],np.r_[0,bal[:,2]],color="#2c6aa0",lw=1.6,label="balanced")
    else: ax.plot([0.5,1.0],[0,0],color="#2c6aa0",lw=1.6,label="balanced")
    ax.plot([0.3,0.5],[0,0],color="0.3",lw=2.2,label="incoherent"); ax.plot([0.5,0.72],[0,0],color="0.3",lw=1,ls=":")
    for key,mk,lab in (("up","^","sweep up"),("down_from_up","v","sweep down"),("down_from_onesided","o","down from one-sided")):
        d=np.array(ms[key]); ax.plot(d[:,0],d[:,col],mk,color="0.15",ms=3.6,mfc="white",mew=0.9,label=lab)
    d=np.array(ms["relax"]); ax.plot(d[:,0],d[:,col],"*",color="#e3a21a",ms=6,mec="0.2",mew=0.4,label="relaxation")
    ax.axvline(0.5,color="0.7",lw=0.7,ls=":"); ax.set_xlim(0.29,0.72); ax.set_xlabel("coupling K")
a.set_ylabel(r"$r_1$"); bx.set_ylabel(r"$r_2$"); a.set_ylim(-0.03,0.85); bx.set_ylim(-0.03,0.75)
h,l=a.get_legend_handles_labels(); fig.legend(h,l,loc="lower center",ncol=4,bbox_to_anchor=(0.5,0.99),fontsize=7)
colK={0.55:"#c0392b",0.7:"#2c6aa0",0.9:"#0b2545"}
for x in im3:
    c.plot(abs(1-2*x["q"]),np.mean(x["r1"][-100:]),"o" if x["freqs"]=="quantile" else "s",color=colK[0.55],ms=4,mfc="white" if x["freqs"]=="quantile" else colK[0.55],mew=0.9)
for x in im2:
    if x["K"]==0.55: continue
    c.plot(abs(1-2*x["q"])+(0.002 if x["K"]==0.9 else -0.002),np.mean(x["r1"][-100:]),"o" if x["freqs"]=="quantile" else "s",color=colK[x["K"]],ms=4,mfc="white" if x["freqs"]=="quantile" else colK[x["K"]],mew=0.9)
for Kk in (0.55,0.7,0.9): c.plot([],[],"o",color=colK[Kk],ms=4,label=f"K = {Kk}")
c.plot([],[],"o",color="0.3",mfc="white",ms=4,label="regular"); c.plot([],[],"s",color="0.3",ms=4,label="random")
c.set_xlabel("imposed locked split"); c.set_ylabel(r"$r_1$ at late times"); c.set_xlim(-0.005,0.068); c.set_ylim(-0.01,0.3); c.legend(loc="upper left",fontsize=7,ncol=2,columnspacing=0.6,handletextpad=0.2)
for ax_,l in zip(axs,"abc"): panel_letter(ax_,l,dx=-0.3)
fig.savefig("manuscript/figures/fig_bifurcation.png")
f=render_check(fig,final_width_in=7.2,min_pt=7); print({k:v for k,v in f.items() if v})
plt.close(fig)
