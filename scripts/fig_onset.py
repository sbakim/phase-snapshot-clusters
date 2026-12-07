exec(open("rev/fig_threshold.py").read().split("apply_figure_style(sizes=(9,8,7))")[0])
apply_figure_style(sizes=(9,8,7))
import numpy as np, matplotlib.pyplot as plt, json, glob
gr=json.load(open("stage4/growth_rates.json")); g2=json.load(open("rev/out/growth_random2.json"))
on=[r for f in sorted(glob.glob("rev/out/onset2_N*.json")) for r in json.load(open(f))["runs"]]
# Methods: fig_threshold.png
# 1. a: biharmonic mean-field model (b = 2, gamma = 0.5). Filled/open circles: regular frequencies, golden-ratio incoherent start with a 1% second-harmonic
#    perturbation, N = 20000 / 5000; rate = slope of ln|Z2| for t >= 3 while 1e-3 < |Z2| < 0.15. Crosses: N = 20000, uniform random initial phases,
#    regular or random Cauchy frequencies (three samples); rate = slope of ln|Z2| from t = 1 until |Z2| > 0.15. Grey line: Kb - 2 gamma.
# 2. b: time-averaged protocol from uniform random phases at 36 couplings 0.30-1.00; r2 averaged over 45 < t < 70 (filled) or 150 < t < 250 (open);
#    onset from r2^2 = 1 - Kc/K (intercept fixed at 1) over 0.08 < r2 < 0.6, divided by 2 gamma/b; regular frequencies (squares, line) and three
#    random Cauchy samples per N (circles, offset horizontally). Shading: coexistence interval of incoherence and the one-sided state, K_f < K < K2c.
fig,axs=plt.subplots(1,2,figsize=(7.2,2.8),gridspec_kw=dict(wspace=0.35)); a,bx=axs
K=np.array(gr["K"]); Kt=np.linspace(0.38,0.82,10); a.plot(Kt,2*Kt-1,color="0.65",lw=1.2,zorder=1)
for N,col,dx in (("5000","#8fb0d8",-0.006),("20000","#0b2545",0.006)):
    lam=np.array([np.nan if v is None else v for v in gr[N]])
    a.plot(K+dx,lam,"o",color=col,ms=4,mfc="white" if N=="5000" else col,mew=1,label=f"N = {int(N):,}, prepared start".replace(","," ",1),zorder=3)
for r in g2["runs"]:
    a.plot(np.array(g2["K"]),r["rates"],"x",color="#c97b2a" if r["freqs"]=="random" else "#6b3d0f",ms=4,mew=1,zorder=2)
a.plot([],[],"x",color="#c97b2a",ms=4,label="N = 20 000, random start")
a.axhline(0,color="0.85",lw=0.6); a.axvline(0.5,color="0.6",lw=0.8,ls=":")
a.axvspan(0.372,0.5,color="0.93",lw=0,zorder=0)
a.set_xlabel("coupling K"); a.set_ylabel(r"growth rate of $|Z_2|$"); a.legend(loc="upper left",fontsize=7); a.set_xlim(0.36,0.83)
Ns=[1200,2400,4800]
for w,mf in (("w45_70",True),("w150_250",False)):
    reg=[[r["constrained"] for r in on if r["N"]==n and r["freqs"]=="quantile" and r["window"]==w][0]/0.5 for n in Ns]
    bx.plot(Ns,reg,"s-",color="#2c6aa0",ms=4,lw=1.1,mfc="#2c6aa0" if mf else "white",mew=1)
    for n in Ns:
        v=np.array([r["constrained"] for r in on if r["N"]==n and r["freqs"]=="random" and r["window"]==w])/0.5
        bx.plot(n*np.exp(np.linspace(-0.07,0.07,len(v))),v,"o",color="#c97b2a",ms=3.8,mfc="#c97b2a" if mf else "white",mew=1)
bx.axhspan(0.372/0.5,1.0,color="0.93",lw=0,zorder=0)
bx.plot([],[],"s-",color="#2c6aa0",ms=4,label="regular"); bx.plot([],[],"o",color="#c97b2a",ms=4,ls="",label="random")
bx.plot([],[],"o",color="0.4",ms=4,ls="",label="45 < t < 70"); bx.plot([],[],"o",color="0.4",mfc="white",ms=4,ls="",label="150 < t < 250")
bx.axhline(1,color="0.6",lw=0.8,ls=":")
bx.set_xscale("log"); bx.set_xticks(Ns); bx.set_xticklabels(["1200","2400","4800"]); bx.minorticks_off()
bx.set_xlabel("N"); bx.set_ylabel(r"fitted onset / $(2\gamma/b)$"); bx.legend(loc="lower right",fontsize=7,ncol=2,columnspacing=0.6,handletextpad=0.3); bx.set_ylim(0.70,1.06)
for ax_,l in zip(axs,"ab"): panel_letter(ax_,l,dx=-0.2)
fig.savefig("manuscript/figures/fig_threshold.png")
f=render_check(fig,final_width_in=7.2,min_pt=7); print({k:v for k,v in f.items() if v})
plt.close(fig)
