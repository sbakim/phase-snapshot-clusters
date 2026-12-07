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
apply_figure_style(sizes=(9,8,7))
import numpy as np, matplotlib.pyplot as plt, json, glob
gr=json.load(open("stage4/growth_rates.json"))
on=[r for f in sorted(glob.glob("rev/out/onset2_N*.json")) for r in json.load(open(f))["runs"]]
im=json.load(open("rev/out/imbalance2_N9600.json"))
# Methods: fig_threshold.png
# 1. a: mean-field biharmonic model (b = 2, gamma = 0.5), regularly spaced (quantile) Lorentzian frequencies, golden-ratio incoherent start with
#    a 1% second-harmonic perturbation; growth rate = slope of log|Z2| for t >= 3 while 1e-3 < |Z2| < 0.15; grey line: Kb - 2 gamma; dotted: 2 gamma/b.
# 2. b: time-averaged protocol from uniform random phases at 36 couplings 0.30-1.00; r2 averaged over 45 < t < 70 (filled) or 150 < t < 250 (open);
#    onset from the fit r2^2 = 1 - Kc/K (intercept fixed at 1) over 0.08 < r2 < 0.6, divided by 2 gamma/b; regular frequencies (line) and
#    three random Cauchy samples per N (points).
# 3. c: N = 9600, controlled balanced start (locked set |omega| < K b r2*, matched frequency composition, fraction q of locked oscillators near 0);
#    |s(t)| of the population split for q = 0.47 and 0.53 (solid) and q = 0.50 (dashed), regular frequencies and two random samples.
fig,axs=plt.subplots(1,3,figsize=(7.2,2.7),gridspec_kw=dict(wspace=0.62))
a,bx,c=axs
K=np.array(gr["K"]); Kt=np.linspace(0.38,0.82,10); a.plot(Kt,2*Kt-1,color="0.65",lw=1.2,zorder=1)
a.text(0.82,0.04,r"line: $Kb-2\gamma$",fontsize=7,color="0.4",ha="right")
for N,col,dx in (("5000","#8fb0d8",-0.006),("20000","#0b2545",0.006)):
    lam=np.array([np.nan if v is None else v for v in gr[N]])
    a.plot(K+dx,lam,"o",color=col,ms=4,mfc="white" if N=="5000" else col,mew=1,label=f"N = {int(N):,}".replace(","," "),zorder=3)
a.axhline(0,color="0.85",lw=0.6); a.axvline(0.5,color="0.6",lw=0.8,ls=":")
a.set_xlabel("coupling K"); a.set_ylabel(r"growth rate of $|Z_2|$"); a.legend(loc="upper left",bbox_to_anchor=(-0.02,1.02)); a.margins(0.05)
Ns=[1200,2400,4800]
for w,mf in (("w45_70",True),("w150_250",False)):
    reg=[[r["constrained"] for r in on if r["N"]==n and r["freqs"]=="quantile" and r["window"]==w][0]/0.5 for n in Ns]
    bx.plot(Ns,reg,"s-",color="#2c6aa0",ms=4,lw=1.1,mfc="#2c6aa0" if mf else "white",mew=1)
    for n in Ns:
        v=np.array([r["constrained"] for r in on if r["N"]==n and r["freqs"]=="random" and r["window"]==w])/0.5
        bx.plot(n*np.exp(np.linspace(-0.07,0.07,len(v))),v,"o",color="#c97b2a",ms=3.8,mfc="#c97b2a" if mf else "white",mew=1)
bx.plot([],[],"s-",color="#2c6aa0",ms=4,label="regular"); bx.plot([],[],"o",color="#c97b2a",ms=4,ls="",label="random")
bx.plot([],[],"o",color="0.4",ms=4,ls="",label="45 < t < 70"); bx.plot([],[],"o",color="0.4",mfc="white",ms=4,ls="",label="150 < t < 250")
bx.axhline(1,color="0.6",lw=0.8,ls=":")
bx.set_xscale("log"); bx.set_xticks(Ns); bx.set_xticklabels(["1200","2400","4800"]); bx.minorticks_off()
bx.set_xlabel("N"); bx.set_ylabel(r"fitted onset / $(2\gamma/b)$"); bx.legend(loc="lower center",fontsize=7,ncol=2,columnspacing=0.6,handletextpad=0.3,bbox_to_anchor=(0.55,0.0)); bx.set_ylim(0.70,1.06)
colK={0.55:"#c0392b",0.7:"#2c6aa0",0.9:"#0b2545"}
for x in im:
    t=np.array(x["t"]); s=np.abs(np.array(x["split"]))
    c.plot(t,s,color=colK[x["K"]],lw=0.9,ls="--" if x["q"]==0.5 else "-",alpha=0.85)
for Kk in (0.55,0.7,0.9): c.plot([],[],color=colK[Kk],lw=1.2,label=f"K = {Kk}")
c.plot([],[],color="0.4",lw=1,ls="--",label="balanced start")
c.set_xlabel("time t"); c.set_ylabel(r"population split $|s|$"); c.set_xlim(0,1000); c.set_ylim(0,0.40); c.legend(loc="upper center",fontsize=7,ncol=2,columnspacing=0.6,handlelength=1.4,bbox_to_anchor=(0.5,1.04))
for ax_,l in zip(axs,"abc"): panel_letter(ax_,l,dx=-0.32)
fig.savefig("manuscript/figures/fig_threshold.png")
found=render_check(fig,final_width_in=7.2,min_pt=7); print({k:v for k,v in found.items() if v})
from PIL import Image; print(Image.open("manuscript/figures/fig_threshold.png").size[0]/400)
plt.close(fig)
