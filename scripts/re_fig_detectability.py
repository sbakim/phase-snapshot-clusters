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
import numpy as np, matplotlib.pyplot as plt, pandas as pd
from scipy.special import i0
from scipy.integrate import quad
T2=2*np.pi
def vm_pdf(x,mu,k): return np.exp(k*np.cos(x-mu))/(T2*i0(k))
def frag_only(N,kap,Delta,eps,frac=0.05,ng=20000):
    x=np.linspace(0,T2,ng,endpoint=False); dx=x[1]-x[0]
    lam=N*0.5*(vm_pdf(x,0,kap)+vm_pdf(x,Delta,kap)); w=max(1,int(round(eps/dx)))
    c=np.cumsum(np.r_[lam,lam])*dx; win=c[np.arange(ng)+w]-c[np.arange(ng)]; big=lam*np.exp(-win)*dx
    q=frac/0.5; lo,hi=0,np.pi
    for _ in range(50):
        m=(lo+hi)/2; p=quad(lambda t: vm_pdf(t,0,kap),m,np.pi)[0]; lo,hi=(m,hi) if p>q else (lo,m)
    frag=0.0
    for mu in (0,Delta):
        u=np.mod(x-mu+np.pi,T2)-np.pi; frag+=big[(u>-lo)&(u<lo-eps)].sum()
    return np.exp(-frag)
dfc=pd.read_csv("../stage2/detectability_check.csv")
# Methods: fig_detectability.png
# 1. Two equal von Mises clusters (concentration kappa_vM = 8, 25, 80) centred 180 deg apart, N = 100 or 500 phases.
# 2. Outcome: the phase-proximity graph at threshold eps has exactly two macroscopic components (each >= 5% of N).
# 3. Lines: fragmentation-only Poisson approximation P = exp(-F), F = expected number of empty eps-windows inside the
#    central bulk of either cluster (see text); open dots: Monte Carlo over 400 draws per setting.
# 4. Shaded band: eps values that keep the incoherent false-alarm probability at or below 0.05 (exact null).
fig,axs=plt.subplots(1,2,figsize=(7.2,2.7),sharey=True,gridspec_kw=dict(wspace=0.06))
kc={8:"#c97b2a",25:"#2c6aa0",80:"#0b2545"}; eps_null={100:0.3409,500:0.0902}
for ax,N in zip(axs,(100,500)):
    eg=np.geomspace(0.003,0.6,70); ax.axvspan(eps_null[N],0.6,color="0.92",lw=0)
    ax.text(0.58,0.45,"false alarm\n≤ 5%",fontsize=7,color="0.4",ha="right")
    for k in (8,25,80):
        ax.plot(eg,[frag_only(N,k,np.pi,e) for e in eg],color=kc[k],lw=1.5)
        s=dfc[(dfc.N==N)&(dfc.kappa_vM==k)]; ax.plot(s.eps,s.MC_P2,"o",color=kc[k],ms=3.5,mfc="white",mew=1)
    ax.set_xscale("log"); ax.set_xticks([0.003,0.01,0.03,0.1,0.3]); ax.set_xticklabels(["0.003","0.01","0.03","0.1","0.3"])
    ax.set_xlabel(r"proximity threshold $\varepsilon$ (rad)"); ax.set_title(f"N = {N}"); ax.set_ylim(-0.04,1.06); ax.set_xlim(0.0028,0.62)
axs[0].set_ylabel("P(exactly 2 macroscopic\ncomponents)")
for k in (80,25,8): axs[0].plot([],[],color=kc[k],lw=1.5,label=f"c = {k}")
axs[0].plot([],[],"o",color="0.3",ms=3.5,mfc="white",mew=1,label="simulation"); fig.legend(*axs[0].get_legend_handles_labels(),loc="lower center",ncol=4,bbox_to_anchor=(0.5,0.98))
for ax_,l in zip(axs,"ab"): panel_letter(ax_,l)
fig.savefig("../manuscript/figures/fig_detectability.png")
found=render_check(fig,final_width_in=7.2,min_pt=7); print({k:v for k,v in found.items() if v})
plt.close(fig)
