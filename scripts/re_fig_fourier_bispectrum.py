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
import numpy as np, matplotlib.pyplot as plt, json
from PIL import Image
from math import comb
from decimal import Decimal, getcontext
from scipy.optimize import brentq
T2=2*np.pi; rng=np.random.default_rng(3)
def wid(p): return round(Image.open(p).size[0]/400,2)
# ---------- Fourier / bispectrum (legend in one column)
pts=json.load(open("../figures_paper/fourier_identity_points.json"))
n8=8; A_,B_=[0,1,2,5],[0,1,3,4]
rmA=[abs(np.mean(np.exp(1j*m*T2*np.array(A_)/n8))) for m in range(1,9)]; rmB=[abs(np.mean(np.exp(1j*m*T2*np.array(B_)/n8))) for m in range(1,9)]
def degs(th,eps):
    d=np.abs(th[:,None]-th[None,:]); d=np.minimum(d,T2-d); A=(d<eps); np.fill_diagonal(A,False); return A.sum(1)
def samp(S,n,kap): loc=T2*np.array(S)/n8; lab=rng.integers(0,len(S),n); return np.mod(rng.vonmises(loc[lab],kap),T2)
kap_=lambda k:(k**2).mean()/k.mean()**2
kA=[kap_(degs(samp(A_,500,60),1.5*T2/n8)) for _ in range(100)]; kB=[kap_(degs(samp(B_,500,60),1.5*T2/n8)) for _ in range(100)]
# Methods: fig_fourier_bispectrum.png
# 1. a: mean degree of the phase-proximity graph (N = 500, eps = 0.10) for five cluster configurations (von Mises clusters,
#    concentration 2, 8, 25, 80): simulation mean over 20 draws against the identity (N-1)(eps/pi)[1 + 2 sum_m |c_m|^2 sinc(m eps)],
#    with |c_m| the population Daido order parameters, summed to m = 399.
# 2. b: two cluster arrangements on the 8-point lattice, sites {0,1,2,5} and {0,1,3,4} (a homometric pair): their |r_m|
#    for m = 1..8 coincide exactly.
# 3. c: degree heterogeneity kappa = <k^2>/<k>^2 of 100 draws of each (N = 500, clusters kappa_vM = 60, eps = 1.5 lattice steps).
fig,axs=plt.subplots(1,3,figsize=(7.2,2.6),gridspec_kw=dict(wspace=0.55,width_ratios=[1.1,1,0.8])); a,bx,c=axs
P=np.array([p[2] for p in pts]); Q=np.array([p[3] for p in pts])
a.plot([P.min()*0.9,P.max()*1.05],[P.min()*0.9,P.max()*1.05],color="0.75",lw=1,zorder=0); a.plot(P,Q,"o",color="#2c6aa0",ms=4,mfc="white",mew=1)
a.set_xlabel("predicted (Fourier sum)"); a.set_ylabel("simulated mean degree")
a.text(0.97,0.05,f"20 configurations\nmax error {100*np.max(np.abs(Q-P)/P):.1f}%",transform=a.transAxes,ha="right",fontsize=7,color="0.35")
m=np.arange(1,9); bx.bar(m-0.18,rmA,width=0.36,color="#0b2545",label="{0,1,2,5}"); bx.bar(m+0.18,rmB,width=0.36,color="#c97b2a",label="{0,1,3,4}")
bx.set_xticks(m); bx.set_xlabel("harmonic m"); bx.set_ylabel(r"$r_m$"); bx.set_ylim(0,1.05); bx.set_yticks([0,0.5,1]); bx.legend(loc="lower left",ncol=2,bbox_to_anchor=(0,1.0),fontsize=7)
c.plot(np.zeros(100)+rng.uniform(-0.12,0.12,100),kA,"o",color="#0b2545",ms=2.5,alpha=0.6); c.plot(np.ones(100)+rng.uniform(-0.12,0.12,100),kB,"o",color="#c97b2a",ms=2.5,alpha=0.6)
c.set_xticks([0,1]); c.set_xticklabels(["{0,1,2,5}","{0,1,3,4}"]); c.set_xlim(-0.5,1.5); c.set_ylabel(r"degree heterogeneity $\kappa$"); c.margins(y=0.05)
for ax_,l in zip(axs,"abc"): panel_letter(ax_,l,dx=-0.3)
fig.savefig("../manuscript/figures/fig_fourier_bispectrum.png"); f=render_check(fig,final_width_in=7.2,min_pt=7)
print("fourier:",{k:v for k,v in f.items() if v},"w=",wid("../manuscript/figures/fig_fourier_bispectrum.png")); plt.close(fig)
# ---------- null calibration (labels to the left of each curve)
PI_D=Decimal("3.14159265358979323846264338327950288419716939937510582097494459230781640628620899862803482534211706798")
def p_ge2(N,eps):
    getcontext().prec=int(60+N*0.32); x=Decimal(repr(float(eps)))/(2*PI_D); K=int(1/x)
    def pm(m):
        s=Decimal(0)
        for k in range(m,min(K,N)+1): s+=(-1)**(k-m)*comb(k,m)*comb(N,k)*(1-k*x)**(N-1)
        return s
    return min(1.0,max(0.0,float(1-pm(0)-pm(1))))
def mc(N,eps,reps=4000):
    cnt=0
    for _ in range(reps):
        s=np.sort(rng.uniform(0,T2,N)); g=np.diff(np.r_[s,s[0]+T2]); cnt+=(g>=eps).sum()>=2
    return cnt/reps
en={int(k):v for k,v in json.load(open("../figures_paper/null_calibration_values.json"))["eps_null"].items()}
# Methods: fig_null_calibration.png
# 1. Exact probability that the phase-proximity graph of N uniform phases splits into >= 2 connected components,
#    from the classical distribution of circular spacings (a gap >= eps is a component boundary; Prop. 1).
# 2. Plotted against the expected mean degree (N-1)eps/pi for N = 100, 500 and 2000; open dots are Monte Carlo
#    estimates from 4000 uniform draws each.
# 3. Right: the eps at which that probability equals alpha = 0.05 (root of the exact expression), expressed as mean degree,
#    beside the Poisson approximation 2 ln(N/mu_alpha), where 1 - exp(-mu_alpha)(1 + mu_alpha) = 0.05.
fig,(a,bx)=plt.subplots(1,2,figsize=(7.2,2.8),gridspec_kw=dict(wspace=0.38))
cols={100:"#8fb0d8",500:"#2c6aa0",2000:"#0b2545"}; curves={}
for N in (100,500,2000):
    d=np.linspace(3,26,47); eps=d*np.pi/(N-1); p=np.array([p_ge2(N,e) for e in eps]); curves[N]=(d,p)
    a.plot(d,p,color=cols[N],lw=1.6); dm=np.array([6,10,14,18,22]); a.plot(dm,[mc(N,e) for e in dm*np.pi/(N-1)],"o",color=cols[N],ms=3.5,mfc="white",mew=1)
for N in (100,500,2000): a.plot([],[],color=cols[N],lw=1.6,label=f"N = {N}")
a.plot([],[],"o",color="0.3",ms=3.5,mfc="white",mew=1,label="simulation"); a.legend(loc="upper right")
a.axhline(0.05,color="0.55",lw=0.8,ls="--"); a.text(26,0.1,"α = 0.05",ha="right",fontsize=7,color="0.4")
a.set_xlabel(r"incoherent mean degree $(N-1)\varepsilon/\pi$"); a.set_ylabel("P(≥ 2 components | incoherent)")
a.set_ylim(-0.03,1.05); a.set_xlim(0,26.8)
Ns=np.array(sorted(en)); dnull=np.array([(N-1)*en[int(N)]/np.pi for N in Ns]); mu=brentq(lambda m: 1-np.exp(-m)*(1+m)-0.05,1e-4,5)
bx.plot(Ns,dnull,"o-",color="#2c6aa0",ms=4,lw=1.4,label="exact"); bx.plot(Ns,2*np.log(Ns/mu),"--",color="#c97b2a",lw=1.2,label=r"Poisson: $2\ln(N/\mu_\alpha)$")
bx.set_xscale("log"); bx.set_xticks([30,100,300,1000,3000]); bx.set_xticklabels(["30","100","300","1k","3k"]); bx.minorticks_off()
bx.set_xlabel("number of oscillators N"); bx.set_ylabel("mean degree needed for α = 0.05"); bx.legend(loc="upper left"); bx.margins(0.05)
for ax_,l in zip((a,bx),"ab"): panel_letter(ax_,l)
fig.savefig("../manuscript/figures/fig_null_calibration.png"); f=render_check(fig,final_width_in=7.2,min_pt=7)
print("null:",{k:v for k,v in f.items() if v},"w=",wid("../manuscript/figures/fig_null_calibration.png")); plt.close(fig)
