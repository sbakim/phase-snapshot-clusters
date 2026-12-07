
import numpy as np
T2=2*np.pi
def simulate3(N,gam,K,coef,th0,T=120.0,dt=0.02,seed=0):
    """Mean-field phase oscillators, Gamma(x)=sum_m a_m sin(m x + phi_m), Lorentzian(gam) frequencies clipped at |5|."""
    rng=np.random.default_rng(seed); om=np.clip(gam*rng.standard_cauchy(N),-5,5); th=th0.copy()
    def dv(t):
        e=np.exp(1j*t); out=om.copy()
        for m,(a,ph) in enumerate(coef,start=1):
            zm=(e**m).mean(); out=out+K*a*np.imag(zm*np.exp(1j*ph)*np.conj(e)**m)
        return out
    for _ in range(int(T/dt)):
        k1=dv(th);k2=dv(th+0.5*dt*k1);k3=dv(th+0.5*dt*k2);k4=dv(th+dt*k3); th=th+(dt/6)*(k1+2*k2+2*k3+k4)
    return np.mod(th,T2)
def clusters(th,cut_eps=0.3,frac=0.05):
    """Macroscopic arcs between gaps >= cut_eps: sizes and centre separations (deg)."""
    n=len(th); o=np.argsort(th); s=th[o]; g=np.diff(np.r_[s,s[0]+T2]); cut=np.where(g>=cut_eps)[0]
    if len(cut)<2: return [n],[]
    arcs=[np.arange(a+1,b+1)%n for a,b in zip(cut,np.r_[cut[1:],cut[0]+n])]
    big=[a for a in arcs if len(a)>=frac*n]
    cents=np.sort(np.mod([np.angle(np.mean(np.exp(1j*s[a]))) for a in big],T2))
    seps=np.rad2deg(np.diff(np.r_[cents,cents[0]+T2])) if len(cents)>1 else []
    return sorted([len(a) for a in big],reverse=True), list(np.round(seps,1))
def rms(th,M=6): return np.array([abs(np.mean(np.exp(1j*m*th))) for m in range(1,M+1)])
