import numpy as np
from scipy.optimize import brentq, minimize
rng=np.random.default_rng(0); K=5
A=np.array([[1.0 if abs(k-y)>=2 else 0.0 for k in range(K)] for y in range(K)])
def closed(eta,lam):
    a=A.T@eta  # a_k = sum_y eta_y A_yk
    if lam==0: return eta.copy(),1.0,a
    lo=-lam*a.min()+1e-15
    g=lambda nu: np.sum(eta/(nu+lam*a))-1
    nu=brentq(g,lo+1e-14,10+lam)
    return eta/(nu+lam*a),nu,a
def numeric(eta,lam):
    a=A.T@eta
    f=lambda z:(lambda p:-eta@np.log(p)+lam*a@p)(np.exp(z-z.max())/np.exp(z-z.max()).sum())
    r=min((minimize(f,rng.normal(size=K),method='BFGS',options={'gtol':1e-12}) for _ in range(3)),key=lambda r:r.fun)
    z=r.x; return np.exp(z-z.max())/np.exp(z-z.max()).sum()
worst={}
for t in range(300):
    eta=rng.dirichlet(np.ones(K)*rng.uniform(.2,3)); lam=rng.choice([0.5,1,2,5,10,50])
    p,nu,a=closed(eta,lam); abar=eta@a; amin=a.min(); M=np.isclose(a,amin); etaM=eta[M].sum()
    if t<40: worst['closed_vs_numeric']=max(worst.get('closed_vs_numeric',0),np.abs(p-numeric(eta,lam)).max())
    T=a@p; KL=np.sum(eta*np.log(eta/p))
    chk={'nu_lo':(1-lam*abar)-nu,'nu_hi':nu-(1-lam*amin),'KLbound':KL-lam*(abar-T),
         'Tfloor':amin-T,'Tbound':(T-amin)-(1-etaM)/lam,'TV_pinsker':0.5*np.abs(p-eta).sum()-np.sqrt(lam*abar/2)}
    # derivative
    h=1e-6; Tp=a@closed(eta,lam+h)[0]; Tm=a@closed(eta,lam-h)[0]
    Z=np.sum(p**2/eta); q=(p**2/eta)/Z; der=-Z*(q@(a-q@a)**2)
    chk['deriv_err']=abs((Tp-Tm)/(2*h)-der)/max(1e-12,abs(der))-1e-4
    for k,v in chk.items(): worst[k]=max(worst.get(k,-9),v)
    # small-lambda expansion
    l=1e-4; p2=closed(eta,l)[0]; worst['first_order']=max(worst.get('first_order',0),np.abs(p2-eta*(1-l*(a-abar))).max()/l**2)
    worst['T_first']=max(worst.get('T_first',0),abs(a@p2-(abar-l*eta@(a-abar)**2))/l**2)
# adjacent corollary
for t in range(2000):
    m=rng.integers(0,K-1); eps=rng.uniform(0,.3); eta=np.zeros(K)
    eta[[m,m+1]]=rng.dirichlet([1,1])*(1-eps); rest=[k for k in range(K) if k not in (m,m+1)]
    eta[rest]=rng.dirichlet(np.ones(len(rest)))*eps; abar=eta@(A.T@eta)
    worst['adj']=max(worst.get('adj',-9),abar-2*eps)
# gradient sign: single view, weight alpha CE
for t in range(2000):
    z=rng.normal(size=K)*2; y=rng.integers(K); p=np.exp(z)/np.exp(z).sum(); lam=5; al=1/3
    L=lambda z:(lambda p:-al*np.log(p[y])+lam*A[y]@p)(np.exp(z)/np.exp(z).sum())
    g=np.array([(L(z+1e-6*np.eye(K)[j])-L(z-1e-6*np.eye(K)[j]))/2e-6 for j in range(K)])
    T=A[y]@p; ana=al*(p-np.eye(K)[y])+lam*p*(A[y]-T)
    worst['grad']=max(worst.get('grad',0),np.abs(g-ana).max())
    for j in range(K):
        if abs(j-y)==1: 
            if lam*T>al: worst['adj_up']=max(worst.get('adj_up',-9),g[j])  # should be <0
# sandwich
for D in range(K):
    v=D*D-(D>=1); assert 3*(D>=2)<=v<=((K-1)**2-1)*(D>=2)
# EMD decomposition and marginal
for t in range(1000):
    p=rng.dirichlet(np.ones(K)); y=rng.integers(K); F=np.cumsum(p); G=(np.arange(K)>=y).astype(float)
    emd=np.sum((F-G)**2); L=[p[:y-d+1].sum() for d in range(1,y+1)]; U=[p[y+d:].sum() for d in range(1,K-y)]
    worst['emd_dec']=max(worst.get('emd_dec',0),abs(emd-sum(x*x for x in L)-sum(x*x for x in U)))
    worst['emd_lb']=max(worst.get('emd_lb',-9),(A[y]@p)**2/2-emd)
    for k in range(K):
        if abs(k-y)>=2:
            d=1e-7; pp=p.copy(); pp[k]-=d; pp[y]+=d; Fp=np.cumsum(pp)
            marg=(np.sum((Fp-G)**2)-emd)/d
            L1=p[:y].sum() if k<y else p[y+1:].sum()
            worst['emd_marg']=max(worst.get('emd_marg',-9),abs(marg)-2*abs(k-y)*L1-1e-5)
for k,v in worst.items(): print(f"{k:20s} {v:.3e}")
