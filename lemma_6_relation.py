"""Lemma 6: the approximate relation rho of four points that are not in a plane, and its inequality in random views."""
import numpy as np
rng=np.random.default_rng(5); n=bad=0; tight=0
while n<4000:
    P=rng.normal(size=(4,3)); M=np.c_[P,np.ones(4)]
    if abs(np.linalg.det(M))<1e-2: continue
    v=np.linalg.inv(M)[:3].T                                   # vectors of the barycentric coordinates
    W=rng.normal(size=(4000,3)); W/=np.linalg.norm(W,axis=1)[:,None]; r=np.abs(W@v.T)/np.linalg.norm(v,axis=1); k=int(np.argmax(r.min(1)))
    if r[k].min()<.25: bad+=1; continue
    w=W[k]; rho=v@w; bad+=abs(rho.sum())>1e-9 or np.abs(rho@P-w).max()>1e-9
    R=np.linalg.qr(rng.normal(size=(3,3)))[0]; R*=np.linalg.det(R); C=rng.normal(size=3)*3; q=(P-C)@R.T
    if q[:,2].min()<.05: continue
    f=np.exp(rng.normal()); t=q[:,2]; x=f*q[:,:2]/t[:,None]; g,l=rng.normal(size=(2,3)); al=lambda h:np.hypot(f*np.hypot(h[0],h[1]),h[2])       # |a_g|^2=f^2(g1^2+g2^2)+g0^2
    gx=x@g[:2]+g[2]; lx=x@l[:2]+l[2]; c=al(g)/al(l); eps=np.abs(lx).max(); left=abs((rho*t*gx).sum()); right=4*c*eps*(np.abs(rho)*t).sum()
    n+=1; bad+=left>al(g)*(1+1e-9) or al(g)>right*(1+1e-9); tight=max(tight,al(g)/right)
print('Lemma 6: cases',n,'violations',bad,'largest ratio of the two sides %.2f'%tight); assert bad==0
