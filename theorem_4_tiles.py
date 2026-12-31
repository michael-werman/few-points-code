"""Theorem 4: the construction in its proof. For m tiles: no shape fits all views, and without tile v the shape of the proof fits all others."""
import numpy as np
from random_views import fits
D=np.pi/180
# the solver needs the coordinates in an order in which the symmetric case A_1=A_2, theta_1=theta_2 is not degenerate
def fit1(A,t): return fits(A[:,[1,2,0]],t[[1,2,0]])
def views(m,t):
    a=60+(m+1)*t/3; c=[[95]*3 for _ in range(3)]
    for k in range(3): c[k][k]=a
    return a,c+[[a-(v-1)*t,a-(m-v)*t,30] for v in range(1,m+1)]+[[40,70,a-t/2]]
rng=np.random.default_rng(0)
for m in (1,2,3,5,10):
    for t in (.3/m,.03/m):
        a,F=views(m,t); X=rng.dirichlet([1,1,1],60000)*(m+1); X[::3,2]*=.05; X[::3,:2]*=((m+1-X[::3,2])/X[::3,:2].sum(1))[:,None]; A=a-X*t
        G=np.r_[A,rng.dirichlet([1,1,1],60000)*180]; ok=np.ones(len(G),bool)
        for f in F: ok&=fit1(G*D,np.array(f)*D)
        good=0
        for v in range(1,m+1):
            d=.1; x=np.array([[v-d,m+1-v-d,2*d]]); f=[bool(fit1((a-x*t)*D,np.array(g)*D)[0]) for g in F]
            good+=[i for i,b in enumerate(f) if not b]==[2+v]
        print(f'm={m:2d} t={t:.3f}: shapes that fit all views: {int(ok.sum())} of {len(G)};  tiles v whose shape is excluded by tile v only: {good} of {m}')
