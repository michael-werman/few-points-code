"""Conjecture 1 of M. Q. Rieck (J. Math. Imaging Vision 66, 2024), as printed and corrected, against exact counts of positions."""
import numpy as np, mpmath as mp
from grunert import *
mp.mp.dps=40
def D_R(A,t):
    A=[mp.mpf(a) for a in A]; t=[mp.mpf(a) for a in t]
    # vertices at angles with P2P3 seen from centre under 2A1 etc.
    ps=[mp.mpf(0),2*A[2],2*A[2]+2*A[0]]; m=sum(ps)/3; ph=[p-m for p in ps]
    x=[mp.cos(p) for p in ph]; y=[mp.sin(p) for p in ph]; c=[mp.cos(a) for a in t]
    S0=1-c[0]*c[1]*c[2]; S=[1-a*a for a in c]; H=sum(S)-2*S0; xH,yH=sum(x),sum(y)
    L=2*(yH*S0+sum((x[i]-1)*y[i]*S[i] for i in range(3))); R=2*((1+xH)*S0-sum((x[i]+1)*x[i]*S[i] for i in range(3))); K=-H-R
    return (K*K+L*L+12*H*K+9*H*H)**2-4*H*(2*K+3*H)**3
def items(A,t,D,e=1e-12,fixed=False):
    pi=np.pi; ok=True; P=[(0,1,2),(1,2,0),(2,0,1)]; lt=lambda a,b:a<b-e; le=lambda a,b:a<=b+e
    r={}
    r[1]=all(lt(t[i],t[j]+t[k]) for i,j,k in P) and lt(sum(t),2*pi)
    r[2]=all(lt(t[j]+t[k]-t[i],2*(A[j]+A[k])) for i,j,k in P)
    r[3]=all(lt(A[i]+t[j]+t[k],2*pi) for i,j,k in P)
    prem=le if fixed else lt
    r[4]=all(not prem(t[i],A[i]) or F(A,t,i)>e for i in range(3))
    r[5]=all(not lt(t[i],A[i]) or (le(t[j],max(A[j],A[k]+t[i])) and le(t[k],max(A[k],A[j]+t[i]))) for i,j,k in P)
    con=lt if fixed else le
    r[6]=all(not(D>0 and lt(t[i],A[i])) or con(t[j],A[j]) or con(t[k],A[k]) for i,j,k in P)
    r[7]=not D>0 or any(lt(t[i],A[i]) or t[i]>pi-A[i]+e for i in range(3))
    return r
E60=np.array([60,60,60.])*D; T=np.array([60,100,100.])*D
if __name__=='__main__':
    d=D_R(E60,T); print('example: D =',mp.nstr(d,8),items(E60,T,d))
    rng=np.random.default_rng(1); w=0
    for _ in range(300):
        A=rA(); t=rth(); c=tri(A); q=-c[0]*c[1]**7*c[2]*float(D_R(A,t)); De=Delta(A,t)
        if abs(De)>1e-3: w=max(w,abs(q/De-1))
    print('identity Delta=-c1^2 c2^14 c3^2 D: largest relative error',w)
    # 40-digit count of positions, robust at ties: solve C1=C2=0 by resultant with exact tie data
    def count(A,t,tie):
        Am=[mp.mpf(a) for a in A]; Am[2]=mp.pi-Am[0]-Am[1]; tm=[mp.mpf(a) for a in t]
        for k in range(3):
            if tie[k]: tm[k]=Am[k]
        c=[4*mp.sin(a)**2 for a in Am]; a_,b_,g_=[mp.cos(x) for x in tm]
        def parts(x):
            A0=c[1]*x*x-c[0]; A1=2*c[0]*b_-2*c[1]*a_*x; A2=c[1]-c[0]; B0=c[1]*(1+x*x-2*g_*x)-c[2]; B1=2*c[2]*b_; B2=-c[2]
            return A0,A1,A2,B0,B1,B2
        def res(x):
            A0,A1,A2,B0,B1,B2=parts(x); return (A0*B2-A2*B0)**2-(A0*B1-A1*B0)*(A1*B2-A2*B1)
        xs=[mp.mpf(i) for i in (-2,-1,0,1,2)]; V=mp.matrix(5,5); r=mp.matrix(5,1)
        for i,x in enumerate(xs):
            for j in range(5): V[i,j]=x**(4-j)
            r[i]=res(x)
        n=0
        co=list(mp.lu_solve(V,r))
        while abs(co[0])<mp.mpf(10)**-25: co=co[1:]
        for x in mp.polyroots(co,maxsteps=400,extraprec=300):
            A0,A1,A2,B0,B1,B2=parts(x); de=A1*B2-A2*B1
            if abs(de)<mp.mpf(10)**-12: return None
            y=-(A0*B2-A2*B0)/de
            n+=abs(mp.im(x))<1e-12 and mp.re(x)>1e-10 and abs(mp.im(y))<1e-12 and mp.re(y)>1e-10
        return n
    tot=0; bad={'printed':0,'corrected':0,'reduced 1,4,6 corrected':0}; ex6=None; notie=0
    while tot<3000:
        A=rng.dirichlet([3,3,3])*np.pi
        if A.max()>88*D or A.min()<15*D: continue
        t=rth(); tie=[False]*3
        if tot%3:
            k=rng.integers(3); t[k]=A[k]; tie[k]=True
        if not(2*t.max()<t.sum()-.05 and t.sum()<2*np.pi-.05): continue
        if min(abs(F(A,t,k)) for k in range(3))<.02 or any(abs(t[k]-A[k])<.02 and not tie[k] for k in range(3)): continue
        d=D_R(A,t)
        if abs(d)<1e-3: continue
        n=count(A,t,tie)
        if n is None: continue
        tot+=1; fit=n>0; a=items(A,t,d); b=items(A,t,d,fixed=True); pr=all(a.values()); co=all(b.values()); red=b[1] and b[4] and b[6]
        if pr!=fit:
            bad['printed']+=1; notie+=not any(tie)
            if a[1] and b[4] and not b[6] and ex6 is None: ex6=(np.round(A/D,2),np.round(t/D,2),n,mp.nstr(d,5))
        bad['corrected']+=co!=fit; bad['reduced 1,4,6 corrected']+=red!=fit
    print('acute triangles',tot,'(2/3 with one tie). disagreements with the true answer:',bad,'; printed version without ties:',notie); print('item 6 example',ex6)
