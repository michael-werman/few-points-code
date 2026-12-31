# Examples in Section 5. (1) signs allowed by the three views on lines through the principal point; (2) the inequality in the proof; (3) explicit scene for the example after Proposition 3
import itertools, numpy as np, mpmath as mp
from scipy.optimize import linprog, minimize
V=np.array([[3,2,-2,-3],[-2,3,2,-3],[3,-2,2,-3.]])
def allow(x,s):
    I=[i for i in range(4) if s[i]]; A=np.array([[s[i],s[i]*x[i]] for i in I]).T
    return linprog(np.zeros(len(I)),A_eq=A,b_eq=np.zeros(2),bounds=[(1,None)]*len(I)).status==0
print('signs allowed by all three views:',[s for s in itertools.product((-1,0,1),repeat=4) if any(s) and all(allow(x,s) for x in V)])
rng=np.random.default_rng(1); worst=9
for _ in range(200000):          # for random gradients the three equations X'.T'=0 cannot hold together
    w=rng.normal(size=(3,2))*10**rng.uniform(-2,2,(3,1)); bad=0
    n=np.linalg.norm(w,axis=1); k=n.argmax(); o=[i for i in range(3) if i!=k]
    # the view in which the coefficient of the longest vector dominates: labels 0,1,2 = points 1,2,4
    x=V[{2:0,1:1,0:2}[k]][[0,1,3]]; s3=V[{2:0,1:1,0:2}[k]][2]
    q=np.empty(3); q[o]=rng.exponential(size=2); q[k]=-(q[o]@(x[o]-s3))/(x[k]-s3); assert q[k]>=4*q[o].sum()-1e-9
    worst=min(worst,abs((q@w)@((q*x)@w))/(3*q[k]**2*n[k]**2))
print('smallest |X.T|/(3 q^2 |w|^2) for the longest vector:',round(worst,4),'(bound in the proof: 0.4375)')
mp.mp.dps=60
s1=[mp.mpf(a) for a in (-1,1,2,3)]; s2=[mp.mpf(a) for a in (2,-1,.5,3)]; s3=[mp.mpf(a) for a in (1,2,-1,3)]; z=[mp.mpf('2.1')*a-b for a,b in zip(s1,s2)]; b=[0,1,0,0]
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def cross(a,b): return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
def nrm(a): return mp.sqrt(dot(a,a))
def err(P,X,Y,T,c,goal):
    M=mp.matrix([X,Y,T]); C=mp.lu_solve(M,mp.matrix([-c[1],-c[2],-c[0]])); R=[[x/nrm(X) for x in X],[x/nrm(Y) for x in Y],[x/nrm(T) for x in T]]; f=nrm(X)/nrm(T); e=0; dep=mp.inf
    ort=max(abs(dot(R[0],R[1])),abs(dot(R[0],R[2])),abs(dot(R[1],R[2]))); assert ort<1e-20 and mp.det(mp.matrix(R))>0
    for p,g in zip(P,goal):
        d=[p[i]-C[i] for i in range(3)]; q=[dot(r,d) for r in R]; dep=min(dep,q[2]); e=max(e,abs(f*q[0]/q[2]-g),abs(f*q[1]/q[2]))
    return e,dep>0
for h in (1e-1,1e-2,1e-3):
    h=mp.mpf(h); de=h**4; P=[[de*a,de*h*bb,zz] for a,bb,zz in zip(s1,b,z)]; out=[]
    for X,g in (([1/de,mp.mpf(0),mp.mpf(0)],s1),([mp.mpf('2.1')/de,mp.mpf(0),mp.mpf(-1)],s2)):
        u=cross(X,[0,1,0]); u=[a/nrm(u) for a in u]; T=[h*a for a in u]; Y=[mp.mpf(0),nrm(X),mp.mpf(0)]
        if mp.det(mp.matrix([X,Y,T]))<0: Y=[-a for a in Y]
        out.append(err(P,X,Y,T,(1,0,0),g))
    # third view as in the proof of (a): cut z0 between 3.3 (point 4) and 3.7 (point 3)
    y=[[a,h*bb] for a,bb in zip(s1,b)]; z0=mp.mpf('3.5'); sg=-1  # z-z0 has the sign of -s''
    M1=mp.matrix([[y[i][0],y[i][1],z[i],1] for i in range(4)]); G=lambda v: list(mp.lu_solve(M1,mp.matrix(v)))
    base=[sg*(z[i]-z0) for i in range(4)]; g0=G([base[i]/s3[i] for i in range(4)]); u=g0[:2]; ze=-sg*g0[2]/dot(u,u)
    for _ in range(60):
        xi=[base[i]+de**2*ze*dot(u,y[i]) for i in range(4)]; g=G([xi[i]/s3[i] for i in range(4)]); ze=-sg*g[2]/dot(u,g[:2])
    xi=[base[i]+de**2*ze*dot(u,y[i]) for i in range(4)]; g=G([xi[i]/s3[i] for i in range(4)]); gx=G(xi); X=[gx[0]/de,gx[1]/de,gx[2]]; T=[g[0]/de,g[1]/de,g[2]]
    Y=cross(T,X); Y=[a*nrm(X)/nrm(Y) for a in Y]; out.append(err(P,X,Y,T,(g[3],gx[3],0),s3))
    print('eta=eps',mp.nstr(h,2),'pixel errors in the three views',[mp.nstr(a,3) for a,_ in out],'depths positive',all(d for _,d in out))
