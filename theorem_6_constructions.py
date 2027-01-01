"""Theorem 6: the constructions in Sections 5.3 to 5.5 (scenes in a plane and tetrahedra for (b); case 1 of (c) with Lemma 5),
every camera rebuilt from its three affine functions and tested."""
import numpy as np
rng=np.random.default_rng(8); E=np.eye(3)
def camera(X,Y,T,c):
    """three affine functions phi0=T.P+c0, phi1=X.P+c1, phi2=Y.P+c2 -> centre, frame h^1,h^2,n, pp"""
    C=np.linalg.solve(np.array([X,Y,T]),-np.array([c[1],c[2],c[0]])); s=np.linalg.norm(T); n=T/s; p=np.array([X@T,Y@T])/s**2
    return C,n,p,X/s-(X@n)/s*n,Y/s-(Y@n)/s*n
def test(P,x,X,Y,T,c,square=False,pp=None):
    if np.linalg.det([X,Y,T])<=0: return False
    C,n,p,h1,h2=camera(X,Y,T,c); d=(P-C)@n; q=np.c_[(P-C)@h1,(P-C)@h2]/d[:,None]+p
    ok=d.min()>0 and np.abs(q-x).max()<1e-6*(1+np.abs(x).max())
    if square: ok&=abs(h1@h2)<1e-8*(h1@h1) and abs(h1@h1-h2@h2)<1e-8*(h1@h1)
    if pp is not None: ok&=np.abs(p-pp).max()<1e-7*(1+np.abs(x).max())
    return ok
def planefun(P2,val): return np.linalg.lstsq(np.c_[P2,np.ones(4)],val,rcond=None)[0]
# 1. Theorem 6(b), planar scene
cnt={}; 
for _ in range(20000):
    k=rng.integers(4); sg=np.array([[1,1,-1,-1],[1,1,1,-1],[1,-1,1,0],[1,1,-1,0]][k]); 
    lam=rng.uniform(.3,3,4); on=rng.random()<.5
    # pixels with sum sg lam =0, sum sg lam x=0
    i=np.where(sg==-1)[0]; j=np.where(sg==1)[0]
    lam[i]*=lam[j].sum()/lam[i].sum()
    if on: s=rng.normal(size=4)*2; s[i[0]]-= (sg*lam@s)/(sg[i[0]]*lam[i[0]]); e=rng.normal(size=2); e/=np.linalg.norm(e); x=rng.normal(size=2)+np.outer(s,e)
    else:
        x=rng.normal(size=(4,2)); x[i[0]]-=(sg*lam@x)/(sg[i[0]]*lam[i[0]])
    r=rng.uniform(.3,3,4); r[i]*=r[j].sum()/r[i].sum(); rho=sg*r
    P2=rng.normal(size=(4,2)); P2[i[0]]-=(rho@P2)/rho[i[0]]
    t=np.where(sg!=0,lam/r,lam); f0,f1,f2=[planefun(P2,v) for v in (t,t*x[:,0],t*x[:,1])]
    P=np.c_[P2,0*t]; Tp,Xp,Yp=[np.r_[f[:2],0] for f in (f0,f1,f2)]; c=(f0[2],f1[2],f2[2])
    # (ii) principal point 0
    for z0 in (.7,-.7):
        T=Tp+z0*E[2]; X=Xp-(Xp@Tp)/z0*E[2]; Y=Yp-(Yp@Tp)/z0*E[2]
        if np.linalg.det([X,Y,T])>0: break
    a=test(P,x,X,Y,T,c,pp=np.zeros(2))
    # (i) square pixels
    o=np.array([-Tp[1],Tp[0],0])/np.linalg.norm(Tp)
    for z in (1,-1):
        X=Xp-z*(Yp@o)*E[2]; Y=Yp+z*(Xp@o)*E[2]
        if np.linalg.det([X,Y,Tp])>0: break
    b=test(P,x,X,Y,Tp,c,square=True)
    for key,v in ((('ii','line' if on else 'no line'),a),(('i','line' if on else 'no line'),b)): u=cnt.setdefault(key,[0,0]); u[0]+=1; u[1]+=bool(v)
print('6(b) planar scenes (cases, verified):',cnt)
# 2. Theorem 6(c), case 1 (Lemma 5): a scene in a plane, from a matrix M that takes the rays of view 2 to the rays of view 1
def plane_scene(z,r,lam):
    """M z_i=lam_i r_i; n and s from the eigenvalues of M^T M; returns smallest depth factor and largest error, or None if some n.z_i<=0"""
    M=np.linalg.lstsq(z,lam[:,None]*r,rcond=None)[0].T; mu,W=np.linalg.eigh(M.T@M); mu=mu[::-1]; W=W[:,::-1]
    for a in (1,-1):
        for b in (1,-1):
            n=(a*np.sqrt(max(mu[0]-mu[1],0))*W[:,0]+b*np.sqrt(max(mu[1]-mu[2],0))*W[:,2])/np.sqrt(mu[0]-mu[2])
            if (z@n).min()<=1e-9: continue
            P=z/(z@n)[:,None]; sc=np.sqrt(mu[1]); q=np.linalg.svd(n[None])[2][1:]; J=M@q.T/sc; R=J@q+np.outer(np.cross(J[:,0],J[:,1]),np.cross(q[0],q[1]))
            X=P@R.T+M@n/sc-R@n; c=(X*r).sum(1)/(r*r).sum(1); return c.min(),max(np.abs(X-c[:,None]*r).max()/np.abs(X).max(),np.abs(R@R.T-np.eye(3)).max(),abs(np.linalg.det(R)-1))
def positive(G):
    """lam>0 with G lam=0, or None"""
    from scipy.optimize import linprog
    L=linprog(np.zeros(4),A_eq=G,b_eq=np.zeros(3),bounds=[(.05,20)]*4); return L.x if L.status==0 else None
cnt={}
while sum(v[0] for v in cnt.values())<3000:
    kind=('affine map','view 1 on a line','general')[rng.integers(3)]; y=rng.normal(size=(4,2)); z=np.c_[y,np.full(4,np.exp(rng.normal()))]; rho=np.linalg.svd(z.T)[2][-1]
    if np.abs(rho).min()<.03: continue
    if kind=='affine map': x=y@rng.normal(size=(2,2))+rng.normal(size=2)
    elif kind=='general': x=rng.normal(size=(4,2))
    else: e=rng.normal(size=2); x=rng.normal(size=2)+np.outer(rng.normal(size=4),e/np.linalg.norm(e))
    lam=positive((rho[:,None]*np.c_[x,np.ones(4)]).T)
    if lam is None: continue
    ok=False
    for k in range(40):                 # f_2 is fixed, f_1 grows
        r=plane_scene(z,np.c_[x,np.full(4,1.6**k)],lam)
        if r and r[0]>0 and r[1]<1e-6: ok=True; break
    u=cnt.setdefault(kind,[0,0]); u[0]+=1; u[1]+=ok
print('6(c) case 1 (pairs, scenes found):',cnt); assert all(a==b for a,b in cnt.values())
# 3. 6(b)(i), tetrahedron: solve G(u,eps)=0 by Newton from the explicit u
n=bad=0
while n<3000:
    P=rng.normal(size=(4,3)); x=rng.normal(size=(4,2)); V=np.linalg.inv(np.c_[P,np.ones(4)])[:3].T
    X0,Y0=x.T@V; G=np.array([[X0@X0,X0@Y0],[X0@Y0,Y0@Y0]]); w_,U=np.linalg.eigh(G); Q=U[:,::-1].T; Q[1]*=np.linalg.det(Q); x=x@Q.T; X0,Y0=x.T@V
    a,b=np.linalg.norm(X0),np.linalg.norm(Y0)
    if a/b<1.1 or abs(np.linalg.det(np.c_[P,np.ones(4)]))<.3: continue
    e0=np.cross(X0,Y0); e0/=np.linalg.norm(e0); u=np.sqrt(a*a-b*b)/a**2*X0+b/a*e0; ep=1e-3/np.abs(P).max()
    def G2(u):
        t=1+ep*P@u; X,Y=(t[:,None]*x).T@V; return np.array([X@Y-(X@u)*(Y@u),X@X-Y@Y-(X@u)**2+(Y@u)**2])
    for _ in range(12):
        B2=np.linalg.svd(u[None])[2][1:]; g=G2(u); Jm=np.array([(G2(u+1e-6*d)-g)/1e-6 for d in B2]).T; u=u-np.linalg.solve(Jm,g)@B2; u/=np.linalg.norm(u)
    t=1+ep*P@u; X,Y=(t[:,None]*x).T@V; T=t@V; c=[t[0]-T@P[0],t[0]*x[0,0]-X@P[0],t[0]*x[0,1]-Y@P[0]]; n+=1; C,nn,p,h1,h2=camera(X,Y,T,c)
    d=(P-C)@nn; q=np.c_[(P-C)@h1,(P-C)@h2]/d[:,None]+p; bad+=not(d.min()>0 and np.abs(q-x).max()<1e-5 and abs(h1@h2)<1e-6*(h1@h1) and abs(h1@h1-h2@h2)<1e-6*(h1@h1) and np.linalg.det([X,Y,T])>0)
print('6(b)(i) tetrahedra: cases',n,'bad',bad)
