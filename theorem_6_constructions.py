"""Theorem 6: the constructions in Sections 5.3 to 5.5 (Lemma 4; scenes in a plane and tetrahedra for (b); cases 2 and 4 of (c)),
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
# 2. Lemma 4
def lemma4(P,x,Sp,Tp,v,e,cS,cT,r):
    """S=Sp.P+cS, tau=Tp.P+cT on the plane z=0; t x = tau v + S e + r"""
    es=np.array([-e[1],e[0]]); mu=v@es; a,b=np.linalg.norm(Sp),np.linalg.norm(Tp); f=np.sqrt(a*a/b/b-mu*mu); R=np.array([e,es])
    for N in (E[2],-E[2]):
        T=Tp-mu*b/f*N; X=Sp; Y=mu*Tp+b*f*N
        if np.linalg.det([X,Y,T])>0: break
    ok=test(P,x@R.T,X,Y,T,(cT,cS+r@e,mu*cT+r@es),square=True,pp=np.zeros(2)); return ok and abs(np.linalg.norm(X)/np.linalg.norm(T)-f)<1e-8*f,f
n=bad=0
while n<4000:                       # case 2 of 6(c)
    x=rng.normal(size=(4,2)); B=rng.normal(size=(2,2)); w=rng.normal(size=2)
    if n%4==0: q=rng.uniform(0,6.3); B=rng.uniform(.3,3)*np.array([[np.cos(q),-np.sin(q)],[np.sin(q),np.cos(q)]]); 
    J=np.array([[0,-1],[1,0]]); y=x@B.T+w; found=False
    if n%4==0: d=np.linalg.solve(B,J@w); d/=np.linalg.norm(d); s=-J@d; al=(x@s).min()-1; found=True
    else:
        s0=np.linalg.eigh(B.T@B)[1][:,0]
        for ph in np.r_[np.geomspace(.3,1e-5,50),-np.geomspace(.3,1e-5,50)]:
            s=np.cos(ph)*s0+np.sin(ph)*J@s0; al=-(w@B@J@s)/((B@s)@(B@J@s))
            if al<(x@s).min()-.05: found=True; break
    if not found: continue
    e=J@s; v=al*s; h=x@s-al; g=(x-v)@e; Be=B@e; v2=B@v+w; K=2*max(np.linalg.norm(v),np.linalg.norm(v2)/np.linalg.norm(Be))+1
    P=np.c_[g/h,K/h,0*h]; n+=1
    o1,_=lemma4(P,x,E[0],E[1]/K,v,e,0.,0.,s); o2,_=lemma4(P,y,np.linalg.norm(Be)*E[0],E[1]/K,v2,Be/np.linalg.norm(Be),0.,0.,B@s); bad+=not(o1 and o2)
print('6(c) case 2 with Lemma 4: pairs',n,'bad',bad)
n=bad=0; big=[]
while n<4000:                       # case 4: line view 1, view 2 not on a line
    y=rng.normal(size=(4,2)); rho=np.linalg.svd(np.c_[y,np.ones(4)].T)[2][3]; f2=10**rng.uniform(-1,1)
    if abs(rho).min()<.05: continue
    lam=rng.uniform(.3,3,4); p=rho>0; lam[~p]*=(rho[p]@lam[p])/(-rho[~p]@lam[~p])
    s=rng.normal(size=4); s[3]-=(rho*lam@s)/(rho[3]*lam[3]); x0=rng.normal()*np.array([0,1.]); e=np.array([1.,0]); x=x0+np.outer(s,e)
    z=np.c_[y/f2,np.ones(4)]; a=np.linalg.lstsq(z,lam*s,rcond=None)[0]; b=np.linalg.lstsq(z,lam,rcond=None)[0]; q=b/np.linalg.norm(b)
    c=a-(a@q)*q; r=c/np.linalg.norm(c); o=np.cross(q,r); done=False
    for ep in np.geomspace(.3,1e-4,40):  # point m of the curve psi=0 at distance about ep in direction o
        m=q+ep*o; m/=np.linalg.norm(m)
        for _ in range(30):
            psi=(a@m)*(b@m)-a@b; gr=(b@m)*a+(a@m)*b; m=m-psi*r/(gr@r); m/=np.linalg.norm(m)
        if abs((a@m)*(b@m)-a@b)>1e-12*(1+abs(a@b)): continue
        ap=a-(a@m)*m; bp=b-(b@m)*m
        if (z@m).min()>0 and np.linalg.norm(ap)>np.linalg.norm(x0)*np.linalg.norm(bp)*1.01: done=True; break
    if not done: bad+=1; n+=1; continue
    P=z/(z@m)[:,None]; f1=np.cross(m,[1,0,0]); f1/=np.linalg.norm(f1); F=np.array([f1,np.cross(m,f1),m]); PP=P@F.T-np.array([0,0,1])
    ok,_=lemma4(PP,x,F@ap*[1,1,0],F@bp*[1,1,0],x0,e,(a@m),(b@m),np.zeros(2)); bad+=not ok; n+=1
print('6(c) case 4 with Lemma 4: pairs',n,'bad',bad)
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
