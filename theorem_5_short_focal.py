"""Theorem 5(c): is a very short common focal length possible? A test with straight lines only, compared with the exact test,
and the table after the theorem (images of real scenes)."""
import numpy as np
from exact_test import decide
def phi(x):
    """limits of the angles theta_k for f->0: the pixels seen from the principal point"""
    u=x/np.linalg.norm(x,axis=1)[:,None]; return np.arccos(np.clip([u[1]@u[2],u[0]@u[2],u[0]@u[1]],-1,1))
def theta(x,f): return phi(np.c_[x,np.full(3,f)])
def admits(p,A):
    if abs(p.sum()-2*np.pi)<1e-9: return (A<p).all(1)                        # principal point inside the triangle of the pixels
    j=int(np.argmax(p)); i,k=[m for m in range(3) if m!=j]; return (A[:,j]>p[j])|((A[:,i]-p[i])*(A[:,k]-p[k])>0)
def short_possible(X):
    """tests shapes close to all crossing points of the lines"""
    F=[phi(x) for x in X]; L=[(k,p[k]) for p in F for k in range(3)]+[(k,0.) for k in range(3)]; n=np.array([[1,0],[0,1],[-1,-1.]]); c=np.array([0,0,np.pi]); S=[]
    for a in range(len(L)):
        for b in range(a):
            (k,u),(l,v)=L[a],L[b]
            if k!=l:
                M=np.linalg.inv(np.array([n[k],n[l]])); S+=[M@[u-c[k]+s*1e-7,v-c[l]+t*1e-7] for s in (1,-1) for t in (1,-1)]
    A=np.array(S); A=np.c_[A,np.pi-A.sum(1)]; A=A[(A>0).all(1)]; ok=np.ones(len(A),bool)
    for p in F: ok&=admits(p,A)
    return bool(ok.any())
def real_views(rng,V):
    """images of one scene with focal length 1 and all pixels in the square |x_1|,|x_2|<=1"""
    P=rng.normal(size=(3,3)); X=[]
    while len(X)<V:
        C=rng.normal(size=3)*1.2; Y=(P-C)@np.linalg.qr(rng.normal(size=(3,3)))[0]
        if Y[:,2].min()<=.05: continue
        x=Y[:,:2]/Y[:,2:]
        if np.abs(x).max()<=1 and abs(np.linalg.det(np.c_[x,np.ones(3)]))>1e-2: X.append(x)
    return X
if __name__=='__main__':
    import warnings; warnings.filterwarnings('ignore')
    rng=np.random.default_rng(3); n={}
    for V in (3,5,8):
        for _ in range(40):
            X=[rng.normal(size=(3,2)) for _ in range(V)]; a=(short_possible(X),decide(np.array([theta(x,3e-3) for x in X]))[0]); n[a]=n.get(a,0)+1
    print('random pixels, (line test, exact test at f=0.003):',n); assert all(int(a)==b for a,b in n)
    for V,m in ((3,2000),(5,2000),(10,2000),(20,1000),(50,500)):
        b=sum(not short_possible(real_views(np.random.default_rng([V,s]),V)) for s in range(m))
        print('real scenes, %2d views: short focal lengths impossible in %.1f %%'%(V,100*b/m),flush=True)
