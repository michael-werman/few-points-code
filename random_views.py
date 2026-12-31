"""Table in the introduction: how often are random calibrated views of three points impossible? (takes about 15 minutes)"""
# how often are V random calibrated views of three points infeasible? (Theorem 3(a) first, then a search over shapes with refinement)
import numpy as np
rng=np.random.default_rng(4); D=np.pi/180
def fits(A,t):
    """A (m,3), one triple t: does shape A have a position? solve quartic in x=d2/d1 (vectorised through numpy roots)"""
    c=np.sin(A)**2*4; a,b,g=np.cos(t); m=len(A)
    c1,c2,c3=c.T
    A0=np.array([-c1,0*c1,c2]); A1=np.array([2*c1*b,-2*c2*a]); A2=c2-c1; B0=np.array([c2-c3,-2*c2*g,c2]); B1=2*c3*b; B2=-c3
    def mul(p,q):
        r=np.zeros((len(p)+len(q)-1,m)); 
        for i,x in enumerate(p):
            for j,y in enumerate(q): r[i+j]+=x*y
        return r
    p02=A0*B2-B0*A2; p01=np.zeros((4,m)); p01[:3]+=A0*B1; p01-=mul(A1,B0); p12=np.zeros((2,m)); p12+=A1*B2; p12[0]-=A2*B1
    R=mul(p02,p02)-mul(p01,p12); lead=np.where(abs(R[4])<1e-14,1e-14,R[4])
    M=np.zeros((m,4,4)); M[:,1,0]=M[:,2,1]=M[:,3,2]=1; M[:,:,3]=-(R[:4]/lead).T
    x=np.linalg.eigvals(M); X=x.T; n=p02[0]+p02[1]*X+p02[2]*X**2; d=p12[0]+p12[1]*X; y=-n/d
    return ((abs(X.imag)<1e-6*(1+abs(X)))&(X.real>1e-9)&(y.real>1e-9)&(abs(y.imag)<1e-6*(1+abs(y)))).any(0)
def shapes(n): return rng.dirichlet([1,1,1],n)*np.pi
G=shapes(6000)
def feasible(T):
    M=T.max(0); mu=T.min(0)
    if mu.sum()>np.pi or min(M[0]+M[1],M[0]+M[2],M[1]+M[2])<np.pi: return True
    # signed count: N!=2 in every view
    N=(T[:,None,:]>G[None]).sum(2)
    if (N!=2).all(0).any(): return True
    ok=np.ones(len(G),bool); cnt=np.zeros(len(G),int)
    for t in T: f=fits(G,t); cnt+=f
    if (cnt==len(T)).any(): return True
    best=G[np.argsort(-cnt)[:40]]                         # refine near the best shapes
    for s in (.05,.02,.006):
        P=np.abs(np.repeat(best,50,0)+s*rng.normal(size=(2000,3))); P=P/P.sum(1)[:,None]*np.pi; c=np.zeros(len(P),int)
        for t in T: c+=fits(P,t)
        if (c==len(T)).any(): return True
        best=P[np.argsort(-c)[:40]]
    return False
def angles(u): u=u/np.linalg.norm(u,axis=1)[:,None]; return np.arccos(np.clip([u[1]@u[2],u[0]@u[2],u[0]@u[1]],-1,1))
def view(kind):
    while 1:
        # uniform directions in a cone of the given opening angle
        z=rng.uniform(np.cos(kind/2*D),1,3); p=rng.uniform(0,2*np.pi,3); r=np.sqrt(1-z*z); u=np.c_[r*np.cos(p),r*np.sin(p),z]
        if abs(np.linalg.det(u/np.linalg.norm(u,axis=1)[:,None]))>1e-3: return angles(u)
TRIALS=2000
def cell(kv):                        # one entry of the table, with its own random numbers
    global rng
    kind,V=kv; rng=np.random.default_rng(1000*kind+V)
    return sum(not feasible(np.array([view(kind) for _ in range(V)])) for _ in range(TRIALS))
if __name__=='__main__':
    from multiprocessing import Pool
    cells=[(k,V) for k in (180,150,120,90) for V in (10,5,3)]
    with Pool() as p:
        for c,b in zip(cells,p.imap(cell,cells)): print('opening angle %d, %2d views: %4d of %d impossible = %.2f %%'%(*c,b,TRIALS,100*b/TRIALS),flush=True)
