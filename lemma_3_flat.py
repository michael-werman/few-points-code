"""Lemma 3: a triangle with the angles A (no ties) can be placed in a plane with its vertices on three given rays
exactly if N is not 2, or N=2 and the ray of the vertex without deficit is between the other two."""
import numpy as np
rng=np.random.default_rng(1)
def place(A,ang):
    """P_3-P_1=m(P_2-P_1) is linear in the distances; is there a solution with d_1,d_2,d_3>0 (for one of the two orientations)?"""
    u=np.exp(1j*ang); rho=np.sin(A[1])/np.sin(A[2])
    for sg in (1,-1):
        m=rho*np.exp(1j*sg*A[0]); v=np.array([-(1-m)*u[0],-m*u[1],u[2]]); d=np.cross(v.real,v.imag)
        if np.all(d>1e-12) or np.all(d<-1e-12): return True
    return False
wrong=n=0; seen={}
for c in range(100000):
    A=rng.dirichlet([1,1,1] if c%2 else [.4,.4,.4])*np.pi
    if A.min()<1e-4: continue
    if c%3==0:
        t=rng.dirichlet([1,1,1])*2*np.pi
        if t.max()>=np.pi: continue
        ang=np.array([0,t[2],t[2]+t[0]]); between=-1; part='not in a half-plane'
    else:
        a,b=sorted(rng.uniform(0,np.pi,2)); j=rng.integers(3); i,k=[m for m in range(3) if m!=j]; t=np.zeros(3); t[i]=a; t[k]=b-a; t[j]=b
        ang=np.zeros(3); ang[j]=t[k]; ang[k]=b; between=j; part='in a half-plane'
    N=int((t>A).sum()); claim=bool(N!=2 or int(np.argmax(t<A))==between)
    n+=1; wrong+=place(A,ang)!=claim; seen[part,claim]=seen.get((part,claim),0)+1
print(n,'cases, wrong:',wrong,seen); assert wrong==0
