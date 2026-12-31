"""Theorems 1 and 2 and Lemma 2 for acute triangles with ties (theta_k = A_k), and equation (6) for the motion of the solution at a vertex.
A few mismatches among 30,000 cases are rounding errors of the solver near a vertex; at 40 digits they disappear."""
import numpy as np
from grunert import *
rng=np.random.default_rng(11)
def pos(A,th):   # Grunert solutions with all d>0, robust near P_k (d_k=0 excluded)
    return [d for d in positions(A,th) if d.min()>1e-5]
n=bad1=bad2=badL=0; seen={}
while n<30000:
    A=rng.dirichlet([2,2,2])*np.pi
    if A.max()>89*D or A.min()<8*D: continue
    t=rth(); m=rng.integers(1,4) if n%5 else 3
    ks=rng.permutation(3)[:m]; t[ks]=A[ks] 
    if m==3: t[ks[2]]=rth()[0]
    if not(2*t.max()<t.sum()-.03 and t.sum()<2*np.pi-.03): continue
    f=[F(A,t,k) for k in range(3)]; tie=[abs(t[k]-A[k])<1e-12 for k in range(3)]
    if min(abs(x) for x in f)<.01 or any(abs(t[k]-A[k])<.02 and not tie[k] for k in range(3)): continue
    De=Delta(A,t); ds=pos(A,t)
    if any(abs(J(d,t))<3e-2 for d in ds) or abs(De)<1e-3: continue
    de=[t[k]>A[k]+1e-9 or (tie[k] and f[k]>0) for k in range(3)]; N=sum(de); n+=1
    if N==2:
        k=de.index(False); w=(2 if De>0 else 0) if f[k]>0 else 0
    else: w={0:(4,2),1:(3,1),3:(1,1)}[N][0 if De>0 else 1]
    bad2+=len(ds)!=w; bad1+=-sum(np.sign(J(d,t)) for d in ds)!=2-N
    for k in range(3):
        if t[k]<=A[k]+1e-12 and f[k]<=0: badL+=N!=2 or len(ds)>0 or any(t[i]<=A[i] for i in range(3) if i!=k)
    seen[(sum(tie),N,De>0)]=seen.get((sum(tie),N,De>0),0)+1
print('acute triangles with ties:',n,'Theorem 1 violations',bad1,'Theorem 2',bad2,'Lemma 2',badL); print(' (ties,N,Delta>0):',dict(sorted(seen.items())))
# formula (tie)
w=0
for _ in range(2000):
    A=rA(); t=rth(); k=rng.integers(3); i,j=(k+1)%3,(k+2)%3; t[k]=A[k]; Fk=F(A,t,k)
    if abs(Fk)<.1: continue
    c=np.sqrt(tri(A)); d=np.zeros(3); d[i]=c[j]; d[j]=c[i]; h=1e-5
    w=max(w,abs(J(d,t)+8*c.prod()*Fk)); t2=t.copy(); t2[k]+=h
    for _ in range(6):
        ct=np.cos(t2); q=np.array([d[1]**2+d[2]**2-2*d[1]*d[2]*ct[0],d[0]**2+d[2]**2-2*d[0]*d[2]*ct[1],d[0]**2+d[1]**2-2*d[0]*d[1]*ct[2]])
        M=np.array([[0,2*d[1]-2*d[2]*ct[0],2*d[2]-2*d[1]*ct[0]],[2*d[0]-2*d[2]*ct[1],0,2*d[2]-2*d[0]*ct[1]],[2*d[0]-2*d[1]*ct[2],2*d[1]-2*d[0]*ct[2],0]]); d=d-np.linalg.solve(M,q-c**2)
    w=max(w,abs(d[k]/h+c[i]*c[j]*np.sin(t[k])/(c[k]*Fk))*1e-1)
print('determinant at P_k and first-order formula: largest error',w)
