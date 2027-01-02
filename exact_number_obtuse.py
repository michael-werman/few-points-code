"""Theorem 2 for right and obtuse triangles (A_1>=90 degrees), checked with random triangles and views.
(a) theta_1<180-A_1 or theta_1>A_1: 4-N viewpoints if Delta>0, 2-N if Delta<0 (one if N=3, none if N=2 and F_k<=0).
(b) 180-A_1<=theta_1<A_1: if cos A_3 cos theta_2 >= cos A_2 cos theta_3, the number of viewpoints is the number of positive roots of the quartic."""
import numpy as np, mpmath as mp
mp.mp.dps=50
D=np.pi/180; P=np.polynomial.polynomial
def quartic(c2,C):
    """coefficients in x=d_2/d_1, lowest degree first; c2=(c_1^2,c_2^2,c_3^2), C=cos(theta)"""
    m=(c2[0]-c2[1])/c2[2]; n=c2[1]/c2[2]; Q=np.array([1,-2*C[2],1]); U=P.polyadd(m*Q,[1,0,-1]); V=np.array([C[1],-C[0]])
    return P.polyadd(P.polysub(P.polymul(U,U),4*C[1]*P.polymul(U,V)),4*P.polymul(P.polymul(V,V),P.polysub([1.],n*Q)))
def positive_roots(c2,C):
    r=np.roots(quartic(c2,C)[::-1]); return [x.real for x in r if abs(x.imag)<1e-9*(1+abs(x)) and x.real>0]
def viewpoints(c2,C):
    """all solutions with positive distances; None if the rounding errors are too large"""
    k=0
    for x in positive_roots(c2,C):
        Q=1+x*x-2*x*C[2]; y=((c2[0]-c2[1])/c2[2]*Q+1-x*x)/(2*(C[1]-x*C[0])); mu=Q/c2[2]
        if max(abs(1+y*y-2*y*C[1]-c2[1]*mu),abs(x*x+y*y-2*x*y*C[0]-c2[0]*mu))>1e-5*(1+x*x+y*y): return None
        k+=y>0
    return k
def delta(c2,C):
    """the discriminant Delta of the paper, with 50 digits (it can be very small, for example if c_2 is small)"""
    a,b,c=[mp.mpf(float(v)) for v in C]; c1,c22,c3=[mp.mpf(float(v)) for v in c2]; Z=mp.mpf(0); I=mp.mpf(1)
    q=[mp.matrix([[Z,Z,Z],[Z,I,-a],[Z,-a,I]]),mp.matrix([[I,Z,-b],[Z,Z,Z],[-b,Z,I]]),mp.matrix([[I,-c,Z],[-c,I,Z],[Z,Z,Z]])]
    A=c22*q[0]-c1*q[1]; B=c22*q[2]-c3*q[1]; f=[mp.det(A+x*B) for x in (-1,0,1,2)]
    d=f[1]; b_=(f[0]+f[2])/2-d; h=(f[2]-f[0])/2; a_=(f[3]-d-4*b_-2*h)/6; c_=h-a_
    return 18*a_*b_*c_*d-4*b_**3*d+b_*b_*c_*c_-4*a_*c_**3-27*a_*a_*d*d
if __name__=='__main__':
    rng=np.random.default_rng(1); wrong=skipped=0; seen={}
    for case in range(60000):
        A1=90. if case%4==0 else rng.uniform(90,179); A2=rng.uniform(0,180-A1); A=np.array([A1,A2,180-A1-A2])
        while 1:
            t=A*np.exp(rng.normal(size=3)*.5) if rng.random()<.6 else rng.uniform(0,180,3)
            if 2*t.max()<t.sum()<360 and t.max()<180: break
        if A.min()<1: continue
        c2=np.sin(A*D)**2; C=np.cos(t*D); N=int((t>A).sum()); v=viewpoints(c2,C)
        if v is None: skipped+=1; continue
        if not 180-A1<=t[0]<=A1:
            part='a'; k=int(np.argmax(t<A)); i,j=[m for m in range(3) if m!=k]; F=np.cos(A[i]*D)*C[j]+np.cos(A[j]*D)*C[i]; d=delta(c2,C)>0
            e={0:4 if d else 2,1:3 if d else 1,2:2 if d and F>0 else 0,3:1}[N]
        else:
            part='b'; swap=np.cos(A[2]*D)*C[1]<np.cos(A[1]*D)*C[2]; p=[0,2,1] if swap else [0,1,2]; e=len(positive_roots(c2[p],C[p]))
        wrong+=e!=v; seen[part,N,int(v)]=seen.get((part,N,int(v)),0)+1
    for k in sorted(seen): print('part (%s)  N=%d  viewpoints %d: %6d cases'%(*k,seen[k]))
    print('wrong:',wrong,' skipped (rounding):',skipped); assert wrong==0
    for A,t,n in (((143,35,2),(46,43,13),0),((150,3,27),(31,4,27.5),4)):
        A=np.array(A,float); t=np.array(t,float); assert viewpoints(np.sin(A*D)**2,np.cos(t*D))==n
    print('the two examples after Theorem 2: 0 and 4 viewpoints')
