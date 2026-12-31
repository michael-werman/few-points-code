"""Shared functions for one view of three points: Grunert's equations (1), positions, the determinant of Lemma 1, F_k, Delta."""
import numpy as np
from numpy.linalg import det
rng=np.random.default_rng(3); D=np.pi/180
def sols(c2,ct):
    """real solutions (up to sign) of Grunert, ct=cos theta; via d2=x d1, d3=y d1 , polynomial in x by resultant"""
    c1,c2_,c3=c2; a,b,g=ct
    # q3: 1+x^2-2xg = c3/s, q2: 1+y^2-2yb=c2/s, q1: x^2+y^2-2xya=c1/s, s=d1^2
    import numpy.polynomial.polynomial as Q
    # C1: c2*q1-c1*q2=0 ; C2: c2*q3-c3*q2=0, as quadratics in y with coeffs in x
    A=[Q.polysub([0,0,c2_],[c1]),np.array([2*c1*b,-2*c2_*a]),np.array([c2_-c1])]
    B=[Q.polysub([c2_,-2*c2_*g,c2_],[c3]),np.array([2*c3*b]),np.array([-c3])]
    m=Q.polymul; s_=Q.polysub
    p02=s_(m(A[0],B[2]),m(A[2],B[0])); p01=s_(m(A[0],B[1]),m(A[1],B[0])); p12=s_(m(A[1],B[2]),m(A[2],B[1]))
    R=s_(m(p02,p02),m(p01,p12)); out=[]
    for x in Q.polyroots(R):
        n=Q.polyval(x,p02); d=Q.polyval(x,p12)
        y=-n/d; s=c3/(1+x*x-2*x*g); out.append((x,y,s))
    return out
def tri(A): return np.sin(A)**2*4
def positions(A,th):
    k=[]
    for x,y,s in sols(tri(A),np.cos(th)):
        if abs(x.imag)<1e-7*(1+abs(x)) and x.real>1e-7 and y.real>1e-7: k.append(np.sqrt(s.real)*np.array([1,x.real,y.real]))
    return k
def J(d,th):
    c=np.cos(th); return det(np.array([[0,2*d[1]-2*d[2]*c[0],2*d[2]-2*d[1]*c[0]],[2*d[0]-2*d[2]*c[1],0,2*d[2]-2*d[0]*c[1]],[2*d[0]-2*d[1]*c[2],2*d[1]-2*d[0]*c[2],0]]))
def rth():
    while 1:
        t=rng.uniform(2,178,3)*D
        if 2*t.max()<t.sum()<2*np.pi-.05 and 2*t.max()<t.sum()-.05: return t
def rA(): 
    while 1:
        a=rng.dirichlet([1,1,1])*np.pi
        if a.min()>4*D: return a
F=lambda A,t,k:np.cos(A[(k+1)%3])*np.cos(t[(k+2)%3])+np.cos(A[(k+2)%3])*np.cos(t[(k+1)%3])
def Delta(A,t):
    c=tri(A); ct=np.cos(t)
    Q=[np.array([[0,0,0],[0,1,-ct[0]],[0,-ct[0],1.]]),np.array([[1,0,-ct[1]],[0,0,0],[-ct[1],0,1.]]),np.array([[1,-ct[2],0],[-ct[2],1,0],[0,0,0.]])]
    C1=c[1]*Q[0]-c[0]*Q[1]; C2=c[1]*Q[2]-c[2]*Q[1]
    x=np.array([-1,0,1,2.]); p=np.polyfit(x,[np.linalg.det(C1+s*C2) for s in x],3); a,b,cc,d=p
    return b*b*cc*cc-4*a*cc**3-4*b**3*d-27*a*a*d*d+18*a*b*cc*d
