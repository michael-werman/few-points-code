"""Theorem 3 (when a triangle fits; the corrected conjecture of Rieck) and Proposition 6, for all triangles with theta_1<180-A_1 or theta_1>A_1 (A_1 the largest angle),
also with one or two exact ties; 50 digits."""
from exact_number_obtuse import *
def exact_fit(A,t,tie):
    a=[mp.mpf(float(A[0]))*mp.pi/180,mp.mpf(float(A[1]))*mp.pi/180]; a.append(mp.pi-a[0]-a[1]); T=[mp.mpf(float(v))*mp.pi/180 for v in t]
    for k in tie: T[k]=a[k]
    c=[mp.sin(v)**2 for v in a]; C=[mp.cos(v) for v in T]
    def UVQ(x): Q=1+x*x-2*x*C[2]; return (c[0]-c[1])/c[2]*Q+1-x*x,C[1]-x*C[0],Q
    def p(x): U,V,Q=UVQ(x); return U*U-4*C[1]*U*V+4*V*V*(1-c[1]/c[2]*Q)
    xs=[mp.mpf(k) for k in range(-2,3)]; co=mp.lu_solve(mp.matrix([[x**k for k in range(4,-1,-1)] for x in xs]),mp.matrix([p(x) for x in xs])); L=list(co); M_=max(abs(v) for v in L)
    while abs(L[0])<M_*mp.mpf(10)**-35: L=L[1:]
    r=mp.polyroots(L,maxsteps=500,extraprec=300); n=0
    for x in r:
        if abs(x.imag)<mp.mpf(10)**-18 and x.real>mp.mpf(10)**-18:
            x=x.real; U,V,Q=UVQ(x)
            if abs(V)<mp.mpf(10)**-18: return None
            y=U/(2*V); s=max(1,x,abs(y))
            if y>mp.mpf(10)**-18 and min(1,x,y)/s>mp.mpf(10)**-15: n+=1
    F=[mp.cos(a[(k+1)%3])*C[(k+2)%3]+mp.cos(a[(k+2)%3])*C[(k+1)%3] for k in range(3)]
    return n>0,F,c,C
def dl(c,C):
    a,b,cc=C; c1,c22,c3=c; Z=mp.mpf(0); I=mp.mpf(1)
    q=[mp.matrix([[Z,Z,Z],[Z,I,-a],[Z,-a,I]]),mp.matrix([[I,Z,-b],[Z,Z,Z],[-b,Z,I]]),mp.matrix([[I,-cc,Z],[-cc,I,Z],[Z,Z,Z]])]; A=c22*q[0]-c1*q[1]; B=c22*q[2]-c3*q[1]; f=[mp.det(A+x*B) for x in (-1,0,1,2)]
    d=f[1]; b_=(f[0]+f[2])/2-d; h=(f[2]-f[0])/2; a_=(f[3]-d-4*b_-2*h)/6; c_=h-a_; return 18*a_*b_*c_*d-4*b_**3*d+b_*b_*c_*c_-4*a_*c_**3-27*a_*a_*d*d
rng=np.random.default_rng(3); n=bad=0; st={}
while n<3000:
    A=rng.dirichlet([1,1,1])*180
    if A.min()<2: continue
    t=A*np.exp(rng.normal(size=3)*.45) if rng.random()<.6 else rng.uniform(0,180,3); tie=[] if n%3==0 else ([int(rng.integers(3))] if n%3==1 else list(rng.permutation(3)[:2]))
    for k in tie: t[k]=A[k]
    if not(2*t.max()<t.sum()*.9999 and t.sum()<360 and t.max()<180): continue
    m=int(np.argmax(A))
    if not(t[m]<180-A[m] or (t[m]>A[m] and m not in tie)): continue
    r=exact_fit(A,t,tie)
    if r is None: continue
    fit,F,c,C=r; d=dl(c,C); le=lambda k:k in tie or t[k]<A[k]; lt=lambda k:k not in tie and t[k]<A[k]
    crit=all((not le(k) or F[k]>0) and (not(lt(k) and d<0) or lt((k+1)%3) or lt((k+2)%3)) for k in range(3))
    n+=1; bad+=crit!=fit; key=('obtuse' if A.max()>90 else 'acute',len(tie),bool(fit)); st[key]=st.get(key,0)+1
    if crit!=fit and bad<5: print(A,t,tie,fit,crit,float(d))
print(n,'cases (kind, exact ties, fits):',st,' criterion wrong:',bad); assert bad==0
