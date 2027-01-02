"""Rigorous checks, with interval arithmetic (mpmath.iv, 60 digits), of the signs of Delta and F_k and of the numbers of roots that the proof of the
theorem on many views, the examples for Rieck's conjecture and the examples in Appendix A rely on. Every printed sign is certified: the whole interval
has this sign. (The regions and widths in Figure 2 are numerical and are not checked here.)"""
if not __debug__: raise SystemExit("run without -O")
import sympy as sp
from mpmath import iv, mp
iv.dps=60
deg=lambda a: iv.mpf(a)*iv.pi/180
def sign(x,name):
    s='>0' if x.a>0 else '<0' if x.b<0 else None
    assert s, ('NOT DECIDED',name,x)
    print(f'  {name} {s}   (value {mp.nstr(mp.mpf(x.mid),8)}, width {mp.nstr(mp.mpf(x.delta),2)})'); return s
# --- Delta: discriminant of the binary cubic det(r C1 + s C2)
r_,s_=sp.symbols('r s'); e=sp.symbols('e0:12')
M1=sp.Matrix(3,3,lambda i,j:e[[0,1,2,1,3,4,2,4,5][3*i+j]]); M2=sp.Matrix(3,3,lambda i,j:e[6+[0,1,2,1,3,4,2,4,5][3*i+j]])
co=sp.Poly(sp.expand((r_*M1+s_*M2).det()),r_,s_)
cf=[sp.lambdify(e,co.coeff_monomial(m),modules=[{'ImmutableDenseMatrix':None}]) for m in (r_**3,r_**2*s_,r_*s_**2,s_**3)]
def Delta(A,t):
    A=[deg(a) for a in A]; c=[4*iv.sin(a)**2 for a in A]; ct=[iv.cos(deg(a)) for a in t]
    Q=[[[0,0,0],[0,1,-ct[0]],[0,-ct[0],1]],[[1,0,-ct[1]],[0,0,0],[-ct[1],0,1]],[[1,-ct[2],0],[-ct[2],1,0],[0,0,0]]]
    C1=[[c[1]*Q[0][i][j]-c[0]*Q[1][i][j] for j in range(3)] for i in range(3)]; C2=[[c[1]*Q[2][i][j]-c[2]*Q[1][i][j] for j in range(3)] for i in range(3)]
    v=[C[i][j] for C in (C1,C2) for i,j in ((0,0),(0,1),(0,2),(1,1),(1,2),(2,2))]
    a,b,cc,d=[f(*v) for f in cf]
    return b*b*cc*cc-4*a*cc**3-4*b**3*d-27*a*a*d*d+18*a*b*cc*d
def F(A,t,k):
    i,j=(k+1)%3,(k+2)%3; return iv.cos(deg(A[i]))*iv.cos(deg(t[j]))+iv.cos(deg(A[j]))*iv.cos(deg(t[i]))
E60=(60,60,60)
print('Proof of the theorem on many views (equilateral triangle):')
for t in ((60,60,30),(40,70,60)): assert sign(Delta(E60,t)/iv.mpf(3)**12,f'Delta for {t}, side 1')=='<0'
print("Examples for Rieck's conjecture (equilateral triangle):")
assert sign(Delta(E60,(60,100,100)),'Delta for (60,100,100)')=='>0'      # so his D<0 and Item 7 holds
assert sign(F(E60,(60,100,100),0),'F_1 for (60,100,100)')=='<0'
assert sign(Delta(E60,(50,60,100)),'Delta for (50,60,100)')=='<0'
assert sign(F(E60,(50,60,100),0),'F_1 for (50,60,100)')=='>0'
assert sign(F(E60,(50,60,100),1),'F_2 for (50,60,100)')=='>0'
# --- quartic of case (b)
xi,k1,k2,a,b,g=sp.symbols('xi k1 k2 a b g')
Q=1+xi**2-2*xi*g; U=k1*Q+1-xi**2; W=b-xi*a
qc=[sp.lambdify((k1,k2,a,b,g),c_) for c_ in sp.Poly(sp.expand(U**2-4*b*U*W+4*W**2*(1-k2*Q)),xi).all_coeffs()]   # highest first
def quartic(A,t):
    c=[4*iv.sin(deg(x))**2 for x in A]; ct=[iv.cos(deg(x)) for x in t]
    return [iv.mpf(f((c[0]-c[1])/c[2],c[1]/c[2],*ct)) for f in qc], ct
def ev(co,x):
    v=iv.mpf(0)
    for c_ in co: v=v*x+c_
    return v
def example(A,t,want):
    print(f'Appendix A example A={A}, theta={t}:')
    assert 180-A[0]<=t[0]<A[0]
    assert sign(Delta(A,t),'Delta')=='>0' and sign(F(A,t,0),'F_1')=='>0' and sign(F(A,t,1),'F_2')=='<0' and sign(F(A,t,2),'F_3')=='<0'
    num=iv.cos(deg(A[2]))*iv.cos(deg(t[1]))-iv.cos(deg(A[1]))*iv.cos(deg(t[2]))
    if sign(num,'cos A3 cos th2 - cos A2 cos th3')=='<0': A=(A[0],A[2],A[1]); t=(t[0],t[2],t[1]); print('  vertices 2 and 3 exchanged')
    co,ct=quartic(A,t)
    mid=[mp.mpf(c_.mid) for c_ in co]; roots=mp.polyroots(mid,maxsteps=200,extraprec=200)
    pos=sorted(r.real for r in roots if abs(r.imag)<1e-20 and r.real>0)
    if want==4:
        assert len(pos)==4
        pts=[pos[0]/2]+[(pos[i]+pos[i+1])/2 for i in range(3)]+[2*pos[3]]
        sg=[sign(ev(co,iv.mpf(p_)),f'quartic at {mp.nstr(p_,8)}') for p_ in pts]
        assert all(sg[i]!=sg[i+1] for i in range(4)); print('  so the quartic has four simple positive roots, near',[mp.nstr(p_,8) for p_ in pos])
        assert sign(ev(co,ct[1]/ct[0]),'quartic at the root of W')            # so W is not 0 at a root
        print('  each gives exactly one viewpoint: four viewpoints')
    else:
        assert sign(co[0],'leading coefficient')=='>0'
        B=1+max(abs(c_/co[0]).b for c_ in co[1:]); n=0; stack=[(iv.mpf(0).a,B)]
        while stack:
            lo,hi=stack.pop(); v=ev(co,iv.mpf([lo,hi])); n+=1
            if v.a>0: continue
            assert hi-lo>mp.mpf(10)**-12,'cannot decide'
            m=(lo+hi)/2; stack+= [(lo,m),(m,hi)]
        print(f'  quartic > 0 on [0,{mp.nstr(mp.mpf(iv.mpf(B).mid),6)}] ({n} intervals) and beyond (Cauchy bound): no positive root, so no viewpoint')
example((143,35,2),(46,43,13),0)
example((150,3,27),(31,4,27.5),4)
print('all certified')
