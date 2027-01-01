"""An exact test for V calibrated views of three points (Section 4, after Proposition 1).
The shapes (A_1,A_2) that fit one view form a region. Its boundary consists of parts of the lines A_k=theta_k and of the curve of the
shapes that have a viewpoint on the cylinder. We compute this region for every view and intersect the regions.
The curve: a viewpoint with the distances d is on the cylinder if the cubic form G(d) is 0. The cubic contains the point (1:0:0), so on every
line d_3/d_2=const through this point the equation for d_1 is only quadratic.
Curves are replaced by polygons. Every region is computed twice, a little too small and a little too large, so the answer is
'feasible', 'infeasible', or (if the difference matters) 'undecided'."""
import numpy as np
from shapely.geometry import LineString, Polygon, Point
from shapely.ops import unary_union, polygonize
from shapely import maximum_inscribed_circle, union_all
EPS=1e-5                                                    # width of the safety margin (radians)
SIMPLEX=Polygon([(0,0),(np.pi,0),(0,np.pi)])

def shape(d,co):
    """distances d (3,m) -> angles (A_1,A_2) of the triangle"""
    q=[d[(k+1)%3]**2+d[(k+2)%3]**2-2*d[(k+1)%3]*d[(k+2)%3]*co[k] for k in range(3)]
    ang=lambda k: np.arctan2(np.sqrt(np.maximum(0,4*q[(k+1)%3]*q[(k+2)%3]-(q[(k+1)%3]+q[(k+2)%3]-q[k])**2)),q[(k+1)%3]+q[(k+2)%3]-q[k])
    return np.array([ang(0),ang(1)])

def quadratic(co,y,z):
    """G(r,y,z)=a r^2+b r+c, G=(y-z c1)(z-r c2)(r-y c3)+(z-y c1)(r-z c2)(y-r c3)"""
    c1,c2,c3=co; u=y-z*c1; w=z-y*c1
    return -u*c2-w*c3, u*(z+y*c2*c3)+w*(y+z*c2*c3), -u*z*y*c3-w*z*y*c2

def curve(co):
    """polylines of the shapes with a viewpoint on the cylinder"""
    co=np.asarray(co,float)
    if max(abs(co[1]),abs(co[2]))<1e-3:                     # theta_2=theta_3=90 degrees: the equation for d_1 can vanish identically
        if abs(co[0])<1e-3: return [] if not co.any() else _curve(co)
        return [X[:,::-1] for X in _curve(co[[1,0,2]])]     # renumber the points 1 and 2
    return _curve(co)

def _curve(co):
    # special directions phi (y=cos, z=sin): discriminant 0, or a=0, or c=0
    P=np.polynomial.polynomial; c1,c2,c3=co; Y=np.array([1.]); Z=np.array([0.,1.])     # polynomials in s=z/y
    u=np.array([1.,-c1]); w=np.array([-c1,1.])
    a=P.polyadd(-c2*u,-c3*w); b=P.polyadd(P.polymul(u,np.array([c2*c3,1.])),P.polymul(w,np.array([1.,c2*c3]))); c=P.polymul(Z,P.polyadd(-c3*u,-c2*w))
    disc=P.polysub(P.polymul(b,b),4*P.polymul(a,c)); br=[0,np.pi/2]
    for f in (disc,a,c):
        for r in P.polyroots(P.polytrim(f,1e-14)):
            if abs(r.imag)<1e-9*(1+abs(r)) and r.real>1e-12: br.append(np.arctan(r.real))
    br=np.unique(br); out=[]
    for lo,hi in zip(br[:-1],br[1:]):
        if hi-lo<1e-12: continue
        def pt(t,sg):                                       # t in [0,1], dense at both ends
            ph=lo+(hi-lo)*(1-np.cos(np.pi*t))/2; y,z=np.cos(ph),np.sin(ph); A,B,C=quadratic(co,y,z); D=B*B-4*A*C
            q=-(B+np.where(B>=0,1,-1)*np.sqrt(np.maximum(D,0)))/2
            with np.errstate(all='ignore'): r1=q/A; r2=C/q
            r=np.where((sg>0)==(B>=0),r1,r2)                # the two branches, continuous in phi
            return D,r,y,z
        for sg in (1,-1):
            D,r,y,z=pt(np.array([.5]),sg)
            if D[0]<0 or not r[0]>0: continue
            t=np.r_[np.geomspace(1e-6,.02,25),np.linspace(.03,.97,95),1-np.geomspace(1e-6,.02,25)[::-1]]
            for _ in range(12):                             # refine until the polygon is within EPS/20 of the curve
                D,r,y,z=pt(t,sg); X=shape(np.array([r,y,z])/np.sqrt(r*r+1),co); tm=(t[1:]+t[:-1])/2
                D,r,y,z=pt(tm,sg); M=shape(np.array([r,y,z])/np.sqrt(r*r+1),co)
                e=X[:,1:]-X[:,:-1]; L=np.hypot(*e)+1e-300; dev=np.abs(e[0]*(M[1]-X[1,:-1])-e[1]*(M[0]-X[0,:-1]))/L
                far=np.maximum(dev,np.where(L<1e-9,np.hypot(*(M-X[:,:-1])),0)); bad=far>EPS/20
                if not bad.any(): break
                t=np.sort(np.r_[t,tm[bad]])
            X=X[:,np.isfinite(X).all(0)]
            while X.shape[1]>2 and np.hypot(*(X[:,0]-X[:,1]))>.02 and np.hypot(*(X[:,1]-X[:,2]))<.02: X=X[:,1:]      # rounding errors at an end
            while X.shape[1]>2 and np.hypot(*(X[:,-1]-X[:,-2]))>.02 and np.hypot(*(X[:,-2]-X[:,-3]))<.02: X=X[:,:-1]
            if X.shape[1]<2: continue
            with np.errstate(all='ignore'): D,r,y,z=pt(np.array([0.,1.]),sg); B=shape(np.array([r,y,z])/np.sqrt(r*r+1),co)      # the exact end points (two branches meet there)
            if np.isfinite(B[:,0]).all() and np.hypot(*(B[:,0]-X[:,0]))<1e-4: X=np.c_[B[:,0],X]
            if np.isfinite(B[:,1]).all() and np.hypot(*(B[:,1]-X[:,-1]))<1e-4: X=np.c_[X,B[:,1]]
            out.append(X.T)
    return out

def count(A,co):
    """number of viewpoints of one shape, from the quartic in x=d_2/d_1"""
    c=np.array([np.sin(A[0]),np.sin(A[1]),np.sin(A[0]+A[1])])**2; co=np.asarray(co,float)
    if not co.any(): return int(2*c.max()<c.sum())          # three right angles: 2 d_i^2=c_j^2+c_k^2-c_i^2
    if max(abs(co[0]),abs(co[1]))<1e-3: c=c[[2,0,1]]; co=co[[2,0,1]]      # theta_1=theta_2=90 degrees: y=num/den fails; renumber the points
    a,b,g=co
    # c3 y^2-2 c3 b y+c3-c2(1+x^2-2gx)=0 ; c3 y^2-2 c3 a x y+c3 x^2-c1(1+x^2-2gx)=0
    p1=2*c[2]*b; q=np.array([c[2]-c[1],2*g*c[1],-c[1]]); s=np.array([-c[0],2*g*c[0],c[2]-c[0]])
    P=np.polynomial.polynomial; num=P.polysub(s,q); den=np.array([-p1,2*c[2]*a])         # y=num/den
    R=P.polyadd(P.polysub(c[2]*P.polymul(num,num),p1*P.polymul(num,den)),P.polymul(q,P.polymul(den,den)))
    x=P.polyroots(R); n=0
    for z in x:
        if abs(z.imag)<1e-7*(1+abs(z)) and z.real>0:
            z=z.real; y=P.polyval(z,num)/P.polyval(z,den); n+= y>0
    return n

def margin(f,e):
    """the polygon f, smaller (e<0) or larger (e>0) by about |e|"""
    for tol in (EPS/5,EPS/20,EPS/50,0):                     # fewer vertices make the library function reliable
        g=f.simplify(tol) if tol else f; g=g if g.is_valid else g.buffer(0)
        h=g.buffer(e*(1+.4*(tol>0)),join_style='mitre' if e<0 else 'round')
        if abs(h.area-f.area)<3*abs(e)*f.length+1e-12: return h
    return Polygon() if e<0 else f.convex_hull.buffer(e)    # safe in both cases

def region(th):
    """(smaller, larger) region of the shapes (A_1,A_2) that fit the view th (radians)"""
    co=np.cos(th); co[np.abs(co)<1e-15]=0; t1,t2,t3=th; h=.01; L=[SIMPLEX.exterior]
    if t1<np.pi: L.append(LineString([(t1,-h),(t1,np.pi-t1+h)]))
    L.append(LineString([(-h,t2),(np.pi-t2+h,t2)])); L.append(LineString([(-h,np.pi-t3+h),(np.pi-t3+h,-h)]))
    for X in curve(co):
        # lengthen both ends a little, so that they really reach the lines
        for i,j in ((0,1),(-1,-2)):
            e=np.array([[X[i][0]+x,X[i][1]+y] for x,y in ((4e-6,0),(-4e-6,0))]); L.append(LineString(e)); L.append(LineString([(X[i][0],X[i][1]-4e-6),(X[i][0],X[i][1]+4e-6)]))
        L.append(LineString(X))
    small,large=[],[]
    for f in polygonize(union_all(L,grid_size=1e-10)):      # crossings on a fixed fine grid, so that there are no gaps
        mic=maximum_inscribed_circle(f); r=mic.length; p=mic.coords[0]
        if r<3*EPS: large.append(f); continue               # too thin to be sure
        if count(p,co): small.append(f); large.append(f)
    return unary_union([margin(f,-EPS) for f in small]),unary_union([margin(f,EPS) for f in large])

def decide(T):
    """T: V triples (radians). Returns 1 (feasible), 0 (infeasible) or -1 (undecided), and a triangle that fits, if there is one"""
    global EPS
    for EPS in (1e-5,1e-6,1e-7):                            # a smaller margin if the case is undecided
        a=decide_with_margin(T)
        if a[0]>=0: break
    EPS=1e-5
    return a

def decide_with_margin(T):
    s=l=None
    for t in sorted(T,key=lambda t:-max(t)):
        a,b=region(np.asarray(t)); s=a if s is None else s.intersection(a); l=b if l is None else l.intersection(b)
        if l.is_empty: return 0,None
    if not s.is_empty and s.area>0:
        g=max(getattr(s,'geoms',[s]),key=lambda g:g.area); p=g.representative_point(); return 1,(p.x,p.y,np.pi-p.x-p.y)
    return -1,None
