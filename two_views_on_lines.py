"""Theorem 7(c), case 3: two views with the pixels on a line in both, explicit scene."""
import numpy as np, time
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro
rng=np.random.default_rng(3)
# ---- B
worst=0; n=0; mind=9
for T in range(20000):
    x0,y0=rng.normal(size=(2,2)); V=[]
    for z0 in (x0,y0):
        t=rng.uniform(0,7); e=np.array([np.cos(t),np.sin(t)]); foot=(z0@[-e[1],e[0]])*np.array([-e[1],e[0]]); s=rng.uniform(-2,2,4)
        if T%5==0: s[1]=s[0]
        if T%50==0: s[:]=s[0]
        if T%7==0: foot=0*foot
        V.append((foot,e,s,foot+s[:,None]*e))
    (xf,e,s,x),(yf,h,r,y)=V; f1=np.linalg.norm(y,axis=1).max()*rng.uniform(1.0001,3); f2=np.linalg.norm(x,axis=1).max()*rng.uniform(1.0001,3)
    F1,F2=np.hypot(f1,np.linalg.norm(xf)),np.hypot(f2,np.linalg.norm(yf)); t=(F1+r)/(F1-s*r/F2); P=np.c_[t*s,-F1+t*F1,0*t]; C1,C2=np.array([0,-F1,0]),np.array([-F2,0,0])
    def cam(C,m,mp,foot,e,f,F,x):
        U=np.column_stack([m,mp,np.cross(m,mp)]); a=np.r_[foot,f]/F; b=np.r_[e,0]; W=np.column_stack([a,b,np.cross(a,b)]); R=W@U.T; assert np.linalg.det(R)>.99
        q=(P-C)@R.T; assert (q[:,2]>0).all(); return abs(f*q[:,:2]/q[:,2:]-x).max()
    worst=max(worst,cam(C1,np.array([0,1.,0]),np.array([1.,0,0]),xf,e,f1,F1,x),cam(C2,np.array([1.,0,0]),np.array([0,1.,0]),yf,h,f2,F2,y)); n+=1
print(f'{n} pairs of images on lines (also equal pixels, all four equal, line through the principal point): largest pixel error {worst:.1e}, all depths positive')
