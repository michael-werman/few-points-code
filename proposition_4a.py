"""Proposition 4(a): the construction in Appendix C, each camera rebuilt and reprojected."""
import numpy as np
rng=np.random.default_rng(11)
worst={}; badp=0; cnt=0
for trial in range(300):
    z=np.sort(rng.uniform(0,4,4)); W=rng.normal(size=(4,2))
    if np.diff(z).min()<.3: continue
    m=rng.integers(0,5); a=np.r_[-np.sort(-rng.uniform(.3,3,m)),rng.uniform(.3,3,4-m)]; s=np.r_[-rng.uniform(.3,3,m),rng.uniform(.3,3,4-m)]
    z0=[z[0]-1,*(z[:3]+z[1:])/2,z[3]+1][m]
    M1=np.c_[W,z,np.ones(4)]; 
    for dl in (1e-2,1e-3,1e-4):
        gr=lambda v:np.linalg.solve(M1,v)
        G0=gr((z-z0)/s); u=G0[:2]; ta=G0[2]
        if np.linalg.norm(u)<.2 or abs(np.linalg.det(M1))<.5: break
        ze=-ta/(u@u)
        for _ in range(50):
            g=gr((z-z0+dl**2*ze*(W@u))/s); ze=-g[2]/(u@g[:2])
        xi=z-z0+dl**2*ze*(W@u); t=xi/s; g=gr(t); X=np.r_[dl*ze*u,1]; T=np.r_[g[:2]/dl,g[2]]; Y=np.cross(T,X); Y*=np.linalg.norm(X)/np.linalg.norm(Y)
        P=np.c_[dl*W,z]; eta=P@Y/t
        # camera from X,Y,T and reprojection
        C=np.linalg.solve(np.array([X,Y,T]),np.array([X@P[0]-xi[0],Y@P[0]-t[0]*eta[0],T@P[0]-t[0]])); q=(P-C)@np.array([X/np.linalg.norm(X),Y/np.linalg.norm(Y),T/np.linalg.norm(T)]).T
        f=np.linalg.norm(X)/np.linalg.norm(T); im=f*q[:,:2]/q[:,2:]
        cnt+=1; badp+=q[:,2].min()<=0 or np.abs(im-np.c_[s,eta]).max()>1e-5 or np.linalg.det([X,Y,T])<=0 or abs(X@T)/np.linalg.norm(T)>1e-8
        worst[dl]=max(worst.get(dl,0),np.abs(im-np.c_[s,0*s]).max())
print('Proposition 4: cameras',cnt,'bad',badp,'largest distance from the given image by delta',worst)
