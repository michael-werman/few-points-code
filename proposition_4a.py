"""Proposition 4(a): the construction in Appendix C, each camera rebuilt and reprojected."""
import numpy as np
rng=np.random.default_rng(11); worst={}; bad=n=0
for trial in range(600):
    z=np.sort(rng.uniform(0,4,4)); y=rng.normal(size=(4,2)); M=np.c_[y,z,np.ones(4)]
    if np.diff(z).min()<.3 or abs(np.linalg.det(M))<.5: continue
    m=rng.integers(0,5); s=np.r_[-rng.uniform(.3,3,m),rng.uniform(.3,3,4-m)]; z0=[z[0]-1,*(z[:3]+z[1:])/2,z[3]+1][m]
    t=(z-z0)/s; G=np.linalg.solve(M,t); tau=G[2]
    if np.linalg.norm(G[:2])<.2: continue
    for dl in (1e-2,1e-3,1e-4):
        P=np.c_[dl*y,z]; T=np.r_[G[:2]/dl,tau]; X=np.array([0,0,1])-tau/(T@T)*T; Y=np.cross(T,X); Y*=np.linalg.norm(X)/np.linalg.norm(Y)
        N=np.array([X,Y,T]); val=np.c_[z-z0-tau/(T@T)*t,P@Y,t]; f=np.linalg.norm(X)/np.linalg.norm(T)      # the values of the three affine functions at the P_i
        C=P[0]-np.linalg.solve(N,val[0]); q=(P-C)@(N/np.linalg.norm(N,axis=1)[:,None]).T; im=f*q[:,:2]/q[:,2:]
        n+=1; bad+=q[:,2].min()<=0 or np.abs(im-val[:,:2]/t[:,None]).max()>1e-5 or np.linalg.det(N)<=0; worst[dl]=max(worst.get(dl,0),np.abs(im-np.c_[s,0*s]).max())
print('Proposition 4(a): cameras',n,'bad',bad,'largest distance from the given image by delta',worst); assert bad==0
