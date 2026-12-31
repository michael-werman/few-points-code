# The example in Section 5.2 (lines through the principal point). (1) the signs allowed by the three views; (2) the inequality in the proof
import itertools, numpy as np
from scipy.optimize import linprog
V=np.array([[3,2,-2,-3],[-2,3,2,-3],[3,-2,2,-3.]])
def allow(x,s):
    I=[i for i in range(4) if s[i]]; A=np.array([[s[i],s[i]*x[i]] for i in I]).T
    return linprog(np.zeros(len(I)),A_eq=A,b_eq=np.zeros(2),bounds=[(1,None)]*len(I)).status==0
print('signs allowed by all three views:',[s for s in itertools.product((-1,0,1),repeat=4) if any(s) and all(allow(x,s) for x in V)])
rng=np.random.default_rng(1); worst=9
for _ in range(200000):          # for random gradients the three equations X'.T'=0 cannot hold together
    w=rng.normal(size=(3,2))*10**rng.uniform(-2,2,(3,1)); bad=0
    n=np.linalg.norm(w,axis=1); k=n.argmax(); o=[i for i in range(3) if i!=k]
    # the view in which the coefficient of the longest vector dominates: labels 0,1,2 = points 1,2,4
    x=V[{2:0,1:1,0:2}[k]][[0,1,3]]; s3=V[{2:0,1:1,0:2}[k]][2]
    q=np.empty(3); q[o]=rng.exponential(size=2); q[k]=-(q[o]@(x[o]-s3))/(x[k]-s3); assert q[k]>=4*q[o].sum()-1e-9
    worst=min(worst,abs((q@w)@((q*x)@w))/(3*q[k]**2*n[k]**2))
print('smallest |X.T|/(3 q^2 |w|^2) for the longest vector:',round(worst,4),'(bound in the proof: 0.4375)')
