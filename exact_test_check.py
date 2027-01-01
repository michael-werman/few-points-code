"""Check of exact_test.py: the region of a view against the direct solution of the distance equations, for random views and random shapes."""
import numpy as np, shapely
import random_views as R, exact_test as E
rng=np.random.default_rng(5); VIEWS=300; bad=tot=margin=0
for c in range(VIEWS):
    th=R.view([120,150,180][c%3]); small,large=E.region(th); A=rng.dirichlet([1,1,1],400)*np.pi
    f=np.array([E.count(a[:2],np.cos(th))>0 for a in A]); P=shapely.points(A[:,:2]); s=shapely.contains(small,P); l=shapely.contains(large,P)
    tot+=len(A); margin+=int((s!=l).sum()); bad+=int(((s&~f)|(~l&f)).sum())
print(f'{VIEWS} views, {tot} shapes: region and equations disagree {bad} times; {margin} shapes are in the safety margin')

# views with two or three right angles, where the equation for the curve degenerates
D=np.pi/180; bad=tot=0
for th in ((50,90,90),(90,50,90),(90,90,50),(120,90,90),(90,120,90),(90,90,130),(90,90,90),(40,90.01,89.99),(90.02,90.01,40)):
    t=np.array(th)*D; co=np.cos(t); co[np.abs(co)<1e-15]=0; small,large=E.region(t); A=rng.dirichlet([1,1,1],1500)*np.pi
    f=np.array([E.count(a[:2],co)>0 for a in A]); P=shapely.points(A[:,:2]); s=shapely.contains(small,P); l=shapely.contains(large,P); tot+=len(A); bad+=int(((s&~f)|(~l&f)).sum())
print(f'views with right angles, {tot} shapes: region and equations disagree {bad} times'); assert bad==0
