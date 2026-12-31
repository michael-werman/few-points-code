"""Check of exact_test.py: the region of a view against the direct solution of the distance equations, for random views and random shapes."""
import numpy as np, shapely
import random_views as R, exact_test as E
rng=np.random.default_rng(5); VIEWS=300; bad=tot=margin=0
for c in range(VIEWS):
    th=R.view([120,150,180][c%3]); small,large=E.region(th); A=rng.dirichlet([1,1,1],400)*np.pi
    f=np.array([E.count(a[:2],np.cos(th))>0 for a in A]); P=shapely.points(A[:,:2]); s=shapely.contains(small,P); l=shapely.contains(large,P)
    tot+=len(A); margin+=int((s!=l).sum()); bad+=int(((s&~f)|(~l&f)).sum())
print(f'{VIEWS} views, {tot} shapes: region and equations disagree {bad} times; {margin} shapes are in the safety margin')
