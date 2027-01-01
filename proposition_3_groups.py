"""Proposition 3: minimal groups of views on lines whose signs contradict each other have at most four views."""
from itertools import product, combinations
import numpy as np
# weak orders of 4 points on a line (equal pixels allowed), up to reversal, not all equal
W=set()
for r in product(range(4),repeat=4):
    m=sorted(set(r)); t=tuple(m.index(x) for x in r)
    if len(m)>1: W.add(min(t,tuple(len(m)-1-x for x in t)))
W=sorted(W); S=[s for s in product((1,0,-1),repeat=4) if any(s)]
def allowed(o,s):      # lambda>0 with sum s lam = sum s lam x = 0: relative interiors of the two hulls meet
    P=[o[i] for i in range(4) if s[i]>0]; N=[o[i] for i in range(4) if s[i]<0]
    if not P or not N: return False
    a,b,c,d=min(P),max(P),min(N),max(N)
    if a==b and c==d: return a==c
    if a==b: return c<a<d
    if c==d: return a<c<b
    return max(a,c)<min(b,d)
def strict(o,s):       # some affine g with s_i g(x_i)>0 for all i (s without zeros)
    P=[o[i] for i in range(4) if s[i]>0]; N=[o[i] for i in range(4) if s[i]<0]
    return not P or not N or max(P)<min(N) or max(N)<min(P)
A={o:frozenset(s for s in S if allowed(o,s)) for o in W}; PM=[s for s in S if 0 not in s]
C={o:frozenset(s for s in PM if strict(o,s)) for o in W}
print('kinds of views on a line (up to reversal):',len(W))
print('pairs of views without common allowed signs:',sum(not(A[a]&A[b]) for a in W for b in W if a<=b))
def largest(F,up=7):
    sets=list({A[o] for o in F}); mins=[s for s in sets if not any(t<s for t in sets)]
    out={}
    for n in range(1,up):
        k=0
        for f in combinations(mins if n>3 else sets,n):
            if frozenset.intersection(*f): continue
            if all(frozenset.intersection(*g) for g in combinations(f,n-1)) if n>1 else True: k+=1
        out[n]=k
    return out
print('minimal contradictory groups by size, all views on a line:',largest(W))
print('different pixels only:',largest([o for o in W if len(set(o))==4]))
f=[(0,1,2,3),(0,2,1,3),(0,2,3,1),(0,3,2,1)]     # positions of the points 1..4 in the orders 1234, 1324, 1423, 1432
al=lambda F: frozenset.intersection(*[frozenset(s for s in S if allowed(o,s)) for o in F])
print('example of Proposition 3: any three consistent:',all(al(g) for g in combinations(f,3)),' all four:',bool(al(f)))
# Proposition 3 with views that are not on a line (signs of a relation of four different points not on a line: at least three non-zero)
own=[frozenset([s,tuple(-x for x in s)]) for s in S if sum(x!=0 for x in s)>=3 and 1 in s and -1 in s]; own=list(set(own)); L=[A[o] for o in W if len(set(o))==4]
import random; random.seed(1); bad=0; n=0
for _ in range(300000):
    k=random.randint(5,8); m=random.randint(0,3); F=[('L',random.choice(L)) for _ in range(k-m)]+[('G',random.choice(own)) for _ in range(m)]
    con=lambda G: all(t=='G' for t,_ in G) or bool(frozenset.intersection(*[a for _,a in G]))
    if not con(F): n+=1; bad+=all(con(G) for G in combinations(F,4))
print('random inconsistent families of 5 to 8 views:',n,' without an inconsistent group of four:',bad)
