"""Numbers quoted in the paper: Delta in the proof of Theorem 5, the obtuse examples after Theorem 2, and Theorem 2 on random triangles
(the random test uses an earlier form of the table, which agrees with Theorem 2 for acute triangles and also covers some obtuse ones; the paper claims only the acute case)."""
import numpy as np, sympy as sp
def Delta(A, th, side1=False):
    A, th = np.radians(A), np.radians(th); c = 2*np.sin(A); c = c/c[0] if side1 else c; c2 = c**2; C = np.cos(th)
    M = lambda i, j, k: np.array([[1. if a == b and a != k else (-C[k] if {a, b} == {i, j} and a != b else 0.) for b in range(3)] for a in range(3)])
    q = [M(1,2,0), M(0,2,1), M(0,1,2)]; C1, C2 = c2[1]*q[0]-c2[0]*q[1], c2[1]*q[2]-c2[2]*q[1]
    p = np.polyfit([-1, 0, 1, 2], [np.linalg.det(C1+s*C2) for s in (-1, 0, 1, 2)], 3); a, b, c_, d = p
    return 18*a*b*c_*d - 4*b**3*d + b*b*c_*c_ - 4*a*c_**3 - 27*a*a*d*d
print('Delta (side 1):', Delta([60]*3, [40,70,60], True), Delta([60]*3, [60,60,30], True))
def positions(A, th):
    A, th = np.radians(A), np.radians(th); a2, b2, c2 = (2*np.sin(A))**2; C1, C2, C3 = np.cos(th)
    S = np.array([1, -2*C2, 1]); U = b2*np.array([1, 0, -1]) - (a2-c2)*S; W = np.array([2*b2*C1, -2*b2*C3])
    p = np.polysub(b2*np.polyadd(np.polyadd(np.polymul(W, W), np.polymul(U, U)), -2*C3*np.polymul(U, W)), c2*np.polymul(S, np.polymul(W, W)))
    n = 0
    for v in np.roots(p):
        if abs(v.imag) < 1e-7*(1+abs(v)) and v.real > 0 and np.polyval(U, v.real)/np.polyval(W, v.real) > 0: n += 1
    return n
def data(A, th):
    a, t = np.radians(A), np.radians(th); F = [np.cos(a[i])*np.cos(t[j])+np.cos(a[j])*np.cos(t[i]) for i, j in ((1,2),(0,2),(0,1))]
    return Delta(A, th), F
for A, th in (((125,23,32),(57,22,43)), ((125,23,32),(123,22,137)), ((143,35,2),(46,43,13)), ((107,59,14),(102,108,19)), ((150,3,27),(31,4,27.5))):
    D, F = data(A, th); print(A, th, 'positions', positions(A, th), 'Delta>0:', D > 0, 'signs F:', np.sign(F).astype(int))
rng = np.random.default_rng(3); n = bad = 0
while n < 40000:
    A = rng.dirichlet([1.5]*3)*180; th = rng.uniform(2, 178, 3)
    if not (2*th.max() < th.sum() < 360): continue
    d = th > A
    if ((~d) & (th >= 180-A)).any() or abs(th-A).min() < .3 or A.min() < 3: continue
    N = d.sum(); D, F = data(A, th); 
    if abs(D) < 1e-5: continue
    if N == 2: k = int(np.argmin(d)); o = [i for i in range(3) if i != k]; star = F[k] > 0 and max(A[o]) <= 90; want = 2 if star and D > 0 else 0
    else: want = {0: 4, 1: 3, 3: 1}[N] if D > 0 or N == 3 else {0: 2, 1: 1}[N]
    n += 1; g = positions(A, th)
    if g != want: bad += 1; print('  mismatch', A, th, 'found', g, 'table', want, 'Delta', D) if bad < 6 else None
print(f'Theorem 2: {n} random cases, {bad} mismatches')
