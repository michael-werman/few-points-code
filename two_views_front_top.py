"""Theorem 7(c), case 2 (front view and top view) with prescribed focal lengths, Theorem 1(c) and Theorem 7(a) on random data.
A: Theorem 7(c), case 2, front view / top view construction, prescribed focal lengths.
B: Theorem 7(c), case 1 for images related by an affine map, by another construction than in the paper.
C: Theorem 1(c), turning a position into the plane.
D: Theorem 7(a), sign condition on random scenes.
Every camera is tested as an ordinary pinhole camera: centre, proper rotation, focal length."""
import numpy as np
from scipy.optimize import fsolve
rng = np.random.default_rng(1)
def rot(t): return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])

def pinhole(P, C, R, f):                 # rows of R: r1, r2, n
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-7) and np.linalg.det(R) > 0
    q = (P - C) @ R.T; return f * q[:, :2] / q[:, 2:], q[:, 2]

# ---------- A ----------
def normalise(x, y):
    """rotate and scale both views so that x_i1 = y_i1 + const"""
    M = np.c_[x, -y, np.ones(4)]                       # sigma.x - sigma'.y + const = 0
    k = np.linalg.svd(M)[2][-1]
    out = []
    for z, s in ((x, k[:2]), (y, k[2:4])):
        out.append(np.array([[s[0], s[1]], [-s[1], s[0]]]))   # rotation times |s|
    return out
def sqrtm(Q): w, V = np.linalg.eigh(Q); return V @ np.diag(np.sqrt(w)) @ V.T
def cams(q, eps, xs, P0):
    Q = np.array([[1, q[0], q[1]], [q[0], q[2], 0], [q[1], 0, q[3]]]); H = sqrtm(Q)
    P = P0 @ np.linalg.inv(H)
    V = np.linalg.inv(np.c_[P, np.ones(4)])[:3].T      # gradients of the barycentric coordinates
    res = []
    for e, z in zip(eps, xs):
        u = np.zeros(3)
        for _ in range(200):
            t = 1 + e * P @ u; X = (t * z[:, 0]) @ V; Y = (t * z[:, 1]) @ V
            un = np.cross(X, Y); un /= np.linalg.norm(un)
            if np.linalg.norm(un - u) < 1e-15: break
            u = un
        res.append((u, X, Y, t))
    return P, res
def solveA(x, y, f1, f2):
    S1, S2 = normalise(x, y); X_, Y_ = x @ S1.T, y @ S2.T
    s1, s2 = np.sqrt(np.linalg.det(S1)), np.sqrt(np.linalg.det(S2))
    P0 = np.c_[X_[:, 0], X_[:, 1], Y_[:, 1]]; F = (f1 * s1, f2 * s2)
    def eq(v):
        eps = v[4:] / np.array(F); P, r = cams(v[:4], eps, (X_, Y_), P0)
        g = []
        for (u, X, Y, t), e, f in zip(r, eps, F): g += [X @ Y, X @ X - Y @ Y, np.linalg.norm(X) / (e * f) - 1]
        return g
    v, info, ok, _ = fsolve(eq, [0, 0, 1, 1, 1, 1], xtol=1e-14, full_output=True)
    if max(abs(np.array(eq(v)))) > 1e-9: return None
    eps = v[4:] / np.array(F); P, r = cams(v[:4], eps, (X_, Y_), P0); Cs = []; err = 0
    for (u, X, Y, t), e, z, S, s, f in zip(r, eps, (x, y), (S1, S2), (s1, s2), (f1, f2)):
        T = e * u; A = np.array([T, X, Y]); vals = np.array([t[0], t[0] * (z @ S.T)[0, 0], t[0] * (z @ S.T)[0, 1]])
        C = P[0] - np.linalg.solve(A, vals); R = np.array([X / np.linalg.norm(X), Y / np.linalg.norm(Y), u])
        R2 = np.eye(3); R2[:2, :2] = (S / s).T; R = R2 @ R              # undo the rotation of the pixels
        im, d = pinhole(P, C, R, f); assert (d > 0).all(); err = max(err, abs(im - z).max()); Cs.append(C)
    assert np.linalg.norm(Cs[0] - Cs[1]) > 1; return err
n = bad = 0; worst = 0
for _ in range(400):
    x, y = rng.uniform(-1, 1, (2, 4, 2))
    f0 = 10 ** rng.uniform(3, 5, 2); e = solveA(x, y, *f0); n += 1
    if e is None: bad += 1
    else: worst = max(worst, e)
print(f'A: {n} random pairs with prescribed f in 1e3..1e5: {n-bad} solved, largest pixel error {worst:.1e}')

# ---------- B ----------
def family(a1, a2, b):                   # the camera of (*) for A = (a1, a2), b
    g = np.linalg.norm(a2); s2 = a2 / g; s1 = np.array([s2[1], -s2[0]]); s1 = s1 * np.sign(a1 @ s1)
    l, eta, c = a1 @ s1 / g, -a1 @ s2 / g, -b @ s1 / g; assert abs(c) < 1 and l > 0; s = np.sqrt(1 - c * c)
    S = np.c_[s1, s2]; d = np.linalg.det(S)
    C = np.array([l * c, eta, l * s]); n = np.array([s, 0, -c]); r1 = -np.array([c, 0, s]); r2 = np.array([0, 1., 0])
    if d < 0: m = np.array([1, 1, -1]); C, n, r1, r2 = C * m, n * m, r1 * m, r2 * m
    return C, np.vstack([S @ np.array([r1, r2]), n]), g * s
def solveB(x, B, w):
    y = x @ B.T + w; ev, V = np.linalg.eigh(B.T @ B); J = rot(np.pi / 2)
    if ev[1] - ev[0] < 1e-9 * ev[1]:                   # similarity: Bs' orthogonal to w
        if np.linalg.norm(w) < 1e-12: s = np.array([1., 0])
        else: sp = np.linalg.solve(B, J @ w); sp /= np.linalg.norm(sp); s = -J @ sp
        al = (x @ s).min() - 1
    else:
        s0 = V[:, 0]
        if abs(w @ B @ J @ s0) < 1e-12: s = s0; al = (x @ s).min() - 1
        else:
            for tau in [z * 2.0 ** -k for k in range(1, 60) for z in (1, -1)]:
                s = rot(tau) @ s0; D = (B @ s) @ (B @ J @ s); al = -(w @ B @ J @ s) / D
                if al < (x @ s).min() - 1e-3: break
            else: raise RuntimeError
    sp = J @ s; ga = 2 * max(abs(al), np.linalg.norm(al * B @ s + w) / np.linalg.norm(B @ sp), .1)
    pi = x @ s - al; chi = x @ sp / ga; P = np.c_[1 / pi, chi / pi, 0 * pi]
    k1 = family(s, ga * sp, al * s); k2 = family(B @ s, ga * B @ sp, al * B @ s + w); err = 0
    for z, k in ((x, k1), (y, k2)):
        im, d = pinhole(P, *k); assert (d > 0).all(); err = max(err, abs(im - z).max() / abs(z).max())
    return err, np.linalg.norm(k1[0] - k2[0])
worst = 0; same = np.inf; n = 0
for it in range(8000):
    x = rng.uniform(-1, 1, (4, 2)); B = rng.normal(size=(2, 2)); w = rng.normal(size=2)
    if it % 4 == 1: w = 0 * w
    if it % 4 == 2: B = rot(rng.uniform(0, 7)) * rng.uniform(.3, 3) @ np.diag([1, rng.choice([-1, 1])])
    if it % 8 == 3: B = rot(rng.uniform(0, 7)) * 1.3 @ np.diag([1, -1]); w = 0 * w
    if abs(np.linalg.det(B)) < .02: continue
    e, d = solveB(x, B, w); worst = max(worst, e); same = min(same, d); n += 1
print(f'B: {n} affine pairs: largest relative pixel error {worst:.1e}, smallest distance of centres {same:.1e}')

# ---------- C ----------
def ang(a, b): return np.arccos(np.clip((a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1), -1, 1))
m = 1_000_000; ph = rng.uniform(0, 2 * np.pi, (m, 3)); T = np.stack([np.cos(ph), np.sin(ph), 0 * ph], -1)     # R = 1, O = 0
X = np.c_[rng.normal(size=(m, 2)) * 1.2, np.abs(rng.normal(size=m)) * rng.choice([.05, .5, 1.5], m)]
A = np.stack([ang(T[:, (k+1) % 3] - T[:, k], T[:, (k+2) % 3] - T[:, k]) for k in range(3)], 1)
th = np.stack([ang(T[:, (k+1) % 3] - X, T[:, (k+2) % 3] - X) for k in range(3)], 1)
ok = A.min(1) > 1e-3; r = np.linalg.norm(X[:, :2], axis=1); N = (th > A).sum(1)
viol = 0; cnt = 0; s = np.zeros((m, 2))
for j in range(3):
    a, b = T[:, (j+1) % 3, :2], T[:, (j+2) % 3, :2]; e = b - a; L = np.linalg.norm(e, axis=1, keepdims=True)
    nu = np.c_[-e[:, 1], e[:, 0]] / L; nu *= np.sign(((T[:, j, :2] - a) * nu).sum(1, keepdims=True)); s += L * nu
    de = ((X[:, :2] - a) * nu).sum(1); Xj = X[:, :2] + (np.hypot(de, X[:, 2]) - de)[:, None] * nu
    D = ok & (th[:, j] > A[:, j] + 1e-9); cnt += D.sum(); viol += (np.linalg.norm(Xj[D], axis=1) >= 1).sum()
print(f'C: {cnt} deficits, turned point not inside the circle: {viol}; N=3: {(ok&(N==3)).sum()} positions, on or outside the cylinder: {(ok&(N==3)&(r>=1)).sum()}; |sum c_j nu_j| <= {abs(s).max():.0e}')

# ---------- D ----------
bad = cnt = 0
for _ in range(60000):
    u, v = rng.normal(size=(2, 3)); C1 = rng.normal(size=3); K = rng.normal(size=(4, 2)); P = C1 + K @ np.array([u, v])
    n1 = np.array(u) + rng.normal() * v; d1 = (P - C1) @ n1
    if (d1 <= 0).any(): continue
    pos = (P - C1) @ v / d1                                    # position on the line in view 1
    M = rng.normal(size=(3, 3)); C2 = rng.normal(size=3) * 2; q = (P - C2) @ M.T
    if (q[:, 2] <= 0).any(): continue
    y = q[:, :2] / q[:, 2:]; rho = np.linalg.svd(np.c_[y, np.ones(4)].T)[2][-1]
    a, b = pos[rho > 0], pos[rho < 0]; cnt += 1; bad += a.max() < b.min() or b.max() < a.min()
print(f'D: {cnt} scenes with positive depths, sign condition violated: {bad}')
