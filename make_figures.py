"""Figures 2, 5 and 7 of the paper (the others are TikZ in the paper). Which shapes fit a view is
computed by solving Grunert's equations directly, not with the theorems of the paper."""
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Latin Modern Roman', 'cmr10', 'DejaVu Serif'], 'mathtext.fontset': 'cm', 'font.size': 10, 'pdf.fonttype': 42, 'axes.formatter.use_mathtext': True})
INK, BLUE, ORANGE, RED, GREEN = '#222222', '#2a6fbb', '#d9822b', '#c0392b', '#2e8b57'
V = np.array([[0, 0], [1, 0], [.5, np.sqrt(3) / 2]])

def fits(A, th):
    """A: (m,3) triangle angles, th: ray angles, radians. Is there a solution with d1,d2,d3 > 0?"""
    a2, b2, c2 = (np.sin(A) ** 2).T; C1, C2, C3 = np.cos(th)
    # d2 = u d1, d3 = v d1;  u = U(v)/W(v)
    U = np.stack([b2 * 0 + b2 - (a2 - c2), 2 * C2 * (a2 - c2), -b2 - (a2 - c2)], 1)          # b2(v^2-1) - (a2-c2)(1+v^2-2vC2)
    W = np.stack([0 * b2, 2 * b2 * C1, -2 * b2 * C3], 1)
    def mul(p, q): return np.stack([sum(p[:, i] * q[:, k - i] for i in range(3) if 0 <= k - i < 3) for k in range(5)], 1)
    S = np.stack([1 + 0 * b2, -2 * C2 + 0 * b2, 1 + 0 * b2], 1); W2 = mul(W, W)
    # b2 (W^2 + U^2 - 2 U W C3) = c2 S W^2 has degree 6 formally; divide out by using the quartic obtained below
    lhs = b2[:, None] * (W2 + mul(U, U) - 2 * C3 * mul(U, W))
    r = np.zeros((len(A), 7)); r[:, 2:] = lhs
    for i in range(3):
        for k in range(5): r[:, i + k] -= c2 * S[:, i] * W2[:, k]
    r = r[:, 2:]                                      # W has degree 1, so S W^2 has degree 4
    M = np.zeros((len(A), 4, 4)); M[:, 0] = -r[:, 1:] / r[:, :1]; M[:, 1, 0] = M[:, 2, 1] = M[:, 3, 2] = 1
    v = np.linalg.eigvals(M); re = v.real
    u = (U[:, :1] * re ** 2 + U[:, 1:2] * re + U[:, 2:]) / (W[:, 1:2] * re + W[:, 2:])
    return ((abs(v.imag) < 1e-7 * (1 + abs(re))) & (re > 0) & (u > 0)).any(1)

n = 700
s, t = np.meshgrid((np.arange(n) + .5) / n, (np.arange(n) + .5) / n)
X, Y = s, t * np.sqrt(3) / 2                         # points of the drawing
A3 = Y / (np.sqrt(3) / 2); A2 = X - A3 / 2; A1 = 1 - A2 - A3
AA = np.stack([A1, A2, A3], -1) * np.pi; inside = AA.min(-1) > 1e-3
def region(th):
    m = np.zeros(X.shape); m[inside] = fits(AA[inside], np.radians(th)); return m
def frame(ax, name=True):
    ax.fill(*V.T, fc='none', ec=INK, lw=1, zorder=5); ax.set_aspect('equal'); ax.axis('off')
    if name:
        for p, l, ha, va in zip(V, ('1', '2', '3'), ('right', 'left', 'center'), ('top', 'top', 'bottom')):
            ax.text(*p, rf'$A_{l}=180^\circ$', ha=ha, va=va, fontsize=9.5)
def wall(ax, k, a):
    i, j = [m for m in range(3) if m != k]; a = a / 180
    p, q = a * V[k] + (1 - a) * V[i], a * V[k] + (1 - a) * V[j]; ax.plot(*zip(p, q), color=INK, lw=1.1, zorder=4)

fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.6), gridspec_kw=dict(wspace=.5))
for ax, th in zip(axs, ((50, 45, 35), (100, 80, 70))):
    m = region(th); D = AA < np.radians(th); N = D.sum(-1)
    ok = np.where(inside, 1., np.nan)
    for sel, col in ((N != 2, '#c3d8ef'), (N == 2, '#f5cda6')):
        z = ((m > 0) & sel & inside).astype(float); ax.contourf(X, Y, z, levels=[.5, 1.5], colors=[col])
    print(th, 'shapes with N != 2 that do not fit (away from ties):', int(((m == 0) & (N != 2) & inside & (abs(AA - np.radians(th)).min(-1) > .01)).sum()))
    print('   grid cells with N=2 that fit:', int((m > 0)[inside & (N == 2)].sum()), 'of', int((inside & (N == 2)).sum()))
    rg = np.random.default_rng(0); d = np.exp(rg.normal(size=(300000, 3)) * 1.5); c = np.cos(np.radians(th))
    l = np.stack([np.sqrt(d[:, i]**2 + d[:, j]**2 - 2*d[:, i]*d[:, j]*c[k]) for i, j, k in ((1,2,0),(0,2,1),(0,1,2))], 1)
    B = np.stack([np.arccos(np.clip((l[:, i]**2 + l[:, j]**2 - l[:, k]**2) / (2*l[:, i]*l[:, j]), -1, 1)) for i, j, k in ((1,2,0),(0,2,1),(0,1,2))], 1) / np.pi
    Bx, By = B @ V[:, 0], B @ V[:, 1]; ix = np.clip((Bx*n).astype(int), 0, n-1), np.clip((By/(np.sqrt(3)/2)*n).astype(int), 0, n-1); g = B.min(1) > .01
    print('   random triangles on the rays that fall on a cell marked as not fitting: %.4f' % (m[ix[1], ix[0]][g] == 0).mean(), ' N=2 share %.4f' % ((B*180 < th).sum(1) == 2).mean())
    for k in range(3): wall(ax, k, th[k])
    # names of the lines, one outside each side of the triangle
    for k, i, dx, ha, va in ((0, 1, (0, -.03), 'center', 'top'), (1, 2, (.03, 0), 'left', 'center'), (2, 0, (-.03, 0), 'right', 'center')):
        e = th[k] / 180 * V[k] + (1 - th[k] / 180) * V[i]; ax.text(e[0] + dx[0], e[1] + dx[1], r'$A_%d=\theta_%d$' % (k + 1, k + 1), ha=ha, va=va, fontsize=9.5)
    for p in {tuple(q) for q in D[inside][::53]}:
        q = inside & (D == np.array(p)).all(-1)
        if q.sum() > 400:
            w = q & ~((m > 0) & (N == 2)); w = w if w.sum() > 400 else q     # the number N, in the part that is not orange
            ax.text(X[w].mean(), Y[w].mean(), '$%d$' % sum(p), ha='center', va='center', fontsize=13 if q.sum() > 12000 else 9, zorder=6)
    frame(ax); ax.set_title(r'$\theta=(%d^\circ,%d^\circ,%d^\circ)$' % th, fontsize=10.5, y=1.1)
fig.legend(handles=[Patch(fc='#c3d8ef', ec=INK, lw=.5, label=r'$N\neq2$: fits'), Patch(fc='white', ec=INK, lw=.5, label='$N=2$: does not fit'), Patch(fc='#f5cda6', ec=INK, lw=.5, label='$N=2$: fits')], loc='lower center', ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(.5, .03))
fig.savefig('fig_deficits.pdf', bbox_inches='tight'); plt.close(fig)

from scipy import ndimage
fig, ax = plt.subplots(figsize=(4.6, 3.9)); fit3 = []
for th in ((50, 90, 90), (90, 50, 90), (90, 90, 50)):
    fit3.append(region(np.array(th) + np.array([1e-4, 2.3e-4, -1.7e-4])) > 0)
fit3 = np.array(fit3); cnt = fit3.sum(0)
print('shapes that fit all three views:', int((cnt == 3).sum()))
ax.contourf(X, Y, (cnt >= 1).astype(float), levels=[.5, 1.5], colors=['#c3d8ef']); ax.contourf(X, Y, (cnt == 2).astype(float), levels=[.5, 1.5], colors=['#5b8fc9'])
for m in fit3: ax.contour(X, Y, m.astype(float), levels=[.5], colors=[INK], linewidths=.7)
for p in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1)):       # the views that a region fits
    lab, k = ndimage.label((fit3 == np.array(p, bool)[:, None, None]).all(0))
    for i in range(1, k + 1):
        q = lab == i
        if q.sum() < 1200: continue
        d = ndimage.distance_transform_edt(np.pad(q, 1))[1:-1, 1:-1]; c = np.unravel_index(d.argmax(), d.shape)
        if sum(p) == 1: ax.text(X[c], Y[c], str(p.index(1) + 1), ha='center', va='center', fontsize=13, zorder=6)
        else:                                                                       # the name of a pair stands in the white corner next to it
            t = {(1, 1, 0): (.5, .66), (1, 0, 1): (.83, .085), (0, 1, 1): (.17, .085)}[p]
            ax.annotate(' and '.join(str(j + 1) for j in range(3) if p[j]), (X[c], Y[c]), t, ha='center', va='center', fontsize=11, zorder=7, arrowprops=dict(arrowstyle='-|>', color=INK, lw=.8, shrinkA=1, shrinkB=0))
fig.legend(handles=[Patch(fc='white', ec=INK, lw=.5, label='fits no view'), Patch(fc='#c3d8ef', ec=INK, lw=.5, label='fits one view'), Patch(fc='#5b8fc9', ec=INK, lw=.5, label='fits two views')], loc='lower center', ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(.5, .0))
frame(ax); fig.savefig('fig_sharp.pdf', bbox_inches='tight'); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.6, 2.4)); f = np.geomspace(.3, 60, 800)
for m, col in enumerate((BLUE, ORANGE, GREEN)):
    g = f / 4 ** m; ax.plot(f, 3 * np.degrees(np.arccos((g * g + 1 / 3) / (g * g + 5 / 3))), color=col, lw=1.4)
    ax.axvspan(4 ** m, 4 ** m * np.sqrt(2), color=col, alpha=.22, lw=0); ax.text(4 ** m * 2 ** .25, 318, f'group {m}', ha='center', color=col, fontsize=9)
ax.axhline(180, color=INK, lw=.7, ls='--'); ax.plot([.5, 3, 12, 48], [180] * 4, 'o', color=INK, ms=5, zorder=5)
ax.set_xscale('log'); ax.set_xlim(.3, 60); ax.set_ylim(0, 310); ax.set_yticks([0, 90, 180, 270]); ax.set_xticks([.5, 1, 3, 4, 12, 16, 48]); ax.minorticks_off()
ax.set_xticklabels(['0.5', '1', '3', '4', '12', '16', '48']); ax.set_xlabel('common focal length $f$ (logarithmic scale)'); ax.set_ylabel(r'angle sum $3\gamma$ (degrees)')
for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
fig.savefig('fig_gaps.pdf', bbox_inches='tight')
