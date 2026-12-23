"""Barrier + fence polylines snapped to laser returns -> geo/w_lines.npz (world XY every 0.5 m, ground z, measured top)."""
import numpy as np, os
from scipy.ndimage import gaussian_filter, gaussian_filter1d, median_filter
from scipy.spatial import cKDTree
G = os.path.expanduser("~/ring/geo"); OUT = os.path.expanduser("~/ring/renders/world"); OFF = np.array([352500., 5580800., 450.])
A = np.load(G + "/w_strip_pts_ext.npz")["A"]; X, Y, Z, CL = [A[:, i].astype(float) for i in (0, 1, 2, 5)]; T = np.load(G + "/w_track_raw_ext.npz"); S = T["S"]; tr = np.load(G + "/track.npz")
R = np.load(G + "/w_rasters.npz"); dgm = R["dgm"].astype(float) - OFF[2]; E0, N0 = int(R["E0"]) - OFF[0], int(R["N0"]) - OFF[1]
def gz(x, y):
    u, v = np.clip(x - E0 - .5, 0, dgm.shape[1] - 1.001), np.clip(y - N0 - .5, 0, dgm.shape[0] - 1.001); i, j = u.astype(int), v.astype(int); a, b = u - i, v - j; return dgm[j, i] * (1 - a) * (1 - b) + dgm[j, i + 1] * a * (1 - b) + dgm[j + 1, i] * (1 - a) * b + dgm[j + 1, i + 1] * a * b
H = Z - gz(X, Y); K1 = cKDTree(np.c_[X, Y][(H > .30) & (H < 1.35)]); P1 = np.c_[X, Y, H][(H > .30) & (H < 1.35)]; K2 = cKDTree(np.c_[X, Y][(H > 1.7) & (H < 4.2)]); P2 = np.c_[X, Y, H][(H > 1.7) & (H < 4.2)]
def sd(s, d): x, y, tx, ty = [np.interp(s, S, T[k]) for k in ("x", "y", "tx", "ty")]; return np.c_[x - ty * d, y + tx * d]
def res(P, step=.5): q = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; t = np.arange(0, q[-1], step); return np.c_[np.interp(t, q, P[:, 0]), np.interp(t, q, P[:, 1])]
def snap(P, K, Q, win=.8, sm=3.0, it=2):
    P = res(P)
    for n in range(it):
        t = np.gradient(P, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); nrm = np.c_[-t[:, 1], t[:, 0]]; o = np.full(len(P), np.nan)
        for i, ids in enumerate(K.query_ball_point(P, 1.6)):
            if not ids: continue
            v = Q[ids, :2] - P[i]; a, b = v @ t[i], v @ nrm[i]; m = (np.abs(a) < 1.4) & (np.abs(b) < win / (n + 1))
            if m.sum() >= 2: o[i] = np.median(b[m])
        g = np.isfinite(o); cov = g.mean(); idx = np.arange(len(o)); o = np.interp(idx, idx[g], o[g]) if g.sum() > 3 else np.zeros(len(o)); o = gaussian_filter1d(median_filter(o, 7, mode="nearest"), sm, mode="nearest"); P = res(P + nrm * o[:, None])
    return P, cov
def mid(k, a, b, sg): s = np.arange(a, b, 5.); return [(q, sg * np.interp(q, tr["s"], tr[k])) for q in s]
def SD(l): l = np.array(l, float); q = np.arange(l[0, 0], l[-1, 0], .5); return sd(q, np.interp(q, l[:, 0], l[:, 1]))
xy = lambda *p: np.array(p, float)
arm = dict(
 A1=SD([(3290, 8.8), (3295, 8.2), (3300, 7.8), (3305, 7.45)] + mid("armco_l", 3312, 3500, 1) + [(3510, 6.8), (3520, 6.4), (3527, 5.95)]),
 A2=SD([(3527.5, 9.6), (3531, 8.7), (3535, 7.9), (3540, 7.55)] + mid("armco_l", 3546, 4130, 1) + [(4136, 7.4)]),
 A3=SD([(4138, 11.1), (4142, 10.7), (4147, 10.1), (4155, 9.3), (4165, 8.4), (4175, 7.75), (4185, 7.3)] + mid("armco_l", 4192, 4306, 1) + [(4315, 7.9), (4320, 8.3), (4328, 9.4), (4335, 9.9), (4345, 10.7), (4354, 11.7)]),
 A4=xy((305.5, 518.5), (330, 541), (352, 558), (366, 569), (372, 578), (374.5, 590), (374, 602), (370, 620), (366, 640), (363, 658), (361, 676), (363, 688), (369, 699), (378, 708), (396, 721), (440, 752), (478, 780)),
 A5=np.r_[SD([(3299, -10.6), (3302, -9.4), (3306, -8.0), (3310, -7.3), (3316, -7.0)] + mid("armco_r", 3325, 4425, -1)), xy((391.5, 558.5), (398, 567.5), (404, 580), (409, 596), (410, 612), (408, 635), (408, 655), (410, 680), (416, 700), (428, 720), (447, 738), (487, 768))])
fen = dict(
 F1=SD([(3789, -7.5), (3800, -7.3), (3900, -7.35), (4000, -7.2), (4120, -7.2), (4160, -7.3), (4200, -6.2), (4250, -6.4), (4304, -6.7)]),
 F2=SD([(3630, 10.2), (3636.5, 7.7)]), F3=SD([(3997, 12.5), (3999, 10.3), (4008, 8.9)]), F4=SD([(4123, 14), (4131, 10)]), F5=SD([(4185, 14), (4199, 7.6)]),
 F6=np.r_[SD([(4195, 17.5), (4210, 16.6), (4225, 16.0), (4240, 15.5), (4255, 14.6), (4270, 14.1), (4285, 13.6)]), xy((292.8, 462), (292.5, 480), (292.5, 515), (297, 533), (312, 548), (345, 566), (358, 582), (364, 596), (364, 612), (361, 640), (358, 670), (358, 686), (364, 700), (378, 716), (392, 731), (394, 738), (430, 763), (470, 791))])
o = {}
for grp, K, Q, w in ((arm, K1, P1, .9), (fen, K2, P2, 1.4)):
    for n, P in grp.items():
        Pn, cov = snap(P, K, Q, w); zg = gaussian_filter1d(gz(Pn[:, 0], Pn[:, 1]), 6); top = []
        for i, ids in enumerate(K.query_ball_point(Pn, .45)): top.append(np.percentile(Q[ids, 2], 90) if len(ids) > 2 else np.nan)
        L = .5 * len(Pn); print(n, "len %.0f m" % L, "laser coverage %.0f%%" % (100 * cov), "top %.2f" % np.nanmedian(top)); o[n] = np.c_[Pn, zg]; o[n + "_top"] = np.nanmedian(top)
np.savez(G + "/w_lines.npz", **o)
# is there a fence left of the track between F5 and F6?
sdq = np.load(G + "/w_pts_sd_ext.npz"); s, d = sdq["s"], sdq["d"]
for a in range(4195, 4300, 15): m = (s > a) & (s < a + 15) & (d > 6) & (d < 18) & (H > 1.8) & (H < 3.6); h, e = np.histogram(d[m], np.arange(6, 18.5, .5)); print(a, "left fence search:", [(float(e[i]), int(h[i])) for i in np.argsort(-h)[:3]])
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(22, 13)); m = (H > .3) & (H < 3.2)
for a, lim in zip(ax, ((180, 330, 180, 420), (285, 485, 430, 795))):
    a.scatter(X[m][::3], Y[m][::3], c=H[m][::3], s=.5, cmap="Greys_r", vmin=-1, vmax=5)
    for n in arm: a.plot(o[n][:, 0], o[n][:, 1], "b", lw=1.2)
    for n in fen: a.plot(o[n][:, 0], o[n][:, 1], "r", lw=1.2)
    a.set_xlim(*lim[:2]); a.set_ylim(*lim[2:]); a.set_aspect("equal")
plt.tight_layout(); plt.savefig(OUT + "/lines.jpg", dpi=55)
