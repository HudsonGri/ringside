"""Evidence strips in track coordinates: orthophoto + laser reflectance of the asphalt, and objects standing beside the road.  -> renders/world/survey_*.jpg, geo/w_survey.npz"""
import numpy as np, os, rasterio, cv2
from scipy.ndimage import gaussian_filter, map_coordinates
R = os.path.expanduser("~/ring"); G = R + "/geo"; OUT = R + "/renders/world"; OFF = np.array([352500., 5580800., 450.])
g = np.load(G + "/w_geo.npz"); S = g["S"]; I = lambda k, s: np.interp(s, S, g[k])
A = np.load(G + "/w_strip_pts_ext.npz")["A"]; q = np.load(G + "/w_pts_sd_ext.npz"); s, d = q["s"].astype(float), q["d"].astype(float); cl = A[:, 5]; rf = A[:, 6].astype(float); am = A[:, 7].astype(float)
S0, S1 = 3290., 4500.; ds, dd = .1, .1; ns, nd = int((S1 - S0) / ds), int(10 / dd)
m = (cl == 2) & (np.abs(d) < 5) & (s > S0) & (s < S1); i = ((s[m] - S0) / ds).astype(int); j = ((5 - d[m]) / dd).astype(int).clip(0, nd - 1)
c = np.zeros((nd, ns)); v = np.zeros((nd, ns)); np.add.at(c, (j, i), 1); np.add.at(v, (j, i), rf[m]); sg = 1.1; ref = gaussian_filter(v, sg) / np.maximum(gaussian_filter(c, sg), 1e-4); print("ground pts per m2 on road %.0f" % (m.sum() / (10 * (S1 - S0))))
sa, da = S0 + (np.arange(ns) + .5) * ds, 5 - (np.arange(nd) + .5) * dd; X = I("x", sa)[None] - I("ty", sa)[None] * da[:, None] + OFF[0]; Y = I("y", sa)[None] + I("tx", sa)[None] * da[:, None] + OFF[1]
with rasterio.open(G + "/dop20_352_5580.jp2") as r:
    w = rasterio.windows.from_bounds(X.min() - 3, Y.min() - 3, X.max() + 3, Y.max() + 3, r.transform).round_offsets().round_lengths(); im = r.read([1, 2, 3], window=w).astype(np.float32); t = r.window_transform(w)
cc, rr = (X - t.c) / t.a - .5, (Y - t.f) / t.e - .5; orth = np.stack([map_coordinates(b, [rr, cc], order=3, mode="nearest") for b in im], -1)
np.savez(G + "/w_survey.npz", ref=ref.astype(np.float32), orth=orth.clip(0, 255).astype(np.uint8), sa=sa, da=da)
def flat(a, k=(12, 90)): b = a - gaussian_filter(a, k); return b
def norm(a, lo, hi): lo, hi = np.percentile(a, [lo, hi]); return (np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
road = np.abs(da) < 3.7; oy = orth.mean(-1); on = flat(np.where(road[:, None], oy, np.median(oy[road]))); rn = flat(np.where(road[:, None], ref, np.median(ref[road]))); lo1, hi1 = np.percentile(on[road], [1, 99.5]); lo2, hi2 = np.percentile(rn[road], [1, 99.5])
L = 121.; sc = 14
for part, chunk in enumerate(np.array_split(np.arange(10), 4)):
    rows = []
    for k in chunk:
        a, b = int(k * L / ds), int((k + 1) * L / ds); o1 = np.clip((orth[:, a:b] / 255.) ** .75 * 255 * 1.1, 0, 255).astype(np.uint8)[..., ::-1]; o2 = cv2.cvtColor((np.clip((on[:, a:b] - lo1) / (hi1 - lo1), 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR); o3 = cv2.cvtColor((np.clip((rn[:, a:b] - lo2) / (hi2 - lo2), 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        st = np.concatenate([cv2.resize(x_, (int(L * sc), int(10 * sc)), interpolation=cv2.INTER_CUBIC) for x_ in (o1, o2, o3)])
        for sm in np.arange(np.ceil((S0 + k * L) / 10) * 10, S0 + (k + 1) * L, 10): x_ = int((sm - S0 - k * L) * sc); cv2.line(st, (x_, 0), (x_, 10), (0, 255, 255), 1); cv2.putText(st, "%d" % sm, (x_ + 3, 14), 0, .42, (0, 255, 255), 1)
        rows += [st, np.full((8, st.shape[1], 3), (0, 0, 255), np.uint8)]
    cv2.imwrite(f"{OUT}/survey_road_{part}.jpg", np.concatenate(rows), [1, 88])
# ---- standing objects: height above ground, seen from above, |d| < 22
zg = np.zeros(0); hh = A[:, 2].astype(float); gi = (cl == 2) & (np.abs(d) < 24) & (s > S0) & (s < S1); bs = .5; nS, nD = int((S1 - S0) / bs), int(48 / bs); a_ = ((s[gi] - S0) / bs).astype(int); b_ = ((24 - d[gi]) / bs).astype(int).clip(0, nD - 1); cg = np.zeros((nD, nS)); vg = np.zeros((nD, nS)); np.add.at(cg, (b_, a_), 1); np.add.at(vg, (b_, a_), hh[gi]); gz = gaussian_filter(vg, 1.2) / np.maximum(gaussian_filter(cg, 1.2), 1e-6)
ng = (cl != 2) & (np.abs(d) < 22) & (s > S0) & (s < S1); h = hh[ng] - map_coordinates(gz, [(24 - d[ng]) / bs - .5, (s[ng] - S0) / bs - .5], order=1); sn, dn, rn_ = s[ng], d[ng], rf[ng]; np.savez(G + "/w_standing.npz", s=sn.astype(np.float32), d=dn.astype(np.float32), h=h.astype(np.float32), rf=rn_.astype(np.float32))
px = .1; W_, H_ = int(L / px), int(44 / px); cmap = lambda t: cv2.applyColorMap((np.clip(t, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
for part, chunk in enumerate(np.array_split(np.arange(10), 4)):
    rows = []
    for k in chunk:
        mm = (sn >= S0 + k * L) & (sn < S0 + (k + 1) * L) & (h > .25) & (h < 9); o = np.lexsort((h[mm],)); ii = ((sn[mm] - S0 - k * L) / px).astype(int).clip(0, W_ - 1); jj = ((22 - dn[mm]) / px).astype(int).clip(0, H_ - 1); hm = np.zeros((H_, W_)); np.maximum.at(hm, (jj, ii), h[mm]); im_ = cmap(hm / 8.); im_[hm == 0] = 20; im_ = cv2.resize(cv2.dilate(im_, np.ones((2, 2))), None, fx=1.4, fy=1.0, interpolation=cv2.INTER_NEAREST)
        for sm in np.arange(np.ceil((S0 + k * L) / 10) * 10, S0 + (k + 1) * L, 10): x_ = int((sm - S0 - k * L) / px * 1.4); cv2.line(im_, (x_, 0), (x_, 8), (255, 255, 255), 1); cv2.putText(im_, "%d" % sm, (x_ + 3, 12), 0, .42, (255, 255, 255), 1)
        for dm in (-20, -10, 0, 10, 20): cv2.putText(im_, "%+d" % dm, (2, int((22 - dm) / px) + 4), 0, .4, (255, 255, 255), 1)
        rows += [im_, np.full((8, im_.shape[1], 3), (0, 0, 255), np.uint8)]
    cv2.imwrite(f"{OUT}/survey_obj_{part}.jpg", np.concatenate(rows), [1, 85])
print("done")
