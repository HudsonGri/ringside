"""Repair edges, trace armco rows, write geo/track.npz (the file the animation uses)."""
import numpy as np, os
from scipy.ndimage import gaussian_filter1d, median_filter, gaussian_filter
G = os.path.expanduser("~/ring/geo"); OUT = os.path.expanduser("~/ring/renders/world")
A = np.load(G + "/w_strip_pts.npz")["A"]; q = np.load(G + "/w_pts_sd.npz"); T = dict(np.load(G + "/w_track_raw.npz")); S = T["S"]
s, d, Z, CL = q["s"].astype(float), q["d"].astype(float), A[:, 2].astype(float), A[:, 5]
# ---- edges: drop spans whose width leaves the running median, refill
w = T["hl"] + T["hr"]; med = median_filter(w, 4 * 90 + 1); bad = np.abs(w - med) > .30; bad &= (S < 4300)
bad = np.convolve(bad, np.ones(41), "same") > 0
for k in ("hl", "hr"): T[k] = np.interp(S, S[~bad], T[k][~bad]); T[k] = gaussian_filter1d(T[k], 10)
print("edge spans repaired:", [(float(S[a]), float(S[b])) for a, b in zip(np.flatnonzero(np.diff(bad.astype(int)) == 1), np.flatnonzero(np.diff(bad.astype(int)) == -1))])
# ---- height above the local verge ground
g = CL == 2; sb, db = 1.0, .25; s0 = S[0]; ns = int((S[-1] - s0) / sb) + 1; nd = int(36 / db)
def gi(a, b): return ((a - s0) / sb).astype(int).clip(0, ns - 1), ((b + 18) / db).astype(int).clip(0, nd - 1)
i, j = gi(s[g & (np.abs(d) < 18)], d[g & (np.abs(d) < 18)]); zz = Z[g & (np.abs(d) < 18)]
c = np.bincount(i * nd + j, minlength=ns * nd).reshape(ns, nd).astype(float); v = np.bincount(i * nd + j, weights=zz, minlength=ns * nd).reshape(ns, nd)
gz = gaussian_filter(v, (1.5, 1.2)) / np.maximum(gaussian_filter(c, (1.5, 1.2)), 1e-6); gz[gaussian_filter(c, (1.5, 1.2)) < .02] = np.nan
k = np.abs(d) < 17.9; ii, jj = gi(s[k], d[k]); h = Z[k] - gz[ii, jj]; sk, dk = s[k], d[k]
def trace(lo, hi, name, hmin=.3, hmax=1.45, smooth=30., bias=None):
    r = (h > hmin) & (h < hmax) & (dk > lo) & (dk < hi); st, dt = 2.0, .1; n1 = int((S[-1] - s0) / st) + 1; n2 = int(round((hi - lo) / dt))
    H = np.bincount(((sk[r] - s0) / st).astype(int).clip(0, n1 - 1) * n2 + ((dk[r] - lo) / dt).astype(int).clip(0, n2 - 1), minlength=n1 * n2).reshape(n1, n2).astype(float)
    # a rail is a thin column: subtract the broad background (bushes)
    E = gaussian_filter(H, (1.2, .8)) - gaussian_filter(H, (1.2, 7)) ; E = E / (E.max(1, keepdims=True) + 1.0)
    if bias is not None: E = E - .25 * np.abs((lo + (np.arange(n2) + .5) * dt)[None] - bias(s0 + (np.arange(n1) + .5) * st)[:, None])
    dd = np.arange(n2); C = np.zeros_like(E); B = np.zeros(E.shape, int); C[0] = E[0]; pen = .035 * (np.arange(-6, 7) ** 2) / 4
    for a in range(1, n1):
        best = np.full(n2, -1e9); arg = np.zeros(n2, int)
        for o, pc in zip(range(-6, 7), pen):
            sh = np.full(n2, -1e9); src = dd - o; m = (src >= 0) & (src < n2); sh[m] = C[a - 1][src[m]] - pc; u = sh > best; best[u] = sh[u]; arg[u] = src[u]
        C[a] = E[a] + best; B[a] = arg
    p = np.zeros(n1, int); p[-1] = C[-1].argmax()
    for a in range(n1 - 1, 0, -1): p[a - 1] = B[a][p[a]]
    path = lo + (p + .5) * dt; sup = np.array([H[a, max(0, p[a] - 2):p[a] + 3].sum() for a in range(n1)]); sc = s0 + (np.arange(n1) + .5) * st
    path = gaussian_filter1d(median_filter(path, 5), 1.5); print(name, "median d %.2f" % np.median(path), "support/2m med", np.median(sup), "empty %.0f%%" % (100 * np.mean(sup < 1)))
    return sc, path, sup
hl, hr = T["hl"], T["hr"]
sc, L1, sl = trace(5.2, 12.0, "left")
sc, R1, sr = trace(-8.6, -4.1, "right front", bias=lambda q: np.interp(q, [3300, 3780, 3800, 4180, 4215, 4300, 4330, 4450], [-6.9, -6.9, -5.6, -5.4, -4.6, -4.4, -5.6, -6.2]))
r2 = trace(-9.0, -5.6, "right second", bias=lambda q: np.interp(q, S, np.interp(S, sc, R1)) - 1.4)
def top(path, name):
    hh = []
    for a in range(len(sc)):
        m = (np.abs(sk - sc[a]) < 3) & (np.abs(dk - path[a]) < .25) & (h > .2) & (h < 1.7); hh.append(np.percentile(h[m], 92) if m.sum() > 6 else np.nan)
    print(name, "rail top above ground: median %.2f p10 %.2f p90 %.2f" % tuple(np.nanpercentile(hh, [50, 10, 90]))); return np.array(hh)
tl, tr, t2 = top(L1, "left"), top(R1, "right front"), top(r2[1], "right second")
al = np.interp(S, sc, L1); ar = -np.interp(S, sc, R1); a2 = -np.interp(S, sc, r2[1])
m = (S >= 3250) & (S <= 4500 + 1e-6); F = {k: v[m] for k, v in T.items()}
zz = F["z"]; ds = .25; gx = np.gradient(zz, ds); n = np.sqrt(1 + gx ** 2); tx, ty = F["tx"], F["ty"]; psi = np.unwrap(np.arctan2(ty, tx)); curv = gaussian_filter1d(np.gradient(psi, ds), 12)
kerb = [("R", 3535, 3577), ("L", 3465, 3505), ("L", 3622, 3682), ("R", 3793, 3862), ("L", 3978, 4058), ("R", 4064, 4168), ("L", 4194, 4236), ("R", 4303, 4382), ("L", 4358, 4402), ("R", 4428, 4492), ("L", 4452, 4500)]
Lr = np.load(G + "/w_ref_line.npz")                                # kerbs were read off the orthophoto strips in OSM s -> convert to refined arc length
def s_new(q):
    px, py = np.interp(q, Lr["s"], Lr["x"]), np.interp(q, Lr["s"], Lr["y"]); return float(S[np.argmin((T["x"] - px) ** 2 + (T["y"] - py) ** 2)])
print("osm s -> refined s:", [(q, round(s_new(q), 1)) for q in (3300, 3600, 3900, 4200, 4450)])
kerb = [(a, s_new(b), min(4500., s_new(c))) for a, b, c in kerb]
np.savez(G + "/track.npz", s=F["S"], x=F["x"], y=F["y"], z=zz, z_fine=F["z_fine"], z_smooth=F["z_smooth"], tx=tx / n, ty=ty / n, tz=gx / n, heading=psi, curvature=curv, bank=np.arctan(F["bank"]), bank_smooth=np.arctan(F["bank_smooth"]), crown=F["crown"],
    half_l=F["hl"], half_r=F["hr"], armco_l=al[m], armco_r=ar[m], armco_r2=a2[m], armco_r2_support=np.interp(S, sc, r2[2])[m], kerb_side=np.array([k[0] for k in kerb]), kerb_s0=np.array([k[1] for k in kerb], float), kerb_s1=np.array([k[2] for k in kerb], float), offset=np.array([352500., 5580800., 450.]))
print("len", len(F["S"]), "z range", zz.min(), zz.max(), "curv max", np.abs(curv).max(), "min radius", 1 / np.abs(curv).max())
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
gr = np.load(G + "/w_strip_grid.npz")
fig, ax = plt.subplots(3, 1, figsize=(16, 11))
r = (h > .3) & (h < 1.45); ax[0].scatter(sk[r][::2], dk[r][::2], s=.15, c="k"); ax[0].plot(sc, L1, "r", lw=.8); ax[0].plot(sc, R1, "r", lw=.8); ax[0].plot(r2[0], r2[1], "c", lw=.6); ax[0].plot(S, T["hl"], "b", lw=.7); ax[0].plot(S, -T["hr"], "b", lw=.7); ax[0].set_ylim(-13, 13); ax[0].set_xlim(3250, 4500)
ax[1].plot(sc, sl, lw=.6, label="left"); ax[1].plot(sc, sr, lw=.6, label="right front"); ax[1].plot(r2[0], r2[2], lw=.6, label="right 2nd"); ax[1].legend(); ax[1].set_ylim(0, 120); ax[1].set_xlim(3250, 4500)
ax[2].plot(F["S"], curv * 1000); ax[2].set_ylabel("curv 1/km + left"); ax[2].grid(); ax[2].set_xlim(3250, 4500); plt.tight_layout(); plt.savefig(OUT + "/track2.png", dpi=62)
