"""Refine the road from LAZ (reflectance edges + ground surface) -> geo/track.npz. World frame = UTM32N - OFFSET."""
import numpy as np, os
from scipy.ndimage import gaussian_filter1d, median_filter, gaussian_filter
from scipy.spatial import cKDTree
SUF = os.environ.get("W_SUF", ""); G = os.path.expanduser("~/ring/geo"); OUT = os.path.expanduser("~/ring/renders/world")
A = np.load(G + f"/w_strip_pts{SUF}.npz")["A"].astype(np.float64); L = np.load(G + f"/w_ref_line{SUF}.npz")
P, Z, CL, RF = A[:, :2], A[:, 2], A[:, 5], A[:, 6]
gnd = CL == 2
def project(line, pts, R=40):
    x, y, tx, ty, s = line; T = cKDTree(np.c_[x, y]); dist, i = T.query(pts, workers=-1); ax = pts[:, 0] - x[i]; ay = pts[:, 1] - y[i]
    return s[i] + ax * tx[i] + ay * ty[i], ay * tx[i] - ax * ty[i], dist
def frame(x, y, step=0.25, s0=None):
    ds = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]; n = int(ds[-1] / step); q = np.arange(n + 1) * step
    x, y = np.interp(q, ds, x), np.interp(q, ds, y); tx, ty = np.gradient(x), np.gradient(y); h = np.hypot(tx, ty); return x, y, tx / h, ty / h, q + (s0 or 0)
ref = frame(L["x"], L["y"], .25, 3150.0)
def repair(Sc, EL, ER):
    w = EL - ER; med = median_filter(w, 91); bad = (np.abs(w - med) > .14) & (Sc < 4300); bad = np.convolve(bad, np.ones(13), "same") > 0; g = ~bad
    return np.interp(Sc, Sc[g], EL[g]), np.interp(Sc, Sc[g], ER[g])
for it in range(5):
    s, d, dist = project(ref, P); S = ref[4]; ns = len(S)
    k = gnd & (np.abs(d) < 9); dv = np.arange(-9, 9, .05)
    H, _, _ = np.histogram2d(s[k], d[k], bins=[np.r_[S[::4], S[-1] + 1], np.r_[dv, 9]], weights=RF[k]); C, _, _ = np.histogram2d(s[k], d[k], bins=[np.r_[S[::4], S[-1] + 1], np.r_[dv, 9]])
    sg = (1.6, 1.3); prof = gaussian_filter(H, sg) / np.maximum(gaussian_filter(C, sg), 1e-3)      # 1 m bins along, 5 cm across
    Sc = S[::4] + .5; dc = dv + .025; el, er = np.full(len(Sc), np.nan), np.full(len(Sc), np.nan)
    lim = 2.2 if it == 0 else 3.35
    for i in range(len(Sc)):
        p = prof[i]; mid = np.abs(dc) < 2.0; asph = np.median(p[mid]); th = asph + .5 * (np.clip(-4.5 - asph, 4, 14))
        a = np.flatnonzero((dc > lim) & (p > th)); b = np.flatnonzero((dc < -lim) & (p > th))
        if len(a): el[i] = dc[a[0]]
        if len(b): er[i] = dc[b[-1]]
    def clean(e):
        e = np.where(np.isfinite(e), e, np.nanmedian(e)); m = median_filter(e, 15); bad = np.abs(e - m) > .35; e = np.where(bad, m, e); return gaussian_filter1d(median_filter(e, 5), 2.5)
    EL, ER = repair(Sc, clean(el), clean(er)); c = (EL + ER) / 2; cS = np.interp(S, Sc, c)
    x, y, tx, ty, _ = ref; nx, ny = x - ty * cS, y + tx * cS; sm = 24 if it < 2 else 16
    nx, ny = gaussian_filter1d(nx, sm), gaussian_filter1d(ny, sm)
    print("iter", it, "centre shift rms %.3f max %.3f" % (np.sqrt(np.mean(c**2)), np.abs(c).max()), "width med %.2f [%.2f %.2f]" % (np.median(EL - ER), (EL - ER).min(), (EL - ER).max()))
    # keep s=3250 anchored to the OSM parameter
    ref = frame(nx, ny, .25, 0.0); i0 = np.argmin(np.hypot(ref[0] - np.interp(3250, L["s"], L["x"]), ref[1] - np.interp(3250, L["s"], L["y"]))); ref = (*ref[:4], ref[4] - ref[4][i0] + 3250.0)
s, d, dist = project(ref, P); S = ref[4]
# final edges (white-line inner edge) on the final line
def edges():
    k = gnd & (np.abs(d) < 9); dv = np.arange(-9, 9, .05); B = [np.r_[S[::4], S[-1] + 1], np.r_[dv, 9]]
    H, _, _ = np.histogram2d(s[k], d[k], bins=B, weights=RF[k]); C, _, _ = np.histogram2d(s[k], d[k], bins=B); prof = gaussian_filter(H, (1.6, 1.3)) / np.maximum(gaussian_filter(C, (1.6, 1.3)), 1e-3)
    Sc = S[::4] + .5; dc = dv + .025; el, er = [], []
    for p in prof:
        asph = np.median(p[np.abs(dc) < 2]); th = asph + .5 * np.clip(-4.5 - asph, 4, 14); a = np.flatnonzero((dc > 3.3) & (p > th)); b = np.flatnonzero((dc < -3.3) & (p > th)); el.append(dc[a[0]] if len(a) else np.nan); er.append(dc[b[-1]] if len(b) else np.nan)
    return (Sc, *repair(Sc, clean(np.array(el)), clean(np.array(er))), prof, dc)
Sc, EL, ER, prof, dc = edges(); hl, hr = np.interp(S, Sc, EL), -np.interp(S, Sc, ER)
# surface: z(s,d) = zc + bank*d + crown*d^2, sliding weighted LSQ on asphalt ground returns
k = gnd & (d < np.interp(s, S, hl) - .15) & (d > -np.interp(s, S, hr) + .15); ks, kd, kz = s[k], d[k], Z[k]; o = np.argsort(ks); ks, kd, kz = ks[o], kd[o], kz[o]
def fit(sig, q):
    out = np.zeros((len(q), 3)); w = 3 * sig
    for j, sc in enumerate(q):
        a, b = np.searchsorted(ks, [sc - w, sc + w]); u, v, z = ks[a:b] - sc, kd[a:b], kz[a:b]
        if len(u) < 40: out[j] = np.nan; continue
        W = np.exp(-.5 * (u / sig) ** 2); M = np.c_[np.ones_like(u), v, v * v, u, u * u]
        for _ in range(3):
            c, *_ = np.linalg.lstsq(M * np.sqrt(W)[:, None], z * np.sqrt(W), rcond=None); r = z - M @ c; mad = 1.48 * np.median(np.abs(r - np.median(r))) + 1e-4; W = np.exp(-.5 * (u / sig) ** 2) * (np.abs(r) < 3 * mad)
        out[j] = c[:3]
    for c in range(3): g = np.isfinite(out[:, c]); out[:, c] = np.interp(q, q[g], out[g, c])
    return out, mad
q = S[::4]; fine, mad = fit(1.3, q); print("asphalt point scatter (1 sigma) m", mad)
I = lambda v, sg: gaussian_filter1d(np.interp(S, q, v), sg)
z_fine = I(fine[:, 0], 4); z = I(fine[:, 0], 14); z_smooth = I(fine[:, 0], 40); bank = I(fine[:, 1], 14); bank_smooth = I(fine[:, 1], 40); crown = I(fine[:, 2], 40)
print("residual roughness fine-vs-14: rms mm", 1000 * np.std(z_fine - z), " fine-vs-40:", 1000 * np.std(z_fine - z_smooth))
np.savez(G + f"/w_track_raw{SUF}.npz", S=S, x=ref[0], y=ref[1], tx=ref[2], ty=ref[3], hl=hl, hr=hr, z_fine=z_fine, z=z, z_smooth=z_smooth, bank=bank, bank_smooth=bank_smooth, crown=crown)
np.savez(G + f"/w_pts_sd{SUF}.npz", s=s.astype(np.float32), d=d.astype(np.float32), dist=dist.astype(np.float32))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(5, 1, figsize=(15, 13), sharex=True); g = (S > 3250) & (S < 4700)
ax[0].plot(S[g], z_smooth[g]); ax[0].set_ylabel("z"); ax[1].plot(S[g], 100 * np.gradient(z_smooth, S)[g]); ax[1].set_ylabel("grade %")
ax[2].plot(S[g], np.degrees(np.arctan(bank[g])), lw=.7); ax[2].plot(S[g], np.degrees(np.arctan(bank_smooth[g]))); ax[2].set_ylabel("bank deg (+ = left side high)")
ax[3].plot(S[g], hl[g], label="half L"); ax[3].plot(S[g], hr[g], label="half R"); ax[3].legend(); ax[4].plot(S[g], 1000 * (z_fine - z_smooth)[g], lw=.6); ax[4].set_ylabel("bumps mm")
for a in ax: a.grid(alpha=.4)
plt.tight_layout(); plt.savefig(OUT + f"/track_raw{SUF}.png", dpi=65)
