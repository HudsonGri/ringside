"""All WORLD surfaces as arrays -> geo/w_geo.npz (built into meshes by world_build.py). World frame."""
import numpy as np, os, rasterio, glob, re, urllib.request
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates, distance_transform_edt, zoom
from scipy.spatial import cKDTree
from pyproj import Transformer
G = os.path.expanduser("~/ring/geo"); OFF = np.array([352500., 5580800., 450.]); rng = np.random.default_rng(7)
def sstep(x, a, b): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def noise2(x, y, scale, seed, oct=4):                       # value noise on world coordinates (metres)
    out = np.zeros_like(x); amp = 1.; tot = 0
    for o in range(oct):
        r = np.random.default_rng(seed + o).random((257, 257)); u, v = (x / scale * 2 ** o) % 256, (y / scale * 2 ** o) % 256; i, j = u.astype(int), v.astype(int); a, b = u - i, v - j; a = a * a * (3 - 2 * a); b = b * b * (3 - 2 * b)
        out += amp * (r[j, i] * (1 - a) * (1 - b) + r[j, i + 1] * a * (1 - b) + r[j + 1, i] * (1 - a) * b + r[j + 1, i + 1] * a * b); tot += amp; amp *= .5
    return out / tot
# ------------------------------------------------ big DGM mosaic (1 m)
EA, EB, NA, NB = 351, 354, 5579, 5583; W, H = (EB - EA) * 1000, (NB - NA) * 1000; dg = np.full((H, W), np.nan, np.float32); do = dg.copy()
for kind, arr in (("dgm1", dg), ("dom1", do)):
    for e in range(EA, EB):
        for n in range(NA, NB):
            f = f"{G}/{kind}_{e}_{n}.tif"
            if not os.path.exists(f):
                for y in range(2026, 2018, -1):
                    try: urllib.request.urlretrieve(f"https://geobasis-rlp.de/data/{kind}/current/tif/{kind}_32_{e}_{n}_1_rp_{y}.tif", f + ".p"); os.rename(f + ".p", f); print("got", kind, e, n, flush=True); break
                    except Exception: pass
            if os.path.exists(f):
                with rasterio.open(f) as r: arr[(n - NA) * 1000:(n - NA + 1) * 1000, (e - EA) * 1000:(e - EA + 1) * 1000] = r.read(1)[::-1][:1000, :1000]
dg[dg < -100] = np.nan; do[do < -100] = np.nan; print("mosaic holes dgm %.2f%% dom %.2f%%" % (100 * np.isnan(dg).mean(), 100 * np.isnan(do).mean()))
bad = np.isnan(dg); idx = distance_transform_edt(bad, return_distances=False, return_indices=True); dg = dg[tuple(idx)]; do = np.where(np.isnan(do), dg, do); dg -= OFF[2]; do -= OFF[2]; X0, Y0 = EA * 1000 - OFF[0], NA * 1000 - OFF[1]
def hz(a, x, y): return map_coordinates(a, [np.asarray(y) - Y0 - .5, np.asarray(x) - X0 - .5], order=1, mode="nearest")
# ------------------------------------------------ track
T = dict(np.load(G + "/w_track_raw_ext.npz")); a = np.load(G + "/track.npz"); S = np.arange(3290, 4690.01, .25); I = lambda k: np.interp(S, T["S"], T[k]); x, y, tx, ty, hl, hr, zf, bank, crown = [I(k) for k in ("x", "y", "tx", "ty", "hl", "hr", "z_fine", "bank", "crown")]
m = S <= 4498; hl[m] = np.interp(S[m], a["s"], a["half_l"]); hr[m] = np.interp(S[m], a["s"], a["half_r"]); w = np.hypot(tx, ty); tx /= w; ty /= w
zr = lambda i, d: zf[i] + d * bank[i] + crown[i] * d * d
# ------------------------------------------------ laser ground in (s,d)
P = np.load(G + "/w_strip_pts_ext.npz")["A"]; q = np.load(G + "/w_pts_sd_ext.npz"); s, d = q["s"].astype(float), q["d"].astype(float); g = (P[:, 5] == 2) & (np.abs(d) < 33) & (s > 3280) & (s < 4700); s, d, z = s[g], d[g], P[g, 2].astype(float)
ds, dd = .5, .25; ns, nd = int(1420 / ds), int(66 / dd); k = ((s - 3280) / ds).astype(int) * nd + ((d + 33) / dd).astype(int); c = np.bincount(k, minlength=ns * nd).reshape(ns, nd).astype(float); v = np.bincount(k, weights=z, minlength=ns * nd).reshape(ns, nd)
def sm(sg): cc = gaussian_filter(c, sg); return gaussian_filter(v, sg) / np.maximum(cc, 1e-9), cc
f1, c1 = sm((.9, .9)); f2, c2 = sm((3, 3)); sc = 3280 + (np.arange(ns) + .5) * ds; dc = -33 + (np.arange(nd) + .5) * dd; XX = np.interp(sc, S, x)[:, None] - np.interp(sc, S, ty)[:, None] * dc; YY = np.interp(sc, S, y)[:, None] + np.interp(sc, S, tx)[:, None] * dc; base = hz(dg, XX, YY)
w1, w2 = np.clip(c1 / .35, 0, 1), np.clip(c2 / .1, 0, 1); gg = w1 * np.nan_to_num(f1) + (1 - w1) * (w2 * np.nan_to_num(f2) + (1 - w2) * base); print("laser ground vs DGM: median diff %.3f m" % np.median((gg - base)[c1 > .5]))
gsd = lambda s_, d_: map_coordinates(gg, [(np.asarray(s_) - 3280) / ds - .5, (np.asarray(d_) + 33) / dd - .5], order=1, mode="nearest")
# ------------------------------------------------ armco distance per row
L = np.load(G + "/w_lines.npz"); KT = cKDTree(np.c_[x, y]); aL, aR = np.full(len(S), np.nan), np.full(len(S), np.nan)
for n in ("A1", "A2", "A3", "A4", "A5"):
    p = L[n]; dist, i = KT.query(p[:, :2]); e = (p[:, 1] - y[i]) * tx[i] - (p[:, 0] - x[i]) * ty[i]; t = aR if n == "A5" else aL
    for ii, ee in zip(i, np.abs(e)): t[ii] = np.nanmin([t[ii], ee])
def fill(t): g = np.isfinite(t); return gaussian_filter1d(np.interp(S, S[g], t[g]), 3)
aL, aR = fill(aL), fill(aR)
# ------------------------------------------------ meshes in (s,d)
o = dict(S=S, x=x, y=y, tx=tx, ty=ty, hl=hl, hr=hr, zf=zf, bank=bank, crown=crown, aL=aL, aR=aR); AE, SW = .23, .72                      # asphalt edge beyond the line, edge-strip width
u = np.linspace(-1, 1, 27); D = np.where(u[None] < 0, u[None] * (hr[:, None] + AE), u[None] * (hl[:, None] + AE)); D = np.c_[-(hr + AE + .05), D, hl + AE + .05]; Z = zf[:, None] + D * bank[:, None] + crown[:, None] * D ** 2; Z[:, [0, -1]] -= .05; o["road"] = np.stack([x[:, None] - ty[:, None] * D, y[:, None] + tx[:, None] * D, Z], -1).astype(np.float32); o["road_d"] = D.astype(np.float32)
kin = [(k_, s0, s1) for k_, s0, s1 in zip(a["kerb_side"], a["kerb_s0"], a["kerb_s1"])]; kin = [k_ for k_ in kin if not (k_[0] == "L" and k_[1] > 4440)] + [("L", 4452, 4522), ("R", 4538, 4592)]; prof_o = np.array([0, .02, .17, .33, .5, .62, .70, .735]); pg = np.array([0, -.004, -.008, -.012, -.012, -.008, -.004, -.03]); pk = np.array([.002, .012, .024, .038, .051, .060, .056, -.01])
for sd_, half in (("L", hl), ("R", hr)):
    kf = np.zeros(len(S))
    for a_, s0, s1 in kin:
        if a_ == sd_: kf = np.maximum(kf, sstep(S, s0, s0 + .8) * (1 - sstep(S, s1 - .8, s1)))
    sg = 1 if sd_ == "L" else -1; e = half + AE; wk = (.70 + .30 * kf) * (1 - (.58 * sstep(S, 4061, 4066) * (1 - sstep(S, 4134, 4141)) if sd_ == "R" else 0)); po = prof_o[None] * wk[:, None]; dd_ = sg * (e[:, None] + po); ze = zf + sg * e * bank + crown * e * e; sl = bank * sg + 2 * crown * e; zz = ze[:, None] + sl[:, None] * po + pg * (1 - kf[:, None]) + pk * kf[:, None]
    o["edge" + sd_] = np.stack([x[:, None] - ty[:, None] * dd_, y[:, None] + tx[:, None] * dd_, zz], -1).astype(np.float32); o["edgek" + sd_] = kf.astype(np.float32)
    # verge + bank
    r = np.arange(0, len(S), 2); off = np.array([-.07, 0, .12, .25, .45, .7, 1, 1.35, 1.75, 2.2, 2.7, 3.2, 3.7, 4.2, 4.7, 5.2, 5.8, 6.4, 7, 7.7, 8.4, 9.2, 10, 11, 12, 13, 14.2, 15.4, 16.6, 18, 19.5, 21, 23, 25, 27]); SWk = SW * wk; d0 = e[r] + SWk[r]; o["d0" + sd_] = (e + SWk).astype(np.float32); o["edgeo" + sd_] = po.astype(np.float32); Dv = sg * (d0[:, None] + off); zin = (ze + sl * SWk - .012)[r]; zl = gsd(np.broadcast_to(S[r][:, None], Dv.shape), Dv); bl = sstep(off, 0, .9)[None]; Zv = (zin[:, None] + sl[r][:, None] * off * .5 - .07 * (off < 0)) * (1 - bl) + zl * bl
    xv, yv = x[r][:, None] - ty[r][:, None] * Dv, y[r][:, None] + tx[r][:, None] * Dv; arm = (aL if sg > 0 else aR)[r][:, None]; beyond = np.abs(Dv) - arm; Zv = Zv + (noise2(xv, yv, .55, 3, 3) - .5) * (.045 + .10 * sstep(beyond, .2, 1.5)) * sstep(off, .1, .6)[None]
    lit = np.clip(sstep(beyond, -.15, .9) + .30 * sstep(noise2(xv, yv, 2.3, 11), .52, .74), 0, 1); mud = np.clip(sstep(.30 - np.abs(beyond), 0, .3) * .9 + sstep(.22 - off, 0, .2)[None] * .75 * sstep(noise2(xv, yv, 1.1, 21), .35, .6) + .8 * sstep(noise2(xv, yv, 1.7, 31), .66, .80) * sstep(-beyond, .3, 1.), 0, 1); lat = np.clip((np.abs(Dv) - d0[:, None]) / np.maximum(arm - d0[:, None], .5), 0, 1.3); kr = kf[r][:, None]; mud = np.clip(mud + kr * .85 * (1 - sstep(off[None] + .5 * (noise2(xv, yv, 1.3, 61) - .5), .15, .75)) * (.35 + .9 * noise2(xv, yv, .8, 62)), 0, 1); o["vergel" + sd_] = lat.astype(np.float32); forest = sstep(beyond + 3 * (noise2(xv, yv, 6, 41) - .5), 4.5, 9)
    if sd_ == "R": o["vergezR0"] = Zv.astype(np.float32); o["verge_off"] = off.astype(np.float32); sr = S[r][:, None]; Zv = Zv - .15 * ((sr > 4067.4) & (sr < 4126.6) & (Dv < -4.42) & (Dv > -5.24))      # room for GRASS_RUTS
    sv = S[r][:, None]; road_in = ((sv > 3512) & (sv < 3545) if sg > 0 else np.zeros_like(sv, bool)); grav = np.zeros_like(xv)
    if sg > 0:                                                                          # gravel service roads through the barrier gaps, along their real line
        for (sA, dA, sB, dB, wd) in ((3541, 4.4, 3513, 15.5, 2.0), (4152, 4.4, 4128, 16, 2.4), (4357, 4.4, 4352, 18, 2.4)):
            ax, ay = sB - sA, dB - dA; tt = np.clip(((sv - sA) * ax + (Dv - dA) * ay) / (ax * ax + ay * ay), 0, 1.4); dist = np.hypot(sv - sA - tt * ax, Dv - dA - tt * ay); grav = np.maximum(grav, 1 - sstep(dist + 1.2 * (noise2(xv, yv, 1.5, 51) - .5), wd * .7, wd * 1.25))
    o["verge" + sd_] = np.stack([xv, yv, Zv], -1).astype(np.float32); o["vergem" + sd_] = np.stack([lit * (1 - grav), mud * (1 - grav), forest * (1 - grav), grav], -1).astype(np.float32); o["vergeb" + sd_] = beyond.astype(np.float32); o["verged" + sd_] = Dv.astype(np.float32)
# ------------------------------------------------ mid terrain 3 m grid, sunk under the corridor
chm = gaussian_filter(np.clip(do - dg, 0, 45), 2.0); dgs = gaussian_filter(dg, .8)
for nm, gx, gy in (("mid", np.arange(-480, 480.1, 3.), np.arange(-420, 780.1, 3.)), ("midb", np.arange(-1452, 1452.1, 12.), np.arange(-1500, 2100.1, 12.))):      # fine near the road, coarse beyond
    GX, GY = np.meshgrid(gx, gy); GZ = hz(dgs, GX, GY); dist, _ = KT.query(np.c_[GX.ravel(), GY.ravel()], distance_upper_bound=60); dist = np.where(np.isfinite(dist), dist, 60).reshape(GX.shape)
    if nm == "mid": GZ -= .9 * (1 - sstep(dist, 22, 30))
    else: GZ = np.where((GX > -462) & (GX < 462) & (GY > -402) & (GY < 762), GZ - 6., GZ - .15)
    o[nm] = np.stack([GX, GY, GZ], -1).astype(np.float32); o[nm + "_chm"] = hz(chm, GX, GY).astype(np.float32)
# ------------------------------------------------ Eifel skyline, Copernicus GLO-30
fs = []
for e in (6, 7):
    f = f"{G}/cop_N50_E{e:03d}.tif"
    if not os.path.exists(f): n = f"Copernicus_DSM_COG_10_N50_00_E{e:03d}_00_DEM"; urllib.request.urlretrieve(f"https://copernicus-dem-30m.s3.amazonaws.com/{n}/{n}.tif", f)
    fs.append(f)
Tr = Transformer.from_crs(25832, 4326, always_xy=True); hx, hy = np.arange(-15000, 15001, 60.), np.arange(-15000, 15001, 60.); HX, HY = np.meshgrid(hx, hy); lon, lat = Tr.transform(HX + OFF[0], HY + OFF[1]); HZ = np.full(HX.shape, np.nan)
for f in fs:
    with rasterio.open(f) as r: arr = r.read(1); cc, rr = (~r.transform) * (lon, lat); m = (cc >= 0) & (cc < r.width - 1) & (rr >= 0) & (rr < r.height - 1); HZ[m] = map_coordinates(arr, [rr[m] - .5, cc[m] - .5], order=1, mode="nearest")
HZ -= OFF[2]; inner = (np.abs(HX) < 1380) & (HY > -1430) & (HY < 2030); HZ = np.where(inner, HZ - 60, HZ); o["hill"] = np.stack([HX, HY, HZ], -1).astype(np.float32); print("skyline z", np.nanmin(HZ), np.nanmax(HZ), "nan", np.isnan(HZ).mean())
np.savez(G + "/w_mosaic.npz", dgm=dg, dom=do.astype(np.float32), X0=X0, Y0=Y0); np.savez(G + "/w_geo.npz", **o); print({k_: v_.shape for k_, v_ in o.items() if v_.ndim > 1})
