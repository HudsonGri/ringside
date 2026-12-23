"""Tracks the lead car's tyres leave on the road -> geo/w_tracks.npz.  Uses out/anim.npz (lead wheels +-1.225 m along, +-0.77 m across, slide yaw included) and the baked road maps.
One strip per side carries the front (265) and the rear (325) tyre, so the two never overlap as separate layers. Rows sit on the road mesh's own rows: the strip lies 1 mm above the triangles and its borders tuck into the road.
Per vertex: cf, cr = position across the front / rear tyre (-1..1 is the tread) | tf, tr = film time at which that tyre has passed | er = metres inside the asphalt edge
rf, rr = rubber | mf, mr = mud from the grass | lo = loaded side of the tread (+ = left) | pk = water the tyre still carries from the wet strips behind it"""
import numpy as np, os, cv2
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
R = os.path.expanduser("~/ring"); G = R + "/geo"; g = np.load(G + "/w_geo.npz"); S = g["S"]; I = lambda k, s: np.interp(s, S, g[k]); sst = lambda v, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((v - a) / (b - a), 0, 1))
an = np.load(R + "/out/anim.npz"); t = an["t"]; yw = an["lead_yaw"]; f = np.c_[-np.sin(yw), np.cos(yw)]; rt = np.c_[np.cos(yw), np.sin(yw)]; KT = cKDTree(np.c_[g["x"], g["y"]]); HF, HR = .1325, .1625
def sd(x, y): _, i = KT.query(np.c_[x, y]); return S[i] + (x - g["x"][i]) * g["tx"][i] + (y - g["y"][i]) * g["ty"][i], (y - g["y"][i]) * g["tx"][i] - (x - g["x"][i]) * g["ty"][i]
LT = dict(L=([3300, 3410, 3505, 3560, 3648, 3725, 3790, 3852, 3909, 3940, 3962, 3985, 4008, 4050, 4090, 4157, 4700], [1.5, 1.5, 1.75, 2.2, 2.4, 2.6, 2.5, 2.4, 1.9, 2.8, 3.5, 3.1, 2.9, 1.8, 1.0, .55, .50]), R=([3300, 3410, 3505, 3560, 3648, 3725, 3790, 3852, 3909, 3940, 3962, 3985, 4008, 4050, 4090, 4157, 4700], [1.5, 1.5, 1.7, 2.0, 2.2, 2.4, 2.3, 2.2, 1.7, 2.2, 2.6, 2.6, 2.8, 1.7, 1.0, .55, .50]))      # lightness of the swept band per side along the lap: the deep forest gets a third of the light of the open stretches, and the tracks must read in both
raw = {}
for k, al, la in (("FL", 1.225, -.77), ("FR", 1.225, .77), ("RL", -1.225, -.77), ("RR", -1.225, .77)):
    s_, d_ = sd(an["lead_x"] + f[:, 0] * al + rt[:, 0] * la, an["lead_y"] + f[:, 1] * al + rt[:, 1] * la); s_ = np.maximum.accumulate(s_ + np.arange(len(s_)) * 1e-7); v0 = (s_[40] - s_[0]) / (t[40] - t[0]); s0 = np.arange(s_[0] - 34, s_[0] - .2, .5)      # before the film starts it simply came down the same line
    raw[k] = (np.r_[s0, s_], np.r_[t[0] - (s_[0] - s0) / v0, t], np.r_[np.full(len(s0), d_[0]), d_])
lo_, hi_ = max(v[0][0] for v in raw.values()), min(v[0][-1] for v in raw.values()); ri = np.flatnonzero((S >= lo_) & (S <= hi_)); rows = S[ri]; P = {k: (np.interp(rows, v[0], v[1]), gaussian_filter1d(np.interp(rows, v[0], v[2]), 1.5)) for k, v in raw.items()}; print("rows", len(rows), "s %.1f-%.1f, film time %.2f to %.2f" % (rows[0], rows[-1], min(p[0].min() for p in P.values()), max(p[0].max() for p in P.values())))
# road wetness under a path, as the asphalt shader reads it
MAP = np.concatenate([cv2.imread(f"{R}/assets/world/baked/road_data.{n}.png", -1)[..., 1] for n in range(1001, 1011)], 1).astype(np.float32) / 255
def wetc(s, d): i = ((s - 3290) / 140 * 8192).astype(int).clip(0, MAP.shape[1] - 1); j = ((4.6 - d) / 9.2 * 576).astype(int).clip(0, 575); return sst(np.mean([MAP[(j + q).clip(0, 575), i] for q in (-5, 0, 5)], 0), .14, .94)
L = lambda k, tt: np.interp(tt, t, an["lead_" + k]); Dr, Zr = g["road_d"], g["road"][..., 2]; NC = 19; o = {}; cu = np.linspace(0, 1, NC)
def section(i):      # the real cross-section of kerb + asphalt + kerb at row i
    e = {sd_: g["edge" + sd_][i, :7, 2] for sd_ in "LR"}; dL, dR = g["hl"][i] + .23 + g["edgeoL"][i, :7], -(g["hr"][i] + .23 + g["edgeoR"][i, :7]); return np.r_[dR[::-1], Dr[i, 2:-2], dL], np.r_[e["R"][::-1], Zr[i, 2:-2], e["L"]]
pulse = lambda tt, a, b: sst(tt, a, a + .015) * (1 - sst(tt, b - .05, b))
for sd_, sg in (("L", 1.), ("R", -1.)):
    (tf, df), (tr, dr) = P["F" + sd_], P["R" + sd_]; sl = np.radians(1) * 0 + L("slide_yaw", tr); hr_ = HR * np.cos(sl) + .075 * np.abs(np.sin(sl)); a = np.minimum(df - 1.5 * HF, dr - 1.5 * hr_); b = np.maximum(df + 1.5 * HF, dr + 1.5 * hr_); D = a[:, None] + (b - a)[:, None] * cu[None]; Z = np.empty_like(D); edge = (I("hl", rows) if sg > 0 else I("hr", rows)) + .23
    for n, i in enumerate(ri):
        dd, zz = section(i); z = np.interp(D[n], dd, zz); off = np.abs(D[n]) > edge[n] - .02; zk = np.maximum(np.maximum(np.interp(D[n] - .02, dd, zz), np.interp(D[n] + .02, dd, zz)), z); Z[n] = np.where(off, zk + .003, z + .0010)
    X, Y = I("x", rows)[:, None] - I("ty", rows)[:, None] * D, I("y", rows)[:, None] + I("tx", rows)[:, None] * D; Q = np.stack([X, Y, Z], -1); nn = np.cross(np.gradient(Q, axis=1), np.gradient(Q, axis=0)); nn *= np.sign(nn[..., 2:]); nn /= np.linalg.norm(nn, axis=-1, keepdims=True); o[sd_ + "_n"] = nn.reshape(-1, 3).astype(np.float32)
    for c_ in (0, -1): Z[:, c_] -= np.where(np.abs(D[:, c_]) < edge - .02, .0018, 0.)      # borders dip under the road: no gap to look into, and the normals stay the road's
    full = lambda v: np.broadcast_to(v[:, None], D.shape)
    # rubber: the sliding rear tyres, denser where the load is, and short marks where the braking bites (an ABS pulse or two, fronts first)
    ay = L("ay", tr); load = np.clip(.5 - sg * .30 * ay, .15, .95); rr = sst(tr, 10.95, 11.08) * (1 - sst(tr, 12.30, 12.44)) * sst(np.abs(np.degrees(L("slide_yaw", tr))), .8, 3.6) * np.clip(.42 + .95 * load, 0, 1) * .55; lf = np.clip(.5 - sg * .30 * L("ay", tf), .15, .95) + .35; rf = np.zeros(len(rows))
    # no braking marks any more: on a wet or damp road the tyres leave light bands, not dark ones. They were at 8.84, 9.09, 12.24, 12.50 and 14.93 s
    for a0, a1, q in (): h = .012 * sg; rf = np.maximum(rf, .80 * q * lf * pulse(tf, a0 + h, a1 + h)); rr = np.maximum(rr, .50 * q * (load + .3) * pulse(tr, a0 + .03 + h, a1 - .03 + h))
    # mud: only the right-hand tyres, from the last metre of turf on
    turf = (I("d0L", rows) if sg > 0 else I("d0R", rows)) - .015; mu = []
    for tt, d_ in ((tf, df), (tr, dr)): w = np.flatnonzero((np.abs(d_) > turf) & (tt > 11) & (tt < 12.2)); s0 = rows[w[-1]] if len(w) and sg < 0 else None; mu.append(np.zeros(len(rows)) if s0 is None else np.where((rows > s0 - .2) & (tt > 11), np.clip(1 - (rows - s0) / 62., 0, 1) ** 1.3, 0.)); print(sd_, "leaves the turf at s", s0)
    wc = wetc(rows, dr); pk = np.zeros(len(rows)); q = np.exp(-.25 / 16.); pk[0] = wc[0]
    for i in range(1, len(rows)): pk[i] = q * pk[i - 1] + (1 - q) * wc[i]
    i, j = np.meshgrid(np.arange(len(rows) - 1), np.arange(NC - 1), indexing="ij"); u = (i * NC + j).ravel(); F = np.c_[u, u + NC, u + NC + 1, u + 1]; out = np.abs(D) > turf[:, None] + .05; F = F[~out.ravel()[F].all(1)]
    o.update({sd_ + "_v": np.stack([X, Y, Z], -1).reshape(-1, 3).astype(np.float32), sd_ + "_f": F.astype(np.int32), sd_ + "_uv": np.stack([full((rows - 3290) / 140), (D + 4.6) / 9.2], -1).reshape(-1, 2).astype(np.float32)})
    for nm, v in (("cf", (D - df[:, None]) / HF), ("cr", (D - dr[:, None]) / hr_[:, None]), ("tf", full(tf)), ("tr", full(tr)), ("er", edge[:, None] - np.abs(D)), ("rf", full(rf)), ("rr", full(rr)), ("mf", full(mu[0])), ("mr", full(mu[1])), ("lo", full(np.clip(-ay * .8, -1, 1))), ("pk", full(pk)), ("lt", full(np.interp(rows, *LT[sd_])))): o[f"{sd_}_{nm}"] = np.asarray(v, np.float32).ravel()
    print(sd_, "verts", D.size, "faces", len(F), "| wetness under the tyre: mean %.2f, share above .5: %.0f%% | rubber rows rear %d front %d | mud rows %d | tyres apart by up to %.2f m" % (wc.mean(), 100 * (wc > .5).mean(), (rr > .1).sum(), (rf > .1).sum(), (mu[1] > 0).sum(), np.abs(df - dr).max()))
np.savez(G + "/w_tracks.npz", **o); print("tracks saved")
