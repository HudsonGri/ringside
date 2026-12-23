"""Barriers, fences, forest, ground cover and object anchors -> geo/w_scatter.npz. World frame.
Sun gaps: every tree throws its shadow on one short interval of the car's path, so opening the forest for the sun is a 1-D selection along s."""
import numpy as np, os
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates, maximum_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Ro
G = os.path.expanduser("~/ring/geo"); g = np.load(G + "/w_geo.npz"); L = np.load(G + "/w_lines.npz"); M = np.load(G + "/w_mosaic.npz"); dg, do, X0, Y0 = M["dgm"], M["dom"], float(M["X0"]), float(M["Y0"]); rng = np.random.default_rng(11); o = {}
S, x, y, tx, ty = [g[k] for k in ("S", "x", "y", "tx", "ty")]; KT = cKDTree(np.c_[x, y])
def bil(a, u, v): return map_coordinates(a, [u, v], order=1, mode="nearest")
# ground height: fine corridor mesh where it exists, DGM outside
Kv = {}
for sd in "LR": V = g["verge" + sd].reshape(-1, 3).astype(float); Kv[sd] = (cKDTree(V[:, :2]), V[:, 2])
def ground(px, py):
    z = bil(dg, np.asarray(py) - Y0 - .5, np.asarray(px) - X0 - .5).astype(float); q = np.c_[px, py]
    for sd in "LR": dd, i = Kv[sd][0].query(q, k=4, distance_upper_bound=1.2); m = np.isfinite(dd[:, 0]); w = 1 / np.maximum(np.where(np.isfinite(dd), dd, 1e9), .02) ** 2; zz = Kv[sd][1][np.minimum(i, len(Kv[sd][1]) - 1)]; z[m] = ((w * zz).sum(1) / w.sum(1))[m]
    return z
def normal(px, py, e=.6): zx = (ground(px + e, py) - ground(px - e, py)) / (2 * e); zy = (ground(px, py + e) - ground(px, py - e)) / (2 * e); n = np.c_[-zx, -zy, np.ones_like(zx)]; return n / np.linalg.norm(n, axis=1, keepdims=True)
def euler(n, az, tilt=1.):          # z axis -> n (partially), spin az
    n = n * [tilt, tilt, 1]; n /= np.linalg.norm(n, axis=1, keepdims=True); ax = np.cross(np.array([[0, 0, 1.]]), n); s_ = np.linalg.norm(ax, axis=1, keepdims=True); an = np.arctan2(s_[:, 0], n[:, 2]); ax = np.where(s_ > 1e-6, ax / np.maximum(s_, 1e-9), [[1, 0, 0]]); return (Ro.from_rotvec(ax * an[:, None]) * Ro.from_euler("z", np.asarray(az)[:, None])).as_euler("xyz").astype(np.float32)
def sd_of(px, py): _, i = KT.query(np.c_[px, py]); return S[i], (py - y[i]) * tx[i] - (px - x[i]) * ty[i], i
def put(name, P, rot, scl, idx): o[name + "_p"] = np.asarray(P, np.float32); o[name + "_r"] = np.asarray(rot, np.float32); o[name + "_s"] = np.asarray(scl, np.float32); o[name + "_i"] = np.asarray(idx, np.int32); print(name, len(P), flush=True)
def xy_of(s, d): I = lambda k: np.interp(s, S, g[k]); return I("x") - I("ty") * d, I("y") + I("tx") * d
def roadz(s, d): I = lambda k: np.interp(s, S, g[k]); return I("zf") + d * I("bank") + I("crown") * d * d
def sst(v, a, b): t = np.clip((v - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
rn = np.random.default_rng(9).random((300, 300)); ns = lambda X, Y, sc, k=0: bil(rn, (Y / sc + 77 + 13 * k) % 298, (X / sc + 91 + 7 * k) % 298)
def noise1(s, lam, seed): u = np.asarray(s) / lam + 50; r = np.random.default_rng(seed).random(4000); i = np.floor(u).astype(int) % 3999; f = u - np.floor(u); f = f * f * (3 - 2 * f); return r[i] * (1 - f) + r[i + 1] * f
# ================================================= the car's path as the sun sees it
AZ, TE = np.radians(-48.), np.tan(np.radians(17.)); Hs = np.array([np.cos(AZ), np.sin(AZ)]); Hp = np.array([-Hs[1], Hs[0]]); an = np.load(os.path.expanduser("~/ring/out/anim.npz")); cs = np.arange(3345., 4349., .5); ca, cb, cz = [np.interp(cs, an["ego_s"], an["ego_" + k]) for k in "xyz"]; cz = cz + 1.05; Cc, Ac = ca * Hp[0] + cb * Hp[1], ca * Hs[0] + cb * Hs[1]; assert (np.diff(Cc) > 0).all()
WIN = [(3370, 3450), (3560, 3630), (3735, 3790), (3890, 3950), (4085, 4180), (4225, 4349)]; SHADE = (3998, 4072)
def ray(X, Y): C = X * Hp[0] + Y * Hp[1]; s0 = np.interp(C, Cc, cs, left=np.nan, right=np.nan); al = X * Hs[0] + Y * Hs[1] - np.interp(s0, cs, Ac); return s0, al, np.interp(s0, cs, cz) + al * TE      # path position shaded, distance toward the sun, height of the sun ray there
def inwin(s0, m=3.): r = np.zeros(len(s0), bool); [np.logical_or(r, (s0 > a - m) & (s0 < b + m), out=r) for a, b in WIN]; return r
lit1 = lambda s0: noise1(np.nan_to_num(s0), 13., 5) > .37          # outside the windows light comes in groups, ~0.3 s apart at speed
# ================================================= ARMCO: three W-beams, 4 m pitch, overlapped splices
zq = np.concatenate([[-.158, -.156], np.linspace(-.150, .150, 25), [.156, .158]]); az_ = np.abs(zq); prof = np.c_[.083 * sst(az_, .012, .078) - .070 * sst(az_, .112, .156) - 6. * np.clip(az_ - .097, -.02, .02) ** 2, zq]; rails = (.268, .608, .948); V, F, At, Pt, base = [], [], [], [], 0; post, bolt, wash, refl = [], [], [], []; LN = {k: L[k].astype(float) for k in L.files if k[0] in "AF" and L[k].ndim == 2}
us_, ud_ = np.array([(4142, 27.), (4152, 24.6), (4160, 22.4), (4173, 18.), (4185, 13.7), (4196.5, 8.8)]).T; ut = np.linspace(0, 1, 60); uk = np.linspace(0, 1, 6); LN["U1"] = np.c_[xy_of(np.interp(ut, uk, us_), np.interp(ut, uk, ud_))]
for n in ("A1", "A2", "A3", "A4", "A5", "U1"):
    p = LN[n]; q = np.r_[0, np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))]; zg = gaussian_filter1d(ground(p[:, 0], p[:, 1]), 5); nb = int(q[-1] // 4); jo = rng.normal(size=(nb + 1, 3, 2)) * [.007, .006]; jo += gaussian_filter1d(rng.normal(size=(nb + 1, 1, 2)), 2, axis=0) * [.03, .022]; age = np.clip(gaussian_filter1d(rng.normal(size=nb), 2.5) * 1.1 + .5, 0, 1)
    at = lambda t: (np.interp(t, q, p[:, 0]), np.interp(t, q, p[:, 1]), np.interp(t, q, zg))
    def frame(t): a, b, c = at(t); a2, b2, _ = at(t + .6); a1, b1, _ = at(t - .6); d = np.stack([a2 - a1, b2 - b1], -1); d /= np.linalg.norm(d, axis=-1, keepdims=True); nn = np.stack([-d[..., 1], d[..., 0]], -1); _, i = KT.query(np.c_[np.ravel(a), np.ravel(b)]); sgn = np.sign(np.mean((x[i] - np.ravel(a)) * nn.reshape(-1, 2)[:, 0] + (y[i] - np.ravel(b)) * nn.reshape(-1, 2)[:, 1])); return a, b, c, d, nn * sgn
    for k in range(nb):
        for r, hz_ in enumerate(rails):
            t = k * 4 + np.linspace(0, 4.32, 9); t = np.minimum(t, q[-1]); a, b, c, d, nn = frame(t); f = np.clip((t - 4 * k) / 4, 0, 1)[:, None]; off = jo[k, r] * (1 - f) + jo[k + 1, r] * f; f2 = (t - 4 * k) / 4.32; dep = off[:, 0] + .0035 * (f2 < .5) ; dent = 0; sq = np.ones(len(t))
            if rng.random() < .05: c0 = rng.uniform(.3, .7); g_ = np.exp(-.5 * ((f2 - c0) / rng.uniform(.16, .28)) ** 2); dent = -rng.uniform(.010, .034) * g_; sq = 1 - rng.uniform(.05, .22) * g_
            PX = prof[None, :, 0] * sq[:, None] + (dep + dent)[:, None]; PZ = prof[None, :, 1] + hz_ + off[:, 1][:, None]; v = np.stack([a[:, None] + nn[:, 0][:, None] * PX, b[:, None] + nn[:, 1][:, None] * PX, c[:, None] + PZ], -1); m_, k_ = v.shape[:2]; V.append(v.reshape(-1, 3)); i, j = np.meshgrid(np.arange(m_ - 1), np.arange(k_ - 1), indexing="ij"); u = (base + i * k_ + j).ravel(); F.append(np.c_[u, u + 1, u + k_ + 1, u + k_]); base += m_ * k_
            At.append(np.c_[np.repeat(t + 100 * r, k_), np.tile(prof[:, 1], m_), np.full(m_ * k_, rng.random()), np.full(m_ * k_, np.clip(age[k] + rng.normal() * .16, 0, 1))]); pt = np.zeros(m_)      # rail ends painted as seen on the real track: white with yellow tip, and orange
            if n == "A1": pt = np.where(t > q[-1] - .95, 2., np.where(t > q[-1] - 6.2, 1., 0.))
            if n == "A2": pt = np.where(t > q[-1] - 1.5, 3., 0.)
            Pt.append(np.repeat(pt, k_)); a, b, c, d, nn = frame(np.array([k * 4 + .16])); yaw = np.arctan2(nn[0, 1], nn[0, 0]); oo = jo[k, r]
            for du, dz, dp in [(e, zz, pp) for e in (-.11, .11) for zz, pp in ((-.056, .050), (-.030, .012), (.030, .012), (.056, .050))]: bolt.append((a[0] + d[0, 0] * du + nn[0, 0] * (dp + oo[0] + .004), b[0] + d[0, 1] * du + nn[0, 1] * (dp + oo[0] + .004), c[0] + hz_ + dz + oo[1], yaw))
            for tt in (k * 4 + .16, k * 4 + 2.16): a, b, c, d, nn = frame(np.array([tt])); wash.append((a[0] + nn[0, 0] * (oo[0] + .005), b[0] + nn[0, 1] * (oo[0] + .005), c[0] + hz_ + oo[1], np.arctan2(nn[0, 1], nn[0, 0])))
        if k % 3 == 1 and n != "U1" and rng.random() < .93: a, b, c, d, nn = frame(np.array([k * 4 + 1.1])); oo = jo[k, 2]; refl.append((a[0] + nn[0, 0] * (oo[0] + .012), b[0] + nn[0, 1] * (oo[0] + .012), c[0] + rails[2] + oo[1], np.arctan2(nn[0, 1], nn[0, 0])))
    for t in np.arange(.16, q[-1], 2.0): a, b, c, d, nn = frame(np.array([t])); post.append((a[0] - nn[0, 0] * .035, b[0] - nn[0, 1] * .035, c[0], np.arctan2(nn[0, 1], nn[0, 0])))
o["arm_v"], o["arm_f"], o["arm_a"], o["arm_p"] = np.concatenate(V).astype(np.float32), np.concatenate(F).astype(np.int32), np.concatenate(At).astype(np.float32), np.concatenate(Pt).astype(np.float32); print("armco verts", len(o["arm_v"]), "beams", len(V))
for nm, l, jit in (("post", post, .022), ("bolt", bolt, 0), ("washer", wash, 0), ("refl", refl, .02)): l = np.array(l); r = np.zeros((len(l), 3)); r[:, 2] = l[:, 3]; r[:, :2] = rng.normal(size=(len(l), 2)) * jit; put(nm, l[:, :3], r, np.ones((len(l), 3)), np.zeros(len(l)))
# ================================================= FENCES: x0 y0 z0 x1 y1 z1 H ends(1 start,2 end) crank(m toward road) tox toy
FP = []; LN["FH"] = np.c_[xy_of(np.interp(np.linspace(0, 1, 7), np.linspace(0, 1, 5), (3411, 3414.5, 3418, 3422, 3426.3)), np.interp(np.linspace(0, 1, 7), np.linspace(0, 1, 5), (-9.5, -8.9, -8.45, -8.2, -8.35)))]
for n in ("F1", "F2", "F3", "F4", "F5", "F6", "FH"):
    p = LN[n]; q = np.r_[0, np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))]; H = {"F2": 3.15, "FH": 4.0}.get(n) or float(L[n + "_top"]); k = max(1, int(round(q[-1] / 2.5))); t = np.linspace(0, q[-1], k + 1); rf_ = np.random.default_rng(580 + len(FP))
    if q[-1] > 9:      # bays as they were really set and repaired: 2 to 3.4 m, now and then a short one
        gp = [rf_.uniform(1.15, 1.7) if rf_.random() < .09 else rf_.uniform(2.0, 3.4) for _ in range(int(q[-1] / 2) + 4)]; t = np.r_[0, np.cumsum(gp)]; k = int(np.argmin(np.abs(t - q[-1]))); t = t[:k + 1] * q[-1] / t[k]
    X, Y = np.interp(t, q, p[:, 0]), np.interp(t, q, p[:, 1]); Z = gaussian_filter1d(ground(X, Y), 1.0, mode="nearest") if k > 4 else ground(X, Y); _, i_ = KT.query(np.c_[X, Y]); to = np.c_[x[i_] - X, y[i_] - Y]; to /= np.linalg.norm(to, axis=1, keepdims=True)
    m_ = k + 1; cr0 = .42 if n in ("F1", "F6") else 0.; sg_ = np.where(rf_.random(m_) < .16, rf_.uniform(.05, .15, m_), .022); le_ = rf_.normal(size=(m_, 2)); le_ = le_ / np.maximum(np.hypot(*le_.T), .3)[:, None] * sg_[:, None] * rf_.uniform(.4, 1.1, m_)[:, None]; cr_ = cr0 * np.where(rf_.random(m_) < .07, rf_.uniform(.05, .45, m_), rf_.uniform(.82, 1.12, m_)); H_ = H + rf_.normal(size=m_) * .035; kd_ = rf_.choice([0, 0, 0, 0, 1, 1, 2, 3], m_); sp_ = S[i_]      # lean at the top, crank, height, kind (0 old zinc, 1 rusty, 2 old green paint, 3 thicker tension post)
    ov_ = np.clip((noise1(sp_ + 400 * (n == "F6"), 15., 61) - .60) * 4.2, 0, 1) * (.55 + .45 * noise1(sp_, 3.1, 62)) * (1. if cr0 else .25); ov_ = np.where((n == "F6") & (sp_ > 4299) & (sp_ < 4346), 0., ov_)      # overgrown stretches, not over the banners
    for i in range(k): FP.append((X[i], Y[i], Z[i], X[i + 1], Y[i + 1], Z[i + 1], H, (1 if i == 0 else 0) + (2 if i == k - 1 else 0), cr0, *to[i], *le_[i], *le_[i + 1], cr_[i], cr_[i + 1], H_[i], H_[i + 1], kd_[i], kd_[i + 1], ov_[i], ov_[i + 1]))
o["fence_panels"] = np.array(FP); print("fence panels", len(FP))
# ================================================= TREES
t = dict(np.load(G + "/w_trees.npz")); px, py, h, sp = t["x"], t["y"], t["h"].astype(float), t["sp"]; m = (sp < 2) | (h > 1.4); px, py, h, sp = px[m], py[m], h[m], sp[m]
chm = np.clip(do - dg, 0, 45); sm = gaussian_filter(chm, 1.0); pk = (sm == maximum_filter(sm, 5)) & (sm > 5); jj, ii = np.nonzero(pk); fx, fy = ii + X0 + .5, jj + Y0 + .5; ins = (fx > -500) & (fx < 500) & (fy > -800) & (fy < 1200); far = ~ins & (np.hypot(fx - 100, fy - 200) < 1500); fx, fy, fh = fx[far], fy[far], chm[jj, ii][far].astype(float)
lowf = gaussian_filter(np.random.default_rng(3).normal(size=(80, 80)), 2.2); lowf /= lowf.std(); cls = bil(lowf, (fy - Y0) / 50, (fx - X0) / 50); fs = np.where(cls + np.random.default_rng(4).normal(size=len(fx)) * .35 > .15, 1, 0); print("far trees", len(fx)); px, py, h, sp = np.r_[px, fx], np.r_[py, fy], np.r_[h, fh], np.r_[sp, fs]
s_, d_, i_ = sd_of(px, py); arm = np.where(d_ > 0, g["aL"][i_], g["aR"][i_]); dist = np.hypot(px - x[i_], py - y[i_]); ok = ((dist > arm + 1.6) | (dist > 40)) & ~((sp == 1) & (s_ > 3641) & (s_ < 3712) & (d_ > 7) & (d_ < 17.5)) & ~((np.abs(s_ - 3428.7) < 5) & (np.abs(d_ + 11.4) < 5)); px, py, h, sp, s_, d_, dist, arm = [a[ok] for a in (px, py, h, sp, s_, d_, dist, arm)]; cq = cKDTree(np.c_[px, py][sp == 0]); nc0 = np.array([len(v) for v in cq.query_ball_point(np.c_[px, py], 9.)]); kp = ~((sp == 1) & (dist - arm < 14) & (d_ > 0) & (nc0 >= 3) & (h < 21) & (np.random.default_rng(31).random(len(px)) < .75)); px, py, h, sp, s_, d_, dist, arm = [a[kp] for a in (px, py, h, sp, s_, d_, dist, arm)]
KA = cKDTree(np.c_[px, py]); rowd = dist - arm; front = np.zeros(len(px), bool)
for i in np.flatnonzero((dist < 40)): nb_ = KA.query_ball_point((px[i], py[i]), 4.6); front[i] = np.sum((dist[nb_] < dist[i] - 1.2) & (h[nb_] > .5 * h[i])) == 0
ed = (sp == 1) & (rowd < 14) & (rowd > 0) & (h > 9); ex, ey, eh = [], [], []      # broadleaf edge: laser peaks merge stems, so each front tree gets companions
for i in np.flatnonzero(ed):
    for _ in range(rng.integers(1, 4)):
        a_ = rng.uniform(0, 6.283); r_ = rng.uniform(2.6, 6.0); X_, Y_ = px[i] + r_ * np.cos(a_), py[i] + r_ * np.sin(a_); S_, D_, I_ = sd_of(np.array([X_]), np.array([Y_])); ar_ = (g["aL"] if D_[0] > 0 else g["aR"])[I_[0]]
        if abs(D_[0]) - ar_ > 2.4 and not (3638 < S_[0] < 3715 and 7 < D_[0] < 18): ex.append(X_); ey.append(Y_); eh.append(h[i] * rng.uniform(.55, .95))
px, py, h, sp = np.r_[px, ex], np.r_[py, ey], np.r_[h, eh], np.r_[sp, np.ones(len(ex), int)]; s_, d_, i_ = sd_of(px, py); arm = np.where(d_ > 0, g["aL"][i_], g["aR"][i_]); dist = np.hypot(px - x[i_], py - y[i_]); rowd = dist - arm; pz = ground(px, py); front = np.r_[front, np.zeros(len(ex), bool)]; near = (rowd < 17) & (dist < 45)
SE, SP, CT, BW, BT, BE, YO, BP, LA = range(9); con = sp == 0; cat = np.where(con, np.where(h >= 23.5, CT, np.where(front & (dist < 40), SE, SP)), np.where(near & (h >= 14), BW, np.where(h >= 25, BT, np.where(h >= 13, BE, YO))))
# ---- open the forest for the sun
R2 = np.random.default_rng(202); u1 = R2.random(len(px)); s0, al, zr = ray(px, py); hr = (zr - pz) / h; cand = np.isfinite(s0) & (al > 1.5) & (al < 175) & (hr < 1.02); W_, S_h = inwin(np.nan_to_num(s0)), (s0 > SHADE[0]) & (s0 < SHADE[1]); lit = lit1(s0) & ~S_h & ~W_; kill = np.zeros(len(px), bool); kill |= cand & con & W_; kill |= cand & con & lit
br_ = cand & ~con; tall = h >= 18; hp = br_ & (hr < .46) & tall; cat[hp & (W_ | lit)] = BP; kill |= br_ & W_ & ~hp & (u1 < .90); kill |= br_ & lit & ~hp & (u1 < .62); kill |= br_ & ~W_ & ~lit & ~S_h & ~hp & (u1 < .34)
ix = np.flatnonzero((cat == BP) & ~kill & (al < 45)); od = ix[np.argsort(u1[ix])]; KP = cKDTree(np.c_[px, py][od]); ali = np.ones(len(od), bool)          # thinned stand: at least 4.2 m between the boles nearest the road
for j in range(len(od)):
    if ali[j]: nb_ = [b_ for b_ in KP.query_ball_point((px[od[j]], py[od[j]]), 4.2) if b_ > j]; ali[nb_] = False
kill[od[~ali]] = True; cutx, cuty, cutd = px[kill], py[kill], dist[kill]; ad = kill & con & (al < 36) & (rowd > 3.2) & (u1 < .20); nh = R2.uniform(27, 33, len(px)); ad &= (zr - pz) / nh < .45; print("sun gaps: removed", kill.sum(), "conifers", (kill & con).sum(), "| poles", ((cat == BP) & ~kill).sum(), "+", ad.sum(), "| candidates", cand.sum())
keep = ~kill; px, py, pz, h, cat, s_, d_, dist, arm = [np.r_[a[keep], b[ad]] for a, b in ((px, px), (py, py), (pz, pz), (h, nh), (cat, np.full(len(cat), BP)), (s_, s_), (d_, d_), (dist, dist), (arm, arm))]; rowd = dist - arm
lz = (cat == CT) | (cat == SP); lar = lz & (h > 17) & (ns(px, py, 55., 3) > .66) & (R2.random(len(px)) < .55) & ~((s_ > 3560) & (s_ < 3900) & (d_ > 0) & (dist < 60)); cat[lar] = LA
def emit(name, m, Hb, lo=.6, hi=1.6, wj=.1):
    n = m.sum(); idx = rng.integers(0, len(Hb), n); sc = np.clip(h[m] / np.array(Hb)[idx], lo, hi); w_ = sc * rng.uniform(1 - wj, 1 + wj, n); r = np.zeros((n, 3)); r[:, 2] = rng.uniform(0, 6.283, n); r[:, :2] = rng.normal(size=(n, 2)) * .025; put(name, np.c_[px[m], py[m], pz[m] - .05], r, np.c_[w_, w_, sc], idx)
emit("SPRUCE_EDGE", cat == SE, (18.0, 17.0, 19.0), .5, 1.5, .08); emit("BEECH_WALL", cat == BW, (28.5, 25.5, 30.5, 22.5), .5, 1.35); emit("SPRUCE", cat == SP, (18.8, 17.7, 19.7, 16.8)); emit("CONIF_TALL", cat == CT, (32.7, 34.7, 29.7)); emit("BEECH_TALL", cat == BT, (33.8, 36.4, 32.5)); emit("BEECH_EDGE", cat == BE, (22.0, 19.0, 26.4, 17.5)); emit("YOUNG", cat == YO, (11.7, 9.9, 14.2, 8.1), .35, 1.5); emit("BEECH_POLE", cat == BP, (32.4, 28.5, 34.3, 27.7), .6, 1.25, .06); emit("LARCH", cat == LA, (26.7, 22.8, 29.8), .6, 1.3)
md = np.hypot(o["BEECH_POLE_p"][:, 0] - x[KT.query(o["BEECH_POLE_p"][:, :2])[1]], o["BEECH_POLE_p"][:, 1] - y[KT.query(o["BEECH_POLE_p"][:, :2])[1]]); iv = (md < 30) & (R2.random(len(md)) < .34); put("IVY", *[o["BEECH_POLE_" + k][iv] for k in "prsi"])
# ---- what felling leaves behind
m = (cutd < 75) & (R2.random(len(cutx)) < .75); n = m.sum(); r = np.zeros((n, 3)); r[:, 2] = R2.uniform(0, 6.283, n); sc = R2.uniform(.7, 1.5, n); put("STUMP", np.c_[cutx[m], cuty[m], ground(cutx[m], cuty[m]) - .04], r, np.c_[sc, sc, sc * R2.uniform(.7, 1.2, n)], R2.integers(0, 4, n)); CR = np.histogram2d(cuty, cutx, bins=[np.arange(-1500, 2100.1, 3.), np.arange(-1450, 1450.1, 3.)])[0]; CR = np.clip(gaussian_filter(CR, 2.0) * 9., 0, 1); cutv = lambda X, Y: bil(CR, (np.asarray(Y) + 1500) / 3 - .5, (np.asarray(X) + 1450) / 3 - .5)
for k in ("mid", "midb"): o[k + "_cut"] = cutv(g[k][..., 0].ravel(), g[k][..., 1].ravel()).reshape(g[k].shape[:2]).astype(np.float32)
# ---- limbs over the rail where the laser found branches there
st = np.load(G + "/w_standing.npz"); sa_, da_, ha_ = st["s"], st["d"], st["h"]; ar_ = np.where(da_ > 0, np.interp(sa_, S, g["aL"]), np.interp(sa_, S, g["aR"])); ov = (np.abs(da_) < ar_ - .3) & (ha_ > 2.5); TR = []
for sg in (1, -1):
    c_, e_ = np.histogram(sa_[ov & (np.sign(da_) == sg)], bins=np.arange(3290, 4501, 10)); TR += [(a_ + R2.uniform(1, 9), sg, min(4, int(np.ceil(v_ / 150)))) for v_, a_ in zip(c_, e_) if v_ > 25]
TR += [(v_, 1, 2) for v_ in np.r_[R2.uniform(3560, 3626, 3), R2.uniform(3750, 3990, 6)]] + [(v_, -1, 2) for v_ in R2.uniform(3300, 4060, 6)]; ls_, lg, ln_ = np.array(TR, float).T; a_ = np.where(lg > 0, np.interp(ls_, S, g["aL"]), np.interp(ls_, S, g["aR"])); X_, Y_ = xy_of(ls_, lg * (a_ + R2.uniform(1.9, 3.8, len(ls_)))); Z_ = ground(X_, Y_); m = len(ls_); put("LIMBTREE", np.c_[X_, Y_, Z_ - .05], np.c_[np.zeros((m, 2)), R2.uniform(0, 6.28, m)], np.repeat(R2.uniform(.48, .74, m)[:, None], 3, 1), R2.integers(0, 4, m))
k = np.repeat(np.arange(m), ln_.astype(int)); n = len(k); tw = np.arctan2(np.interp(ls_, S, ty), np.interp(ls_, S, tx))[k] - lg[k] * np.pi / 2 + R2.normal(size=n) * .6; sc = R2.uniform(.8, 1.2, n); put("LIMB", np.c_[X_[k] - .4 * np.cos(tw), Y_[k] - .4 * np.sin(tw), Z_[k] + R2.uniform(4.0, 8.8, n)], np.c_[np.zeros(n), R2.normal(size=n) * .10, tw], np.c_[sc, sc, sc], R2.integers(0, 3, n)); print("limbs over the rail", n, "on", m, "trunks")
# understory from mid-height laser returns
A = np.load(G + "/w_strip_pts_ext.npz")["A"]; qd = np.load(G + "/w_pts_sd_ext.npz"); ss, dd = qd["s"].astype(float), qd["d"].astype(float); hh = A[:, 2] - bil(dg, A[:, 1] - Y0 - .5, A[:, 0] - X0 - .5); mm = (hh > .8) & (hh < 8) & (A[:, 5] != 2) & (np.abs(dd) < 32) & (ss > 3290) & (ss < 4690); mt = (np.abs(dd) < 32) & (ss > 3290) & (ss < 4690)
def hist(m): return gaussian_filter(np.histogram2d(ss[m], dd[m], bins=[np.arange(3290, 4691, 2.), np.arange(-32, 32.1, 2.)])[0], .8)
den = hist(mm) / np.maximum(hist(mt), 1.); N = 60000; us, ud = rng.uniform(3292, 4688, N), rng.uniform(-31, 31, N); lam = bil(den, (us - 3290) / 2 - .5, (ud + 32) / 2 - .5); I = lambda k: np.interp(us, S, g[k]); ux, uy = I("x") - I("ty") * ud, I("y") + I("tx") * ud; ar = np.where(ud > 0, I("aL"), I("aR")); by = np.abs(ud) - ar
KC = cKDTree(np.c_[px, py][np.isin(cat, (SE, SP, CT)) & (dist < 45)]); nc = np.array([len(v) for v in KC.query_ball_point(np.c_[ux, uy], 7.0)]); edge = np.exp(-np.clip(by - 2, 0, 99) / 7.0); keep = (by > 1.1) & (rng.random(N) < np.clip(lam * 2.6, .03, .9) * edge * .95 * np.where(nc >= 2, .045, 1)) & (by > np.where(ud > 0, 3.4, 1.9)); ux, uy, by, us, ud = ux[keep], uy[keep], by[keep], us[keep], ud[keep]; ord_ = rng.permutation(len(ux)); KK = cKDTree(np.c_[ux, uy]); alive = np.ones(len(ux), bool)
for i in ord_:
    if alive[i]: nb_ = KK.query_ball_point((ux[i], uy[i]), 1.35); alive[nb_] = False; alive[i] = True
ux, uy, by, us, ud = ux[alive], uy[alive], by[alive], us[alive], ud[alive]; uz = ground(ux, uy); isy = rng.random(len(ux)) < np.clip(.18 + .06 * by, .18, .62); s0, al, zr = ray(ux, uy); room = np.where(np.isfinite(s0) & (al > 1.5) & (inwin(np.nan_to_num(s0)) | (lit1(s0) & ~((s0 > SHADE[0]) & (s0 < SHADE[1])))), zr - uz, 99.)
for nm, m, Hb, lo, hi in (("USHRUB", ~isy, (4.9, 3.5, 6.1, 2.9), 1.0, 4.6), ("UYOUNG", isy, (11.7, 9.9, 14.2, 8.1), 4.0, 12.5)):
    ht = rng.uniform(lo, hi, len(ux)) * np.clip(.55 + .10 * by, .55, 1.1); ht = np.minimum(ht, room * .85); m = m & (ht > .9); n = m.sum(); idx = rng.integers(0, 4, n); sc = ht[m] / np.array(Hb)[idx]; r = np.zeros((n, 3)); r[:, 2] = rng.uniform(0, 6.283, n); r[:, :2] = rng.normal(size=(n, 2)) * .07; put(nm, np.c_[ux[m], uy[m], uz[m] - .03], r, np.c_[sc * 1.15, sc * 1.15, sc], idx)
# ================================================= GROUND COVER patches
def patches(step, dmax, smin=3300, smax=4690, jit=.45): a = np.arange(smin, smax, step); b = np.arange(-dmax, dmax, step); A_, B_ = np.meshgrid(a, b); A_ = (A_ + rng.uniform(-jit, jit, A_.shape) * step).ravel(); B_ = (B_ + rng.uniform(-jit, jit, B_.shape) * step).ravel(); I = lambda k: np.interp(A_, S, g[k]); half = np.where(B_ > 0, I("d0L"), I("d0R")); ar = np.where(B_ > 0, I("aL"), I("aR")); X, Y = I("x") - I("ty") * B_, I("y") + I("tx") * B_; ds_, _ = KT.query(np.c_[X, Y]); return A_, B_, X, Y, half, ar, ds_
RUT = lambda s, d: (s > 4066.5) & (s < 4127.5) & (d < -4.30) & (d > -5.36)          # built separately as GRASS_RUTS
road_ = lambda s, d: ((s > 3512) & (s < 3545) & (d > 4.5) & (d < 12)) | ((s > 4132) & (s < 4154) & (d > 4.5))
A_, B_, X, Y, half, ar, ds_ = patches(.56, 26); on = (np.abs(B_) > half + .74 + .20 * ns(X, Y, 1.3, 5)) & (np.abs(B_) < ar - .10) & (ds_ > half + .22) & ~road_(A_, B_) & ~RUT(A_, B_ + .25) & ~RUT(A_, B_ - .25); X1, Y1 = X[on], Y[on]; n = len(X1); hN = ns(X1, Y1, 3.1); Q = [(X1, Y1, B_[on], half[on], ar[on], np.repeat((.85 + .45 * hN)[:, None], 3, 1) * [1, 1, .85])]
A2, B2, X2, Y2, h2, a2, _d = patches(.27, 26); e2 = np.abs(B2) - h2; ok2 = ~road_(A2, B2) & ~RUT(A2, B2); m2 = (e2 > -.02 + .30 * ns(X2, Y2, .9, 3)) & (e2 < .75) & (rng.random(len(A2)) < .92) & ok2; Q.append((X2[m2], Y2[m2], B2[m2], h2[m2], a2[m2], np.c_[np.repeat(rng.uniform(.40, .75, m2.sum())[:, None], 2, 1), rng.uniform(.7, 1.6, m2.sum())]))      # ragged fringe over the gutter
r2 = np.abs(B2) - a2; m3 = (np.abs(r2 + .02) < .20) & (rng.random(len(A2)) < .30 + .5 * ns(X2, Y2, 3.7, 4)) & ok2; sc_ = rng.uniform(.22, .46, m3.sum()); Q.append((X2[m3], Y2[m3], B2[m3], h2[m3], a2[m3], np.c_[sc_, sc_, rng.uniform(2.2, 5.4, m3.sum())])); m4 = (np.abs(r2) < .24) & (rng.random(len(A2)) < .16) & ok2; TF = (X2[m4], Y2[m4])      # tufts under the rail
GX, GY, GB, GH, GA, GS = [np.concatenate([q_[i] for q_ in Q]) for i in range(6)]; n = len(GX); nf = np.concatenate([np.full(len(q_[0]), j) for j, q_ in enumerate(Q)]); put("GRASS", np.c_[GX, GY, ground(GX, GY) - .004], euler(normal(GX, GY), rng.uniform(0, 6.283, n)), GS, np.where(nf > 0, rng.integers(4, 6, n), rng.integers(0, 4, n))); o["GRASS_l"] = np.clip((np.abs(GB) - GH) / np.maximum(GA - GH, .5), 0, 1.2).astype(np.float32)
A2, B2, X2, Y2, h2, a2, _d = patches(.21, 7.2, 4060, 4142); m = (B2 < -h2 - .04 - .12 * ns(X2, Y2, .7, 3)) & (B2 > -a2 - .35) & ~RUT(A2, B2) & (rng.random(len(A2)) < sst(A2, 4060, 4068) * (1 - sst(A2, 4132, 4142))); n = m.sum(); sc = rng.uniform(.8, 1.25, n); put("TURF", np.c_[X2[m], Y2[m], ground(X2[m], Y2[m]) - .006], euler(normal(X2[m], Y2[m]), rng.uniform(0, 6.283, n)), np.c_[sc, sc, sc * rng.uniform(.75, 1.25, n)], rng.integers(0, 3, n))      # deep wet turf where the Porsche drops its wheels
X1, Y1 = X[on], Y[on]; n = len(X1); lk = rng.random(n) < np.clip(.05 + .42 * ns(X1, Y1, 5.3, 1) ** 2, 0, 1); put("LEAFPATCH", np.c_[X1, Y1, ground(X1, Y1) + .012][lk], euler(normal(X1, Y1), rng.uniform(0, 6.283, n))[lk], np.ones((lk.sum(), 3)), rng.integers(0, 4, lk.sum()))
# leaves drift against the rail foot and the kerb line, and a few lie loose on the asphalt
LR = []
for sg, ka, k0 in ((1, "aL", "d0L"), (-1, "aR", "d0R")):
    a = np.arange(3300, 4600, .42); a = a + rng.uniform(-.2, .2, len(a)); ga, g0 = np.interp(a, S, g[ka]), np.interp(a, S, g[k0]); w1 = noise1(a, 7., 41 + sg); w2 = noise1(a, 11., 51 + sg); m = rng.random(len(a)) < np.clip(.30 + 1.0 * (w1 - .25), .10, 1.); LR.append(np.c_[a, sg * (ga - .16 + rng.normal(size=len(a)) * .10)][m]); m = rng.random(len(a)) < np.clip(1.5 * (w2 - .38), 0, .9); LR.append(np.c_[a, sg * (g0 + .02 + rng.normal(size=len(a)) * .09)][m])
LR = np.concatenate(LR); LR = LR[~road_(LR[:, 0], LR[:, 1]) & ~RUT(LR[:, 0], LR[:, 1])]; X1, Y1 = xy_of(*LR.T); n = len(X1); hd = np.arctan2(np.interp(LR[:, 0], S, ty), np.interp(LR[:, 0], S, tx)); put("LEAFROW", np.c_[X1, Y1, ground(X1, Y1) + .010], euler(normal(X1, Y1), hd + rng.integers(0, 2, n) * np.pi), np.c_[rng.uniform(.8, 1.3, n), rng.uniform(.7, 1.3, n), rng.uniform(.7, 1.5, n)], rng.integers(0, 4, n))
n = 1150; a = rng.uniform(3300, 4560, n); hf = np.interp(a, S, g["hl"]); b = np.where(rng.random(n) < .68, np.sign(rng.random(n) - .5) * (hf - rng.exponential(.55, n)), rng.uniform(-3.4, 3.4, n)); b = np.clip(b, -3.75, 3.75); X1, Y1 = xy_of(a, b); put("LEAFLOOSE", np.c_[X1, Y1, roadz(a, b) + .006], np.c_[np.zeros((n, 2)), rng.uniform(0, 6.283, n)], np.repeat(rng.uniform(.8, 1.2, n)[:, None], 3, 1), rng.integers(0, 5, n))
A_, B_, X, Y, half, ar, ds_ = patches(.78, 30); by = np.abs(B_) - ar; on = (by > .22) & (ds_ > ar + .15) & ~((B_ > 0) & (np.abs((A_ - 3541) * .368 + (B_ - 4.4) * .930) < 2.4) & (A_ > 3506) & (A_ < 3548)) & ~((B_ > 0) & (np.abs((A_ - 4152) * .435 + (B_ - 4.4) * .900) < 2.6) & (A_ > 4122) & (A_ < 4156)); X1, Y1, by = X[on], Y[on], by[on]; n = len(X1); inC = np.array([len(v) for v in KC.query_ball_point(np.c_[X1, Y1], 4.0)]); gb = ns(X1, Y1, 9., 6); dens = np.clip(1.15 - by / 11, .05, 1) * np.where(inC >= 3, .10, 1) * np.clip(.40 + 1.10 * ns(X1, Y1, 4.2, 2), 0, 1) * (1 - .75 * sst(gb, .52, .68)); br = rng.random(n) < dens; nr = normal(X1, Y1); zg = ground(X1, Y1); sc = rng.uniform(.7, 1.25, n)
if True:      # outside of the last corner: the hillside past the regular band is in full view
    a4, b4, x4, y4, _h, r4, d4 = patches(1.05, 62, 4270, 4470); f4 = (b4 > 26) & (d4 > 25); x4, y4 = x4[f4], y4[f4]; n4 = len(x4); z4 = ground(x4, y4); e4 = euler(normal(x4, y4), rng.uniform(0, 6.283, n4), .9); g4 = ns(x4, y4, 9., 6)
    FX = dict(LEAFBANK=(rng.random(n4) < .9, 4), BRACKEN=(rng.random(n4) < .30, 5), BANKGRASS=(rng.random(n4) < sst(g4, .40, .62) * .9 + .1, 3))
put("BRACKEN", np.c_[X1, Y1, zg - .02][br], euler(nr, rng.uniform(0, 6.283, n), .8)[br], np.c_[sc, sc, sc * rng.uniform(.7, 1.1, n)][br], rng.integers(0, 5, br.sum())); tg = rng.random(n) < np.clip(.50 * np.exp(-by / 2.2) + .10 + .5 * cutv(X1, Y1), 0, .7) * np.where(inC >= 3, .2, 1); kx, ky = TF; nk = len(kx); s4 = rng.uniform(.30, .62, nk); put("DRYGRASS", np.r_[np.c_[X1, Y1, zg - .02][tg], np.c_[kx, ky, ground(kx, ky) - .01]], np.r_[euler(nr, rng.uniform(0, 6.283, n), .5)[tg], euler(normal(kx, ky), rng.uniform(0, 6.283, nk), .5)], np.r_[np.repeat(sc[tg, None], 3, 1), np.c_[s4 * .8, s4 * .8, s4]], rng.integers(0, 3, tg.sum() + nk))
gm_ = rng.random(n) < np.clip(sst(gb, .44, .62) * np.clip(1.25 - by / 12, 0, 1) * .95 + .16, 0, 1); put("BANKGRASS", np.c_[X1, Y1, zg - .01][gm_], euler(nr, rng.uniform(0, 6.283, n), .9)[gm_], np.c_[sc, sc, sc * rng.uniform(.8, 1.5, n)][gm_], rng.integers(0, 3, gm_.sum())); bb = rng.random(n) < .24 * np.exp(-by / 6) * (inC < 4); put("BRAMBLE", np.c_[X1, Y1, zg - .03][bb], euler(nr, rng.uniform(0, 6.283, n), .6)[bb], np.repeat(rng.uniform(.7, 1.3, n)[bb, None], 3, 1), rng.integers(0, 3, bb.sum())); dl = rng.random(n) < np.clip(1.02 - .022 * by, .35, 1.) * np.where(inC >= 3, .15, 1) * (1 - .5 * sst(gb, .5, .66)); put("LEAFBANK", np.c_[X1, Y1, zg + .02][dl], euler(nr, rng.uniform(0, 6.283, n))[dl], np.ones((dl.sum(), 3)), rng.integers(0, 4, dl.sum()))
for nm, (mk, nv) in FX.items(): n5 = mk.sum(); s5 = rng.uniform(.8, 1.3, n5); o[nm + "_p"] = np.r_[o[nm + "_p"], np.c_[x4, y4, z4 + .01][mk].astype(np.float32)]; o[nm + "_r"] = np.r_[o[nm + "_r"], e4[mk]]; o[nm + "_s"] = np.r_[o[nm + "_s"], np.repeat(s5[:, None], 3, 1).astype(np.float32)]; o[nm + "_i"] = np.r_[o[nm + "_i"], rng.integers(0, nv, n5).astype(np.int32)]; print(nm, "+", n5)
rg_ = np.random.default_rng(581); fp_ = np.array(FP); w_ = fp_[:, 21] > .22; ap = fp_[w_]; rep_ = lambda n: (np.repeat(ap[:, :3], n, 0) + (np.repeat(ap[:, 3:6] - ap[:, :3], n, 0)) * rg_.random((len(ap) * n, 1)), np.repeat(ap[:, 21], n))      # shrubs, bramble and rank grass at the foot of the overgrown bays
for nm, n1, Hb, lo, hi, sz_ in (("BRAMBLE", 3, None, .7, 1.25, .45), ("USHRUB", 1, (4.9, 3.5, 6.1, 2.9), 1.1, 2.5, .35), ("BANKGRASS", 6, None, .9, 1.7, .5)):
    P5, o5 = rep_(n1); n5 = len(P5); P5 = P5 + np.c_[rg_.normal(size=(n5, 2)) * sz_, np.zeros(n5)]; ix_ = rg_.integers(0, 4 if Hb else 3, n5); s5 = rg_.uniform(lo, hi, n5) * (.6 + .5 * o5); s5 = s5 / np.array(Hb)[ix_] if Hb else s5; e5 = np.c_[rg_.normal(size=(n5, 2)) * .06, rg_.uniform(0, 6.283, n5)]
    for q_, v_ in (("p", np.c_[P5[:, 0], P5[:, 1], ground(P5[:, 0], P5[:, 1]) - .03]), ("r", e5), ("s", np.repeat(s5[:, None], 3, 1) * ([1.25, 1.25, 1.] if Hb else [1, 1, 1.]))): o[f"{nm}_{q_}"] = np.r_[o[f"{nm}_{q_}"], v_.astype(np.float32)]
    o[nm + "_i"] = np.r_[o[nm + "_i"], ix_.astype(np.int32)]
print("overgrown bays", len(ap), "of", len(fp_), "| bay length %.2f-%.2f m" % (np.hypot(*(fp_[:, 3:5] - fp_[:, :2]).T).min(), np.hypot(*(fp_[:, 3:5] - fp_[:, :2]).T).max()))
r7 = np.random.default_rng(77)
for nm, step, lo, hi, ks, nsc, th, gn_, pm in (("BROOM", 1.7, .9, 9., 6, 8., .56, 2.6, .85), ("YSPRUCE", 2.6, 2.2, 22., 8, 14., .56, 1.9, .55)):
    A_, B_, X, Y, half, ar, ds_ = patches(step, 32); by = np.abs(B_) - ar; on = (by > lo) & (by < hi) & (ds_ > ar + lo) & ~((A_ > 3506) & (A_ < 3548) & (B_ > 0) & (by < 9)) & ~((A_ > 4122) & (A_ < 4156) & (B_ > 0)) & ~((A_ > 3622) & (A_ < 3640) & (B_ > 0)) & ~((A_ > 4222) & (A_ < 4240) & (B_ > 0)) & ~((A_ > 3408) & (A_ < 3434) & (B_ < 0) & (by < 8)) & (r7.random(len(X)) < np.clip((ns(X, Y, nsc, ks) - th) * gn_, 0, pm)); X1, Y1 = X[on], Y[on]; n = len(X1); r = np.zeros((n, 3)); r[:, 2] = r7.uniform(0, 6.283, n); r[:, :2] = r7.normal(size=(n, 2)) * .05
    if nm == "BROOM": sc = r7.uniform(.55, 1.2, n); put(nm, np.c_[X1, Y1, ground(X1, Y1) - .04], r, np.c_[sc * 1.05, sc * 1.05, sc], r7.integers(0, 3, n))
    else: idx = r7.integers(0, 3, n); s0, al, zr = ray(X1, Y1); Z1 = ground(X1, Y1); ht = np.minimum(r7.uniform(1.1, 4.8, n), np.where(np.isfinite(s0) & (al > 1.5) & inwin(np.nan_to_num(s0)), .8 * (zr - Z1), 99)); m = ht > .6; idx = idx[m]; sc = ht[m] / np.array((18., 17., 19.))[idx]; put(nm, np.c_[X1, Y1, Z1 - .04][m], r[m], np.c_[sc * 1.7, sc * 1.7, sc], idx)
# ================================================= anchors for built objects (s, d) -> x y z(ground) heading of the track
AN = dict(hut=(3428.7, -11.4), b93=(3440.5, -7.75), b94=(3630.4, 7.95), b95=(3835.4, -6.62), b96=(4002.5, 7.95), b97=(4199.2, 8.0), mastA=(3628.4, 9.9), mastA2=(3636.6, 8.1), mastB=(4199.8, 11.), km8=(3696., -8.0), km9=(4214., -5.95), tyres=(3737., 10.6), adenauer=(4231., 9.6), bend=(4262., -5.75), plateA=(3632.55, 8.94), plateB=(3635.15, 8.32), plateC=(4202.2, 8.95), plateD=(4203.4, 8.60), phone=(3790.5, -8.4), **{f"hm{k}": (3400. + 100 * k, (-1) ** k * np.interp(3400. + 100 * k, S, g["aR"] if k % 2 else g["aL"]) + (-1) ** k * .10) for k in range(11)})
kn = list(AN); sd_ = np.array([AN[k] for k in kn]); X1, Y1 = xy_of(*sd_.T); o["anch"] = np.c_[X1, Y1, ground(X1, Y1), np.arctan2(np.interp(sd_[:, 0], S, ty), np.interp(sd_[:, 0], S, tx)), sd_]; o["anch_n"] = np.array(kn)
BD = np.array([AN[k] for k in ("hut", "b93", "b94", "b95", "b96", "b97", "km8", "tyres", "adenauer", "plateA", "plateB", "plateC", "plateD", "mastA", "phone")])      # a board nobody can read would have been cleared: no bushes on the driver's sight line
for nm in ("USHRUB", "UYOUNG", "BROOM", "YSPRUCE", "BRAMBLE", "YOUNG", "SPRUCE_EDGE", "BEECH_WALL", "BEECH_POLE", "IVY", "LIMBTREE", "LIMB", "STUMP"):
    ps_, pd_, _ = sd_of(o[nm + "_p"][:, 0].astype(float), o[nm + "_p"][:, 1].astype(float)); bad = np.zeros(len(ps_), bool); w0 = 1.0 if nm in ("BRAMBLE", "BROOM", "STUMP") else 2.1
    for a, b in BD: bad |= (ps_ > a - 26) & (ps_ < a + 1.2) & (np.abs(pd_) < abs(b) + w0) & (np.sign(pd_) == np.sign(b)) & (np.abs(pd_) > abs(b) - w0 - (a - ps_) * .16)
    for q_ in "prsi": o[f"{nm}_{q_}"] = o[f"{nm}_{q_}"][~bad]
    if bad.any(): print("sight lines:", nm, "-", bad.sum())
# beside the sky gap of the last corner the dense young beech smeared into brown clumps: there the same trees, same heights, come from open-grown libraries, and the thicket is thinned
r8 = np.random.default_rng(88); OP = dict(OPEN=[], YOPEN=[]); HO = dict(OPEN=(25.9, 23.3, 27.5, 21.4), YOPEN=(12.6, 11.0, 15.0, 10.2, 13.5))
for nm, Hb, to, keep in (("UYOUNG", (11.7, 9.9, 14.2, 8.1), "YOPEN", .62), ("YOUNG", (11.7, 9.9, 14.2, 8.1), "YOPEN", .80), ("BEECH_EDGE", (22., 19., 26.4, 17.5), "OPEN", 1.), ("BEECH_WALL", (28.5, 25.5, 30.5, 22.5), "OPEN", 1.), ("USHRUB", None, None, .32)):
    ps_, pd_, _ = sd_of(o[nm + "_p"][:, 0].astype(float), o[nm + "_p"][:, 1].astype(float)); m = ((ps_ > 4205) & (pd_ < -6.5) & (pd_ > -80)) | ((pd_ > 13) & (pd_ < 95) & ((ps_ > 4352) | ((ps_ > 4246) & (r8.random(len(ps_)) < .60)))); k8 = m & (r8.random(len(m)) < keep)
    if to: ht = o[nm + "_s"][k8, 2] * np.array(Hb)[o[nm + "_i"][k8]]; ix = r8.integers(0, len(HO[to]), len(ht)); sc = ht / np.array(HO[to])[ix]; wd = sc * r8.uniform(.95, 1.25, len(ht)); OP[to].append((o[nm + "_p"][k8], o[nm + "_r"][k8], np.c_[wd, wd, sc].astype(np.float32), ix.astype(np.int32)))
    gone = m if to else m & ~k8
    for q_ in "prsi": o[f"{nm}_{q_}"] = o[f"{nm}_{q_}"][~gone]
    print("open stand:", nm, m.sum(), "->", k8.sum())
for to, L in OP.items(): put(to, *[np.concatenate([e[i] for e in L]) for i in range(4)])
# ================================================= the hillside behind the last corner: own stand, own ground
r9 = np.random.default_rng(4399); SL = lambda a, b: (a > 4324) & (b > 11.5) & (b < 100)
for nm in ("BEECH_TALL", "BEECH_EDGE", "BEECH_WALL", "BEECH_POLE", "OPEN", "YOPEN", "YOUNG", "UYOUNG", "YSPRUCE", "SPRUCE_EDGE", "LARCH", "LIMBTREE", "USHRUB", "BROOM", "LEAFBANK", "BRACKEN", "BANKGRASS"):
    p9 = o[nm + "_p"].astype(float); ps_, pd_, _ = sd_of(p9[:, 0], p9[:, 1]); gone = SL(ps_, pd_); X9, Y9 = p9[:, 0], p9[:, 1]; lit9 = ns(X9, Y9, 6.5, 11)
    if nm in ("BROOM", "USHRUB"): gone &= r9.random(len(gone)) > .30
    if nm == "LEAFBANK": gone &= (lit9 < .52) | (r9.random(len(gone)) < .25)
    if nm == "BRACKEN": gone &= ns(X9, Y9, 8., 12) < .66
    if nm == "BANKGRASS": gone &= ns(X9, Y9, 9., 13) < .60
    if nm == "LEAFBANK": lk9 = SL(ps_, pd_) & ~gone; [o.__setitem__("LEAFDULL_" + q_, o["LEAFBANK_" + q_][lk9]) for q_ in "prsi"]; gone |= lk9      # what litter stays there is old and brown, not copper
    for q_ in "prsi": o[f"{nm}_{q_}"] = o[f"{nm}_{q_}"][~gone]
    print("last corner:", nm, "-", gone.sum())
a9, b9 = np.meshgrid(np.arange(4326., 4688., 2.), np.arange(12., 99., 2.)); bx9 = xy_of(a9.ravel(), b9.ravel()); lo9, hi9 = np.min(bx9, 1), np.max(bx9, 1)
def cand9(n, dmin=14., dmax=98.): c = r9.uniform(lo9, hi9, (n, 2)); a, b, _ = sd_of(c[:, 0], c[:, 1]); m = SL(a, b) & (b > dmin) & (b < dmax); return c[m], b[m]
c9, d9 = cand9(16000); G9 = []; K9 = []      # groups of stems with gaps of very different width
for c, dd in zip(c9, d9):
    gap = 4.5 + 15. * ns(c[0:1], c[1:2], 17., 14)[0] ** 1.3 - .04 * dd
    if all(np.hypot(*(c - e)) > gap for e in G9): G9.append(c); K9.append(dd)
    if len(G9) >= 120: break
HS = dict(SLOPE=(28.7, 24.7, 31.2, 20.0, 27.9, 17.5, 20.9), THICKET=(9.2, 6.9, 11.5, 5.2), RAGGED=(21.7, 12.7, 7.3, 20.0, 13.2, 23.7)); TR9 = {k: [] for k in ("SLOPE", "THICKET", "RAGGED")}
def add9(k, x_, y_, ht, ix, tilt, taz, wd=1.): TR9[k].append((x_, y_, ht / HS[k][ix], ix, tilt * np.cos(taz), tilt * np.sin(taz), r9.uniform(0, 6.283), wd))
for c, dd in zip(G9, K9):
    n = r9.choice([1, 2, 3, 4, 5, 7], p=[.14, .26, .24, .17, .11, .08]); hg = r9.uniform(15., 28.); sp9 = r9.choice([.45, 1.5, 2.8], p=[.28, .42, .30]); a0 = r9.uniform(0, 6.283)
    for j in range(n): rr9, az = sp9 * r9.uniform(.5, 1.5) * (j > 0 or n > 1), a0 + j * 2.4 + r9.normal() * .4; big9 = r9.random() < .16; add9("SLOPE", c[0] + rr9 * np.cos(az), c[1] + rr9 * np.sin(az), hg * r9.uniform(.62, 1.12), r9.integers(0, 7), r9.uniform(.14, .30) if big9 else abs(r9.normal()) * .045 + (.07 if sp9 < 1 else 0), az if sp9 < 1 else r9.uniform(0, 6.283))
    for j in range(r9.poisson(4.2)): rr9, az = r9.uniform(1., 7.), r9.uniform(0, 6.283); add9("THICKET", c[0] + rr9 * np.cos(az), c[1] + rr9 * np.sin(az), r9.uniform(2.2, 8.5), r9.integers(0, 4), abs(r9.normal()) * .10, r9.uniform(0, 6.283), r9.uniform(.9, 1.5))
c9, d9 = cand9(1500, 24., 98.); m = r9.random(len(c9)) < sst(ns(c9[:, 0], c9[:, 1], 12., 15), .38, .62) * sst(d9, 24., 46.) * .85
for c in c9[m]: add9("THICKET", *c, r9.uniform(3.5, 11.), r9.integers(0, 4), abs(r9.normal()) * .08, r9.uniform(0, 6.283), r9.uniform(1., 1.6))      # the dark twig mass higher up
c9, d9 = cand9(400, 15., 60.); k9 = 0
for (a_, sp_), c in zip(((3, 4.), (1, 0.), (2, 2.5), (1, 0.), (4, 5.), (1, 0.)), c9[::9]):      # few conifers, 3 to 23 m, two kinds
    for j in range(a_): ht = r9.choice([21., 17., 23., 12., 8., 5., 3.2, 14.]); ix = int(r9.choice([3, 5, 0, 3])) if ht > 15 else int(r9.choice([1, 4])) if ht > 7 else 2; add9("RAGGED", c[0] + r9.normal() * sp_, c[1] + r9.normal() * sp_, ht, ix, abs(r9.normal()) * .05, r9.uniform(0, 6.283), r9.uniform(.85, 1.35)); k9 += 1
r10 = np.random.default_rng(512); c = r10.uniform(lo9, hi9, (14000, 2)); a, b, _ = sd_of(c[:, 0], c[:, 1]); c = c[(a > 4432) & (a < 4575) & (b > 14) & (b < 38)][:74]      # undergrowth between the last trees against the sky
for e in c: TR9["THICKET"].append((e[0], e[1], r10.uniform(2.6, 9.5) / HS["THICKET"][(i9 := int(r10.integers(0, 4)))], i9, r10.normal() * .09, r10.normal() * .09, r10.uniform(0, 6.283), r10.uniform(1., 1.6)))
for k, L9 in TR9.items():
    A9 = np.array(L9); a, b, _ = sd_of(A9[:, 0], A9[:, 1]); A9 = A9[(b > 13.5) & SL(a, b)]; s0, al, zr = ray(A9[:, 0], A9[:, 1]); assert not (np.isfinite(s0) & (al > 1.5)).any() or print("!! sun side", (np.isfinite(s0) & (al > 1.5)).sum()) is None; put(k, np.c_[A9[:, 0], A9[:, 1], ground(A9[:, 0], A9[:, 1]) - .06], A9[:, [4, 5, 6]], np.c_[A9[:, 2] * A9[:, 7], A9[:, 2] * A9[:, 7], A9[:, 2]], A9[:, 3].astype(int))
c9, d9 = cand9(300, 13., 60.); c9 = c9[:26]; n9 = len(c9); fall = np.arctan2(*(normal(c9[:, 0], c9[:, 1])[:, [1, 0]].T)); put("LOG", np.c_[c9, ground(c9[:, 0], c9[:, 1]) - .05], euler(normal(c9[:, 0], c9[:, 1]), fall + np.pi / 2 + r9.normal(size=n9) * .55), np.repeat(r9.uniform(.8, 1.35, n9)[:, None], 3, 1), r9.integers(0, 4, n9))
c9, d9 = cand9(700, 13., 62.); c9 = c9[:44]; n9 = len(c9); e9 = euler(normal(c9[:, 0], c9[:, 1]), r9.uniform(0, 6.283, n9)); e9[:, 1] += .16; s9 = r9.uniform(.5, 1.05, n9)[:, None] * [1, 1, .55]      # torn-off branches on the ground
for q_, v_ in (("p", np.c_[c9, ground(c9[:, 0], c9[:, 1]) + .04]), ("r", e9), ("s", s9), ("i", r9.integers(0, 3, n9))): o["LIMB_" + q_] = np.concatenate([o["LIMB_" + q_], np.asarray(v_).astype(o["LIMB_" + q_].dtype)])
c9, d9 = cand9(500, 13., 66.); HO = c9[:13]; hr9 = r9.uniform(3.5, 8., 13); BR = np.concatenate([h_ + r9.normal(size=(26, 2)) * r_ * .75 for h_, r_ in zip(np.r_[HO, c9[20:32]], np.r_[hr9, r9.uniform(1.6, 3.4, 12)])]); a, b, _ = sd_of(BR[:, 0], BR[:, 1]); BR = BR[(b > 12.6) & SL(a, b)]; n9 = len(BR)      # hollows and bramble patches
for q_, v_ in (("p", np.c_[BR, ground(BR[:, 0], BR[:, 1]) - .04]), ("r", euler(normal(BR[:, 0], BR[:, 1]), r9.uniform(0, 6.283, n9), .7)), ("s", np.repeat(r9.uniform(.8, 1.9, n9)[:, None], 3, 1)), ("i", r9.integers(0, 3, n9))): o["BRAMBLE_" + q_] = np.concatenate([o["BRAMBLE_" + q_], np.asarray(v_).astype(o["BRAMBLE_" + q_].dtype)])
for k, V9 in (("L", g["vergeL"]), ("mid", g["mid"]), ("midb", g["midb"])):      # masks for the ground shaders
    v9 = np.nan_to_num(V9.reshape(-1, 3)[:, :2].astype(float)); a, b, _ = sd_of(v9[:, 0], v9[:, 1]); o["slp_" + k] = (sst(a, 4318, 4334) * sst(b, 10.8, 13.5) * (1 - sst(b, 92, 112))).astype(np.float32); o["hol_" + k] = np.max([np.exp(-(np.hypot(*(v9 - h_).T) / r_) ** 2) for h_, r_ in zip(HO, hr9)], 0).astype(np.float32)
fp9 = o["fence_panels"]; m9_ = (fp9[:, :2] + fp9[:, 3:5]) / 2; a, b, _ = sd_of(m9_[:, 0], m9_[:, 1]); thin = SL(a, b); o["fence_ov0"] = fp9[:, 21:23].copy(); fp9[thin, 21:23] = -3.      # the spectator fence there: posts and wires stay, the mesh no longer lies over the slope as a pale veil
print("last corner: groups", len(G9), "conifers", k9, "thin fence bays", thin.sum())
# ---- dark boles close behind the right-hand rail, frames 120-123 and 230-236: only where the sun ray to the car passes below their crowns and outside the sun windows
DK = []; kd9 = r9.random(400)
for a0, a1, n, lo_, hi_ in ((3664., 3732., 15, 1.8, 15.), (3972., 4050., 36, 2.6, 12.)):
    m9 = 0
    for _ in range(600):
        a = r9.uniform(a0, a1); b = -(np.interp(a, S, g["aR"]) + lo_ + (hi_ - lo_) * r9.random() ** 1.4); X9, Y9 = xy_of(np.array([a]), np.array([b])); z9 = ground(X9, Y9); s0, al, zr = ray(X9, Y9); ix = int(r9.integers(0, 3)) if a0 < 3900 else int(r9.choice([0, 1, 3, 3, 3])); ht = r9.uniform(24., 34.)
        if (np.isfinite(s0[0]) and al[0] > 1.5 and (inwin(s0)[0] or zr[0] - z9[0] > .42 * ht)) or any(np.hypot(X9[0] - e[0], Y9[0] - e[1]) < 1.6 for e in DK): continue
        DK.append((X9[0], Y9[0], z9[0] - .06, ht / (32., 29., 34., 31.)[ix], ix, *(r9.normal(size=2) * .035), r9.uniform(0, 6.283))); m9 += 1
        if m9 >= n: break
    print("dark boles", a0, m9)
DK = np.array(DK); wd9 = np.where(DK[:, 0] * 0 + sd_of(DK[:, 0], DK[:, 1])[0] > 3900, r9.uniform(1.1, 1.75, len(DK)), r9.uniform(.9, 1.25, len(DK))); put("DARKPOLE", DK[:, :3], DK[:, 5:8], np.c_[DK[:, 3] * wd9, DK[:, 3] * wd9, DK[:, 3]], DK[:, 4].astype(int))
gs_ = np.arange(3306, 4640, 24.); GU = []      # gully grates on the low side of the road
for a in gs_:
    low = 1 if np.interp(a, S, g["bank"]) < 0 else -1
    if np.interp(a, S, g["edgekL" if low > 0 else "edgekR"]) > .05: low = -low
    if np.interp(a, S, g["edgekL" if low > 0 else "edgekR"]) > .05: continue
    b = low * (np.interp(a, S, g["hl" if low > 0 else "hr"]) + .23 + .17); GU.append((*xy_of(a, b), roadz(a, b) - .004, np.arctan2(np.interp(a, S, ty), np.interp(a, S, tx)), a))
o["gully"] = np.array(GU); print("gullies", len(GU)); np.savez(G + "/w_scatter.npz", **o)
