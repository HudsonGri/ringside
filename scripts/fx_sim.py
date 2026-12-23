"""Debris for the shot, as closed-form ballistics with linear drag so Blender can evaluate any sub-frame exactly:
   p(t) = p0 + vinf*u + (v0 - vinf)*(1-exp(-k u))/k ,  vinf = wind + g/k ,  u = clamp(t - t0, 0, t1 - t0).   -> tmp/fx.npz + dust density volumes tmp/dust_XXXX.npy"""
import numpy as np, os, sys, json
sys.path.insert(0, os.path.expanduser("~/ring/scripts")); from world_api import Track
from scipy.ndimage import gaussian_filter, zoom
R = os.path.expanduser("~/ring"); A = np.load(R + "/out/anim.npz"); T = Track(); t = A["t"]; dt = t[1]; rng = np.random.default_rng(5); G = np.array([0, 0, -9.81])
fwd = np.stack([-np.sin(A["lead_yaw"]), np.cos(A["lead_yaw"])], 1); rgt = np.stack([np.cos(A["lead_yaw"]), np.sin(A["lead_yaw"])], 1); P = np.stack([A["lead_x"], A["lead_y"], A["lead_wz"]], 1); V = np.gradient(P, dt, axis=0); spd = np.linalg.norm(V[:, :2], axis=1)
def wheel(dy, dx): q = P.copy(); q[:, :2] += fwd*dy + rgt*dx; return q
def ground(p):                                                  # height of the surface under world points
    d2 = None; s0 = np.interp(p[:, 0]*0, [0], [0]); c = np.stack([T["x"], T["y"]], 1)[::8]; S = T["s"][::8]; i = np.array([np.argmin(((c - q[:2])**2).sum(1)) for q in p]); s = S[i]; h = np.interp(s, T["s"], T["heading"]); d = -(p[:, 0] - np.interp(s, T["s"], T["x"]))*np.sin(h) + (p[:, 1] - np.interp(s, T["s"], T["y"]))*np.cos(h); return T.z(s, np.clip(d, -4.2, 4.2)) - .05*(abs(d) > 4.2) + .03*np.maximum(abs(d) - 4.4, 0)
rows = dict(p0=[], v0=[], w=[], k=[], t0=[], t1=[], size=[], kind=[], spin=[], rot=[])
def add(p0, v0, w, k, t0, size, kind, spin, tmax=6.0):
    n = len(p0); gz = None; u = np.linspace(0, tmax, 160)[None]; vi = w + G/k[:, None]; z = p0[:, 2:3] + vi[:, 2:3]*u + (v0[:, 2:3] - vi[:, 2:3])*(1 - np.exp(-k[:, None]*u))/k[:, None]
    zg = ground(p0 + v0*0 + np.c_[(w[:, :2]*.6 + v0[:, :2]*.15), np.zeros(n)]); hit = (z < zg[:, None] + size[:, None]*.4) & (u > .03); j = np.where(hit.any(1), hit.argmax(1), u.shape[1]-1)
    rows["p0"].append(p0); rows["v0"].append(v0); rows["w"].append(w); rows["k"].append(k); rows["t0"].append(t0); rows["t1"].append(t0 + u[0][j]); rows["size"].append(size); rows["kind"].append(np.full(n, kind)); rows["spin"].append(spin); rows["rot"].append(rng.uniform(0, 6.283, (n, 3)))
gr = {(1.225, .77): A["lead_grass_f"], (-1.225, .77): A["lead_grass_r"]}
def emit(n, kind, size, vup, fr, kf, wake):
    for (dy, dx), g in gr.items():
        m = int(n * (.36 if dy > 0 else .64)); on = np.where(g > .5)[0]
        if not len(on): continue
        ramp = np.interp(np.arange(len(on)), [0, 10, len(on)*.55, len(on)], [2.2, 1.0, 1.35, .7]); i = rng.choice(on, m, p=ramp/ramp.sum()); q = wheel(dy, dx)[i]; sy = A["lead_slide_yaw"][i]
        p0 = q + np.c_[rgt[i]*rng.normal(0, .11, (m, 1)) - fwd[i]*rng.uniform(.05, .35, (m, 1)), rng.uniform(.0, .10, m)]
        up = np.minimum(rng.lognormal(np.log(vup), .55, m), 15); f = rng.uniform(*fr, m)*spd[i]; side = rng.normal(.8, 2.0, m) + 9*np.sin(abs(sy))*rng.uniform(.2, 1, m) - (rng.random(m) < .36)*rng.uniform(4, 19, m)
        v0 = np.c_[fwd[i]*f[:, None] + rgt[i]*side[:, None], up]; s_ = size(m); w = np.c_[fwd[i]*(spd[i]*rng.uniform(*wake, m))[:, None], rng.uniform(-.2, .9, m)]
        add(p0, v0, w, np.clip(kf/s_, .12, 9), t[i] + rng.uniform(0, dt, m), s_, kind, rng.normal(0, 22, (m, 3)))
emit(5200, 0, lambda m: np.clip(rng.lognormal(np.log(.017), .60, m), .007, .075), 4.4, (.22, .88), .0058, (.0, .10))      # clods (size = radius, m)
emit(42000, 1, lambda m: np.clip(rng.lognormal(np.log(.0042), .50, m), .0016, .012), 4.2, (.16, .84), .0062, (.05, .34))   # crumbs and wet grit
emit(9000, 2, lambda m: rng.uniform(.030, .085, m), 4.8, (.18, .80), .055, (.05, .36))                                    # torn grass (size = blade length)
emit(620, 3, lambda m: np.clip(rng.lognormal(np.log(.052), .40, m), .028, .13), 3.9, (.20, .82), .020, (.0, .10))                                       # turf tufts with soil
# back on the asphalt with caked tyres: for about a second the right-hand wheels fling mud and grass straight behind them, at us
toff = t[np.where((A["lead_grass_r"] > .5))[0][-1]]
def shed(n, kind, size, vup, kf):
    te = toff + np.minimum(rng.exponential(.52, n), 1.9) - .05; i = np.clip(np.searchsorted(t, te), 0, len(t) - 2); dy = np.where(rng.random(n) < .3, 1.225, -1.225); th = rng.uniform(np.radians(12), np.radians(62), n); q = P[i].copy(); q[:, :2] += fwd[i]*(dy - .34*np.sin(th))[:, None] + rgt[i]*(.77 + rng.normal(0, .10, n))[:, None]; q[:, 2] += .34*(1 - np.cos(th)) + .02
    f = spd[i]*(1 - np.cos(th))*rng.uniform(.5, 1.0, n); up = np.minimum(spd[i]*np.sin(th)*rng.uniform(.10, .30, n), vup); v0 = np.c_[fwd[i]*f[:, None] + rgt[i]*rng.normal(-1.2, 2.6, n)[:, None], up]; s_ = size(n); w = np.c_[fwd[i]*(spd[i]*rng.uniform(.05, .30, n))[:, None], rng.uniform(-.2, .8, n)]
    add(q, v0, w, np.clip(kf/s_, .12, 9), t[i] + rng.uniform(0, dt, n), s_, kind, rng.normal(0, 30, (n, 3)))
shed(620, 0, lambda m: np.clip(rng.lognormal(np.log(.0085), .45, m), .004, .022), 11, .0058); shed(6500, 1, lambda m: np.clip(rng.lognormal(np.log(.0026), .4, m), .0012, .006), 11, .0062); shed(1300, 2, lambda m: rng.uniform(.015, .05, m), 11, .055)
# loose leaves lying on road and verge, lifted by the Porsche's wake as it passes
n = 2600; ls = rng.uniform(3340, 4420, n); side = rng.random(n); ld = np.where(side < .34, rng.uniform(-3.6, 3.6, n), np.where(rng.random(n) < .5, 1, -1)*rng.uniform(3.7, 6.0, n)); loc, f_, l_, u_ = T.frame(ls, ld); tp = np.interp(ls, A["lead_s"], t); ok = (tp > t[0] - 1) & (tp < t[-1]); lat = ld - np.interp(ls, A["lead_s"], 0*t)
lead_d = np.interp(ls, A["lead_s"], -(A["lead_x"] - np.interp(A["lead_s"], T["s"], T["x"]))*np.sin(np.interp(A["lead_s"], T["s"], T["heading"])) + (A["lead_y"] - np.interp(A["lead_s"], T["s"], T["y"]))*np.cos(np.interp(A["lead_s"], T["s"], T["heading"])))
near = np.exp(-.5*((ld - lead_d)/1.7)**2); v_ = np.interp(ls, A["lead_s"], spd); up = rng.gamma(3, .75, n)*near*2.0; fo = v_*rng.uniform(.10, .36, n)*near; sw = (ld - lead_d)*rng.uniform(.4, 1.8, n)*near + rng.normal(0, .8, n)*near
v0 = f_*fo[:, None] + l_*sw[:, None] + np.c_[np.zeros((n, 2)), up]; w = f_*(v_*rng.uniform(.03, .16, n)*near)[:, None] + np.c_[np.zeros((n, 2)), rng.uniform(.0, .8, n)*near]; mv = ok & (near > .12)
add(loc[mv] + [0, 0, .012], v0[mv], w[mv], rng.uniform(1.6, 3.6, mv.sum()), tp[mv] + rng.uniform(.01, .10, mv.sum()), rng.uniform(.030, .052, mv.sum()), 4, rng.normal(0, 13, (mv.sum(), 3)))
D = {k: np.concatenate(v).astype(np.float32) for k, v in rows.items()}
# ---------- what hits OUR car: hull in car coordinates; remove the piece there and log hits on the glass
N_ = len(D["t0"]); D["tk"] = np.full(N_, 1e6, np.float32); hits = []; Ex = np.stack([A["ego_x"], A["ego_y"], A["ego_z"] + A["ego_heave"]], 1); ey = A["ego_yaw"]; gd = A["ego_grade"]
for j in range(int((np.nanmin(D["t0"][D["kind"] < 4]) - .02)/dt), min(len(t), int((D["t0"][D["kind"] < 4].max() + 2.2)/dt))):
    T_ = t[j]; al = np.where((D["t0"] <= T_) & (D["tk"] > T_) & (T_ < D["t0"] + 3.2))[0]
    if not len(al): continue
    u = np.clip(T_ - D["t0"][al], 0, D["t1"][al] - D["t0"][al])[:, None]; k_ = D["k"][al][:, None]; vi = D["w"][al] + G/k_; q = D["p0"][al] + vi*u + (D["v0"][al] - vi)*(1 - np.exp(-k_*u))/k_ - Ex[j]
    c_, s__ = np.cos(ey[j]), np.sin(ey[j]); lx = q[:, 0]*c_ + q[:, 1]*s__; ly = -q[:, 0]*s__ + q[:, 1]*c_; lz = q[:, 2] - ly*np.tan(gd[j]); top = np.interp(ly, [-2.4, -1.2, -.1, .35, 1.30, 2.38], [.95, 1.10, 1.13, 1.09, .80, .52]); ins = (abs(lx) < 1.0) & (ly > -2.4) & (ly < 2.42) & (lz < top) & (lz > .06)
    for h_ in np.where(ins)[0]:
        D["tk"][al[h_]] = T_
        if abs(lx[h_]) < .66 and .30 < ly[h_] < 1.34 and lz[h_] > top[h_] - .20 and D["kind"][al[h_]] in (0, 1, 2, 3): hits.append([round(float(T_), 3), round(float(lx[h_]), 3), round(float(ly[h_]), 3), round(float(D["size"][al[h_]]), 4), int(D["kind"][al[h_]])])
json.dump(dict(note="debris striking our windscreen: t, x, y (car frame, m), radius/length m, kind 0 clod 1 grit 2 grass 3 tuft", hits=sorted(hits)), open(R + "/out/glass_hits.json", "w")); print("removed at our car", int((D["tk"] < 1e5).sum()), "| on the windscreen", len(hits), "clods", sum(1 for h in hits if h[4] == 0), "| first", sorted(hits)[:3])
np.savez(R + "/tmp/fx.npz", **D); print("particles", {int(k): int((D["kind"] == k).sum()) for k in np.unique(D["kind"])}, "airborne s max", float((D["t1"] - D["t0"]).max()))
# ---------- dust and spray: puffs advected by the wake, broken up by noise, rasterised per frame
on = np.where((A["lead_grass_r"] > .5) | (A["lead_grass_f"] > .5))[0]; a, b = t[on[0]], t[on[-1]]; m = 950; i = rng.choice(on, m); dy = np.where(rng.random(m) < .35, 1.225, -1.225); q = P[i].copy(); q[:, :2] += fwd[i]*dy[:, None] + rgt[i]*(.77 + rng.normal(0, .15, m))[:, None]; te = t[i]
pv = np.c_[fwd[i]*(spd[i]*rng.uniform(.22, .68, m))[:, None] + rgt[i]*rng.normal(.7, 1.9, m)[:, None], rng.gamma(3, 1.15, m)]; ma = rng.lognormal(0, .5, m); r1 = rng.uniform(.65, 1.8, m)
F0, F1 = int(a*25), min(int((b + 1.7)*25), int(t[-1]*25)); lo = q.min(0) - [5, 5, 1.0]; hi = q.max(0) + [27, 27, 5.0]; vx = .15; N = np.ceil((hi - lo)/vx).astype(int); print("dust grid", N, "frames", F0, F1)
def fbm(shape, seed):
    r = np.random.default_rng(seed); o = np.zeros(shape, np.float32)
    for c, w_ in ((24, .46), (12, .36), (6, .24), (3, .15), (1.6, .09)): s_ = [max(2, int(np.ceil(k/c)) + 1) for k in shape]; o += w_*zoom(r.standard_normal(s_).astype(np.float32), [k/j for k, j in zip(shape, s_)], order=1)[:shape[0], :shape[1], :shape[2]]
    return o/o.std()
def fbm2(shape, seed, cells):
    r = np.random.default_rng(seed); o = np.zeros(shape, np.float32)
    for c, w_ in cells: s_ = [max(2, int(np.ceil(k/c)) + 1) for k in shape]; q_ = zoom(r.standard_normal(s_).astype(np.float32), [k/j for k, j in zip(shape, s_)], order=1)[:shape[0], :shape[1], :shape[2]]; o += w_*np.abs(q_)      # folded noise: round cauliflower heads with sharp valleys
    return np.clip(1 - o/np.percentile(o, 97), 0, 1)
nz, nz2 = fbm2(tuple(N), 1, ((15, .50), (7.5, .28), (3.8, .15), (2, .07))), fbm2(tuple(N), 2, ((9, .5), (4.5, .3), (2.2, .2))); os.makedirs(R + "/tmp/dust", exist_ok=True); [os.remove(R + "/tmp/dust/" + f) for f in os.listdir(R + "/tmp/dust")]
ax = [lo[j] + vx*(np.arange(N[j]) + .5) for j in range(3)]; gz = None; ss = lambda q: (lambda u_: u_*u_*(3 - 2*u_))(np.clip(q, 0, 1)); K0 = None
TAU = []; SMAX = .95; X_, Y_ = np.meshgrid(ax[0], ax[1], indexing="ij")
for f in range(F0, F1 + 1):
    T_ = f/25 + .0; u = T_ - te; k = u > 0; den = np.zeros(tuple(N), np.float32); jj = min(int(round(T_/dt)), len(t) - 1)
    if k.any():
        uu = u[k]; dr = 1.7; pos = q[k] + pv[k]*((1 - np.exp(-dr*uu))/dr)[:, None] + np.c_[np.zeros((k.sum(), 2)), -.25*np.minimum(uu, 3)**1.4]; rad = .20 + r1[k]*(1 - np.exp(-uu/.32)); amp = .16*ma[k]*np.exp(-uu/1.3)/rad**2.0
        for c, rr, am in zip(pos, rad, amp):
            i0 = np.maximum(((c - 2.4*rr - lo)/vx).astype(int), 0); i1 = np.minimum(((c + 2.4*rr - lo)/vx).astype(int) + 1, N)
            if (i1 <= i0).any(): continue
            g = [np.exp(-.5*((ax[j][i0[j]:i1[j]] - c[j])/rr)**2) for j in range(3)]; den[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]] += am*g[0][:, None, None]*g[1][None, :, None]*g[2][None, None, :]
        if K0 is None and (den > .02).sum() > 4000: K0 = 1.9/np.percentile(den[den > .02], 88)
        base = 1 - np.exp(-(K0 or 3.0)*den); sh = int((f - F0)*.8); nb = .62*np.roll(nz, (sh, sh//2, sh//3), (0, 1, 2)) + .38*np.roll(nz2, (-sh//2, sh, sh//2), (0, 1, 2)); e_ = .96*(1 - nb)**.75; den = SMAX*np.clip((base - e_)/(1.02 - e_), 0, 1)**1.15          # the noise eats the soft puffs from outside: crisp heads, holes between them
        fx_, fy_ = fwd[jj]; step = .23/vx; o_ = np.zeros_like(den); w0 = 0                                                       # we rush past it: one shutter of smear along the road
        for q2, w2 in ((-2, .7), (-1, 1), (0, 1), (1, 1), (2, .7)): o_ += w2*np.roll(den, (int(round(q2*step*fx_)), int(round(q2*step*fy_))), (0, 1)); w0 += w2
        den = o_/w0; dly = (X_ - Ex[jj][0])*fx_ + (Y_ - Ex[jj][1])*fy_; den *= (ss((dly - 2.6)/3.6) + .10*ss((-dly - 1.5)/2.0))[:, :, None]                                          # clear air ahead of our own glass, so it stays a cloud and never becomes a veil
        c_, s__ = np.cos(ey[jj]), np.sin(ey[jj]); bx0 = [np.clip(((Ex[jj][a_] - 4.8 - lo[a_])/vx).astype(int), 0, N[a_]) for a_ in range(2)]; bx1 = [np.clip(((Ex[jj][a_] + 4.8 - lo[a_])/vx).astype(int), 0, N[a_]) for a_ in range(2)]
        if bx1[0] > bx0[0] and bx1[1] > bx0[1]:
            gx, gy, gz_ = np.meshgrid(ax[0][bx0[0]:bx1[0]] - Ex[jj][0], ax[1][bx0[1]:bx1[1]] - Ex[jj][1], ax[2] - Ex[jj][2], indexing="ij"); lx = gx*c_ + gy*s__; ly = -gx*s__ + gy*c_; lz = gz_ - ly*np.tan(gd[jj])
            top = np.interp(ly, [-3.2, -2.2, -.4, 1.2, 2.2, 3.2], [1.05, 1.18, 1.22, 1.14, .92, .62]); den[bx0[0]:bx1[0], bx0[1]:bx1[1]] *= np.maximum.reduce([ss((lz - top - .06)/.40), ss((abs(lx) - 1.06)/.30), ss((ly - 3.15)/.55), ss((-3.2 - ly)/.4)])
    cam_ = Ex[jj] + np.array([0, 0, 1.0]); tg_ = [np.array([A["lead_x"][jj], A["lead_y"][jj], A["lead_wz"][jj] + .75]) + np.append(rgt[jj]*w_ - fwd[jj]*2.2, 0) for w_ in (-.7, 0, .7)]; od = []      # optical depth between our lens and the Porsche's tail
    for q_ in tg_:
        u_ = np.linspace(0, 1, 90)[:, None]; pt = ((cam_ + (q_ - cam_)*u_ - lo)/vx).astype(int); ok_ = ((pt >= 0) & (pt < N)).all(1); od.append(1.7*den[tuple(pt[ok_].T)].sum()*np.linalg.norm(q_ - cam_)/90)
    TAU.append(np.mean(od)); np.save(f"{R}/tmp/dust/d_{f:04d}.npy", den.astype(np.float16))
TAU = np.array(TAU); SC = float(min(1.5, 1.25/np.percentile(TAU, 96))); print("optical depth to the Porsche by frame", dict(zip(range(F0 + 1, F1 + 2, 4), (TAU*SC)[::4].round(2))), "scale", round(SC, 3))
from scipy.ndimage import gaussian_filter1d as gf1; ta = TAU*SC; tb = gf1(np.pad(ta, 8, mode="edge"), 2.6)[8:-8]; sf = SC*np.clip((tb + .10)/(ta + .10), .45, 1.9); print("smoothed", (ta*sf/SC)[::3].round(2))      # we drive through billows, but the veil may not strobe
json.dump(dict(lo=lo.tolist(), vx=vx, F0=F0, F1=F1, scale=SC, scale_f=sf.tolist()), open(R + "/tmp/dust/meta.json", "w")); print("dust max", float(den.max()))
