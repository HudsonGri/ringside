"""Dirt that stays on the outside of the windscreen after the Porsche has thrown the verge at us.
python cockpit_dirttex.py OUTDIR glass_hits.json events.json [hits=glass_hits_r2.json] [planonly=1] [scale=1]
plan()  says what lands where and when. It has its own random stream and never looks at a shape: the painting can change without moving a hit, the sound is cut to its list (hits=)
main()  paints. Everything lies in plan coordinates of the pane (u = car x, v = car y; row 0 = lower edge of the glass at the cowl, rows run up the glass with the air). No photo is used as a texture.
dirt_dat.png   8192 x 5056, four independent channels: R cover, G arrival (film frame = F0 + value * STEP), B thickness (thin mud glows, thick mud is black), A time of leaving (255 = stays)
dirt_col.png   4096 x 2528, colour of what sticks
dirt_lane.png  4096 x 2528: R how clean a running drop wipes, G when, B the mud it pushes aside (cockpit_water.py lets the same drops run)
dirt_veil0-2.png  4096 x 2528: eight puffs of dust, one per channel (optical depth, 1 = VMAX); last channel: how late within its puff a spot is reached
Studied: photos of thrown earth and coated screens at Rally Monza 2020 and Rally Sardinia (press pages), "Windscreen bug splat.jpg" (waferboard, CC BY 2.0), "London, Tower Bridge - driver's-eye view" (Chris Downer, CC BY-SA 2.0): pale haze and specks against dark trees, soft dark spots against sky"""
import sys, os, json, math
import numpy as np, cv2
F0, STEP, VMAX = 278.0, .6, .90; X0, X1, Y0, Y1 = -.8541, .8541, .4923, 1.5456      # frame code; the pane in car metres
TT = (284.1, 286.6, 289.6, 291.9, 295.4, 298.4, 301.9, 306.1)                          # frames in which the eight puffs land, as DIRT_T in cockpit_glass.py
ARG = dict(a.split("=", 1) for a in sys.argv if "=" in a); SC = float(ARG.get("scale", 1)); W, H = int(8192 * SC), int(5056 * SC); K = W / ((X1 - X0) * 1000); VW, VH = int(4096 * SC), int(2528 * SC); G = np.random.default_rng(41)
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, np.float32) - a) / (b - a), 0, 1))
def nz(h, w, cy, cx, octv=3, gain=.55, rng=None):
    a, k, t = np.zeros((h, w), np.float32), 1.0, 0.0
    for o in range(octv): g = (rng or G).random((max(2, round(cy * 2 ** o)) + 3, max(2, round(cx * 2 ** o)) + 3)).astype(np.float32); a += k * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC); t += k; k *= gain
    return np.clip(a / t, 0, 1)
frame = lambda t: 1 + 25 * t; flow = lambda x: (math.sin(.5 * x), math.cos(.5 * x))      # the air runs up the glass and fans outwards
# ---------- where the dust lies: dense at the cowl, in the corners and on the right, thin where the air scrubs and where one looks through
vy, vx = np.mgrid[0:VH, 0:VW].astype(np.float32); vx = X0 + (vx + .5) / VW * (X1 - X0); vy = Y1 - (vy + .5) / VH * (Y1 - Y0)
drv = lambda x, y: np.exp(-.5 * (((x + .34) / .18) ** 2 + ((y - 1.02) / .25) ** 2)); por = lambda x, y: np.exp(-.5 * (((x - .17) / .12) ** 2 + ((y - .98) / .22) ** 2))      # where the driver looks through; where the Porsche is seen
def target(x, y):
    right, low, corner, scrub = ss(-.35, .50, x), ss(1.00, 1.46, y), ss(.42, .80, np.abs(x)) * ss(.80, 1.40, y), ss(.78, .54, y); d = .100 + .125 * right + .180 * low * (.50 + .50 * right) + .270 * corner * (.50 + .50 * right) + .110 * ss(.28, .60, x); return d * (1 - .40 * scrub) * (1 - .40 * drv(x, y)) * (1 - .42 * por(x, y))
gy, gx = np.mgrid[0:1264, 0:2048].astype(np.float32); gx = X0 + (gx + .5) / 2048 * (X1 - X0); gy = Y1 - (gy + .5) / 1264 * (Y1 - Y0); TG = target(gx, gy)      # where specks land: frozen on its own grid, the sound follows plan()
def veil_target(x, y):
    """thin on the open glass, thick in the lee: along the cowl, in the lower right corner and up the right A-pillar, a third of that on the left"""
    ax = np.abs(x); dl, ds = 1.53 - ax ** 1.9 - y, .53 + .44 * (y - .52) - ax; right, low, pil = ss(-.40, .40, x), ss(.34, .02, dl), ss(.26, .00, ds); s_ = .34 + .66 * right; d = .050 + .066 * right + .135 * low * s_ + .190 * pil * s_ + .400 * low * pil * s_ + .075 * ss(.20, .56, x); clean = ss(.30, -.22, x) * ss(1.32, 1.02, y); return d * (1 - .78 * clean) * (1 - .55 * drv(x, y)) * (1 - .25 * por(x, y))
TV = veil_target(vx, vy)
SRC = (1.9, 9.5)      # the Porsche's right rear wheel in the verge, car metres: what it throws draws fans on the glass that point back there
def throw(x, y, k=.62): a, b = x - SRC[0], SRC[1] - y; q = math.hypot(a, b); f = flow(x); c = (k * a / q + (1 - k) * f[0], k * b / q + (1 - k) * f[1]); q = math.hypot(*c); return c[0] / q, c[1] / q      # direction on the glass (right, up the glass): mostly the throw, a little the wind
def plan(hits, ev):
    R = np.random.default_rng(11); E = []; cd = np.cumsum((TG / TG.sum()).ravel()); DH = [frame(t) for t in ev["dirt_hits"]]; size = lambda lo, hi, p: float(lo * (1 - R.random() * (1 - (lo / hi) ** p)) ** (-1 / p))      # many small, few large
    def pick(): i = min(len(cd) - 1, int(np.searchsorted(cd, R.random()))); return float(gx.flat[i]) + R.uniform(-.0005, .0005), float(gy.flat[i]) + R.uniform(-.0005, .0005)
    ok = lambda x, y, d: R.random() < (1 - .62 * por(x, y) * ss(1.5, 5, d)) * (1 - .60 * drv(x, y) * ss(1.2, 4, d))
    def add(k, f, x, y, d, **q):
        if X0 + .005 < x < X1 - .005 and Y0 + .005 < y < Y1 - .005: E.append(dict(k=k, f=float(f), x=float(x), y=float(y), d=float(d), **q))
    def fan(x, y, f, L, n, sg, lo=.45, hi=9.0, p=1.34):      # one handful: it opens from its first touch, in the direction it was thrown
        fx, fy = throw(x, y)
        for _ in range(int(n)):
            q = L * (.10 + .90 * R.random() ** 1.3); a = R.normal(0, sg) * (1.25 - .5 * q / L); u, v = q * math.cos(a), q * math.sin(a); X, Y = x + (u * fx + v * fy) / 1000, y - (u * fy - v * fx) / 1000; d = size(lo, hi, p); c, s = math.cos(a), math.sin(a)
            if ok(X, Y, d): add("speck", f + .9 * q / L + abs(R.normal(0, .15)), X, Y, d, tail=float(R.uniform(2, 11)) if R.random() < .50 else 0.0, way=(float(fx * c + fy * s), float(fy * c - fx * s)), leave=float(R.uniform(312, 420)) if d > 1.5 and R.random() < .05 else None)
    for f in np.sort(np.r_[R.uniform(284, 309, 120), R.uniform(309, 335, 10)]): x, y = pick(); add("drop", f, x, min(y + .03, 1.52), 1.6 + 5.0 * R.random() ** 1.9, L=float(10 + 95 * R.random() ** 1.6), dur=float(R.uniform(3, 9) if R.random() < .7 else R.uniform(40, 115)))
    for f in np.sort(R.uniform(284.5, 307, 95)): x, y = pick(); add("smear", f, x, y, 3 + 11 * R.random() ** 1.6, L=float(12 + 60 * R.random() ** 1.5), a=float(R.uniform(.35, .85)))
    for x, y, r, sp, w, sg, f in ((.385, 1.02, 95, 1.9, 13, 1, 288.6), (.565, .80, 62, 2.2, 10, -1, 291.4), (.215, .735, 74, 1.7, 9, 1, 294.4), (.500, 1.19, 120, 1.4, 16, -1, 290.2), (.030, 1.155, 55, 2.0, 8, -1, 297.5), (.640, .98, 48, 2.3, 9, 1, 301.2), (-.235, .700, 66, 1.6, 8, 1, 295.6), (-.600, 1.06, 80, 1.6, 10, -1, 302.6)): add("moon", f, x + R.normal(0, .008), y + R.normal(0, .008), w, r=float(r * R.uniform(.9, 1.1)), span=float(sp), side=int(sg))
    for _ in range(7600):      # what the cloud carries: dust grains and crumbs, most of them tiny
        x, y = pick(); d = size(.35, 3.4, 1.7) if R.random() < .90 else size(1.8, 7.5, 1.4); f = 284 + 27 * R.random() ** .9 if R.random() < .95 else R.uniform(311, 345)
        if ok(x, y, d): add("speck", f, x, y, d, tail=float(R.uniform(2, 9)) if R.random() < .24 else 0.0, creep=float(R.uniform(30, 120)) if R.random() < .012 else 0.0)
    for k, f in enumerate(DH):      # every hit throws two to four handfuls
        near = [h for h in hits if abs(frame(h[0]) - f) < 2.6 and Y0 < h[2] < Y1]; cx, cy = (np.mean([h[1] for h in near]), np.mean([h[2] for h in near])) if near else (.3, .95); cx = .40 * cx + .60 * (.52 - .045 * k); cy = .30 * cy + .70 * R.uniform(.86, 1.30)
        for _ in range(int(R.integers(2, 5))): fan(R.normal(cx, .17), R.normal(cy, .11), f + abs(R.normal(0, .4)), R.uniform(130, 430), R.uniform(85, 270), R.uniform(.08, .26))
    for _ in range(46):      # clots: a lump that broke on the glass and lies there in pieces
        x, y = pick(); fx, fy = throw(x, y); f = float(R.choice(DH)) + R.uniform(0, 1.0); su, sv = R.uniform(9, 34), R.uniform(5, 15)
        for _ in range(int(R.integers(9, 44))):
            u, v, d = R.normal(0, su), R.normal(0, sv), size(.6, 10.5, 1.12); X, Y = x + (u * fx + v * fy) / 1000, y - (u * fy - v * fx) / 1000
            if ok(X, Y, d): add("speck", f + abs(R.normal(0, .25)), X, Y, d, tail=float(R.uniform(2, 7)) if R.random() < .20 else 0.0, leave=float(R.uniform(312, 420)) if d > 1.5 and R.random() < .06 else None)
    for h in hits:
        if int(h[4]) == 1: add("speck", frame(h[0]), h[1], h[2], np.clip(h[3] * 1000, 2.5, 11), tail=float(R.uniform(0, 8)))
    cl = [(frame(h[0]), h[1], h[2], 2 * float(np.clip(h[3] * 1000 * .74, 3.0, 23.0)) * (1 - .45 * float(por(h[1], h[2])))) for h in sorted([h for h in hits if int(h[4]) == 0], key=lambda h: -h[3])]
    for _ in range(34): x, y = pick(); cl.append((float(R.choice(DH)) + R.uniform(0, .8), x, y, 2 * (2.8 + 9.5 * R.random() ** 1.8) * (1 - .5 * float(por(x, y)))))      # smaller clods the eye does not follow, mostly on the right
    for f, x, y, d in cl: fan(x, y, f, np.clip(d * R.uniform(5, 9), 40, 330), 14 + 4.2 * d, R.uniform(.12, .30), .4, 6.0, 1.5); add("splat", f, x, y, d, way=throw(x, y))
    for x, y, d, f in ((.455, .905, 27, 289.9), (.600, 1.105, 21, 292.1), (.300, 1.215, 17, 286.9), (.520, .640, 15, 296.0), (-.045, .900, 13, 292.3), (.350, .690, 19, 298.6), (-.420, .660, 14, 294.3), (.690, .880, 18, 302.0), (-.660, .930, 16, 299.4)): add("lump", f, x + R.normal(0, .012), y + R.normal(0, .012), d * R.uniform(.92, 1.08))      # a handful that is really big
    for h in hits:
        if int(h[4]) in (2, 3):
            for _ in range(1 if int(h[4]) == 2 else 4): add("blade", frame(h[0]), h[1] + R.normal(0, .004), h[2] + R.normal(0, .005), R.uniform(1.4, 3.2), L=float(np.clip(h[3] * 1000 * R.uniform(.7, 1.5), 16, 80)), turn=float(R.normal(0, .75)), dry=float(R.random() ** 1.5))
    for _ in range(40): x, y = pick(); add("blade", R.uniform(285, 311), x, y, R.uniform(.5, 1.5), L=float(R.uniform(3, 15)), turn=float(R.uniform(-1.57, 1.57)), dry=float(R.random()))
    return E
class Sheet:
    def __init__(s): s.C, s.T, s.B, s.L = (np.zeros((H, W), np.float32) for _ in range(4)); s.T += 255; s.L += 255; s.col = np.zeros((H, W, 3), np.float32) + (.185, .130, .078)
class Patch:
    """a piece of the sheet round one hit: u runs with the air, v across, both in mm"""
    def __init__(s, sh, x, y, back, ahead, side, way=None):
        s.sh, s.f, s.o = sh, tuple(way or flow(x)), ((x - X0) * 1000, (Y1 - y) * 1000); fx, fy = s.f; q = [(s.o[0] + u * fx + v * fy, s.o[1] + u * fy - v * fx) for u in (-back, ahead) for v in (-side, side)]; a, b = max(0, int(min(p[0] for p in q) * K)), min(W, int(max(p[0] for p in q) * K) + 2); c, d = max(0, int(min(p[1] for p in q) * K)), min(H, int(max(p[1] for p in q) * K) + 2); s.box, s.ok = (a, b, c, d), b - a > 2 and d - c > 2
        if s.ok: yy, xx = np.mgrid[c:d, a:b].astype(np.float32); xx, yy = (xx + .5) / K - s.o[0], (yy + .5) / K - s.o[1]; s.u, s.v = xx * fx + yy * fy, xx * fy - yy * fx; s.F = np.zeros_like(s.u)
    def balls(s, B):
        """soft lumps that run together like liquid; the outline is where the sum passes .37. rows: u, v, r, stretch, direction, weight"""
        a, b, c, d = s.box; fx, fy = s.f
        for u, v, r, el, an, w in B:
            px, py = (s.o[0] + u * fx + v * fy) * K - a, (s.o[1] + u * fy - v * fx) * K - c; q = int(2.3 * r * max(1, el) * K) + 2; x0, x1, y0, y1 = max(0, int(px) - q), min(b - a, int(px) + q + 1), max(0, int(py) - q), min(d - c, int(py) + q + 1)
            if x1 > x0 and y1 > y0: S = np.s_[y0:y1, x0:x1]; du, dv = s.u[S] - u, s.v[S] - v; ca, sa = math.cos(an), math.sin(an); s.F[S] += w * np.exp(-((du * ca + dv * sa) / (r * el)) ** 2 - ((dv * ca - du * sa) / r) ** 2)
        return s.F
    def noise(s, mm, octv=3, gain=.55): return nz(*s.u.shape, s.u.shape[0] / K / mm, s.u.shape[1] / K / mm, octv, gain)
    def streak(s, lu, lv, octv=3): a, b, c, d = float(s.u.min()), float(s.u.max()), float(s.v.min()), float(s.v.max()); h, w = max(8, int((b - a) / lu * 10)), max(8, int((d - c) / lv * 8)); n = nz(h, w, (b - a) / lu, (d - c) / lv, octv); return cv2.remap(n, (s.v - c) / (d - c) * (w - 1), (s.u - a) / (b - a) * (h - 1), cv2.INTER_LINEAR)
    def along(s, mm): a, b = float(s.u.min()), float(s.u.max()); n = max(4, int((b - a) / mm) + 4); return np.interp(s.u, np.linspace(a, b, n), G.random(n)).astype(np.float32)
    def lay(s, co, th, t, col, leave=None):
        sh, (a, b, c, d) = s.sh, s.box; S = np.s_[c:d, a:b]; co = np.clip(co, 0, 1); on = co > .02; old = sh.C[S]; code = np.clip((t - F0) / STEP, 0, 254); sh.T[S] = np.where(on & ((old < .05) | (code < sh.T[S])), code, sh.T[S]); sh.C[S] = 1 - (1 - old) * (1 - co); sh.B[S] = sh.B[S] * (1 - co) + np.clip(th, 0, 1) * co; sh.col[S] = sh.col[S] * (1 - co[..., None]) + np.broadcast_to(np.asarray(col, np.float32), (*co.shape, 3)) * co[..., None]
        if leave: sh.L[S] = np.where(on, np.clip((leave - F0) / STEP, 0, 254), sh.L[S])
def earth(k=1.0): p = G.random(); b = np.array((.074, .050, .031) if p < .34 else (.182, .131, .083) if p > .88 else (.118, .080, .048)); return b * G.uniform(.80, 1.20) * k * (1, G.uniform(.94, 1.05), G.uniform(.84, 1.08))      # damp verge, the tone of the forest floor
def poly(u, v, r, n=None): m_ = n or int(G.integers(5, 9)); q = 6.2832 * (np.arange(m_) + G.uniform(-.34, .34, m_)) / m_; return sum(np.maximum(0, (u * math.cos(a) + v * math.sin(a)) / s) ** 9 for a, s in zip(q, r * G.uniform(.66, 1.10, m_))) ** (1 / 9)      # 1 on the outline of a crumb with worn corners
def speck(sh, x, y, d, f, tail=0.0, creep=0.0, leave=None, col=None, el=None, an=0.0, way=None):
    """a crumb. It stands proud of the glass: the lens sees the pane at a flat angle, so a crumb is drawn out up the glass by its height, dark where it touches, light on its upper side where the sky and the sun reach it. Some have a damp stain, some are drawn out in hairlines"""
    r, Lt, c_, e = d / 2, tail * d, earth() if col is None else col, max(.20, .9 / K, min(.55, .10 * d)); wet = d > 1.2 and G.random() < .30; hh = 1 + 1.35 * G.uniform(.45, 1.0); p = Patch(sh, x, y, d * 1.2 + .8, max(d * (3.2 if wet else 1.5) + d * hh * .7 + .8, Lt + d), d * 1.2 + .8, way)
    if not p.ok: return
    u, v = p.u, p.v
    if el: uc = u; rho = np.hypot((u * math.cos(an) + v * math.sin(an)) / el, v * math.cos(an) - u * math.sin(an)) / r; body = ss(1 + e / r, max(.05, 1 - e / r), rho); lit = .35
    else:
        uc = (u + r) / hh - r; ns = p.noise(max(.6, d * .28), 2) if d > 1.5 else .5; rho = np.hypot(uc / G.uniform(.8, 1.2), v) / r if d < 1.5 else poly(uc, v, r) + .20 * (ns - .5); body = ss(1 + e / r, max(.05, 1 - e / r), rho)
        if d > 2.2:
            for _ in range(int(G.integers(0, 3))): a, q = G.uniform(0, 6.283), r * G.uniform(.55, .95); body = np.maximum(body, ss(1 + e / r, 1 - e / r, poly(uc - q * math.cos(a), v - q * math.sin(a), r * G.uniform(.30, .60))))
        lit = ss(.28, .95, (uc / r + 1) / 2 + (.55 * (ns - .5) if d > 1.5 else 0)) * G.uniform(.70, 1.0)
    if d > 2 and not el: body = body * (1 - .55 * ss(.72, 1.02, rho) * ss(.35, .62, p.noise(max(.5, d * .13), 2)))      # the rim crumbles, no clean cut
    tk = float(np.clip(.42 + .13 * d, .42, 1.0)); co = body * (.96 if d > 1.2 else .88); h = body * tk * (1 - .88 * lit); t = np.full_like(u, f)
    if d > 3: h = np.clip(h + body * .30 * (p.noise(d * .16, 2) - .5), 0, 1)
    if wet: B = [(r * G.uniform(-.2, 3.4), r * G.uniform(-.7, .7), r * G.uniform(.5, 1.15), G.uniform(1, 1.8), 0, G.uniform(.5, .9)) for _ in range(6)]; q = ss(.28, .52, p.balls(B) * (.45 + 1.1 * p.noise(1.6, 3))) * G.uniform(.08, .26) * (.2 + 1.3 * p.streak(5, .8)); h = np.where(co > q, h, .10); co = np.maximum(co, q)
    if Lt:
        k = np.clip(u / Lt, 0, 1); q = np.where(u > 0, ss(r * 1.05, r * .35, np.abs(v) / (1.02 - .6 * k)) * (1 - k) ** 1.7 * .20, 0)
        for _ in range(int(G.integers(2, 6))): kk = np.clip(u / (Lt * G.uniform(.25, 1)), 0, 1); q = np.maximum(q, np.where(u > 0, np.exp(-((v - G.uniform(-.75, .75) * r * (1 - .3 * kk)) / (G.uniform(.14, .42) * (1.05 - .5 * kk))) ** 2) * (1 - kk) ** .9 * G.uniform(.35, .9) * (.30 + .9 * p.along(1.7)), 0))
        h = np.where(co > q, h, .14); t = np.where((u > r) & (q > co), f + (u - r) / max(1.0, Lt / G.uniform(1.5, 5.0)), t); co = np.maximum(co, q)
        if creep: t = np.where(u > Lt * .45, np.maximum(t, f + 6 + (k - .45) / .55 * creep), t)
    if not el and (d >= 3.4 or (d >= 2.3 and G.random() < .35)): comet(sh, x, y, d, f, c_, way, G.uniform(4.0, 9.5))
    p.lay(co, h, t, c_, leave)
def comet(sh, x, y, d, f, col, way=None, k_=5.0, a=1.0):
    """what a wet clod does to the glass it hits: a dark damp foot under it, a tail of mud dragged up and outwards by the wind, streaky and torn, and a few satellites along it"""
    r, L = d / 2, d * k_; w_ = flow(x); w_ = (w_[0] * 1.35 + (way[0] if way else 0) * .5, w_[1] + (way[1] if way else 0) * .5); q_ = math.hypot(*w_); w_ = (w_[0] / q_, w_[1] / q_); p = Patch(sh, x, y, d * 1.3 + 1, L + d + 1, d * 1.5 + .10 * L + 1, w_)
    if not p.ok: return
    B = [(r * G.uniform(-.70, 3.2), r * G.uniform(-.80, .80), r * G.uniform(.22, .62), G.uniform(1, 2.4), 0, G.uniform(.5, 1)) for _ in range(15)]; g = p.noise(max(.9, d * .16), 4, .66); foot = ss(.33, .52, p.balls(B) * (.10 + 1.75 * g)) * G.uniform(.62, .88); k = np.clip(p.u / L, 0, 1); v = p.v - G.uniform(-.09, .09) * L * k * k - (p.along(d * 1.3) - .5) * d * .30 * k; hw = r * (1.02 - .78 * k ** .8) * (.72 + .56 * p.along(max(1.5, d * .5)))
    tail = np.where(p.u > -r * .2, ss(1.12, .50, np.abs(v) / np.maximum(hw, .08)) * (1 - k) ** .95 * (.14 + 1.05 * ss(.36, .66, p.streak(max(5, d * 3.4), max(.6, d * .12)))) * (.50 + .9 * g), 0) * .96; co = np.maximum(foot, tail) * a; p.lay(co, np.where(foot > tail, .80, .42 + .26 * (1 - k)), f + np.maximum(0, (p.u - r) / max(2.0, L / 5.0)), col * .82); fx, fy = p.f
    for _ in range(int(G.integers(3, 8))): q, vv = L * G.uniform(.15, 1.05), G.normal(0, r * .8); speck(sh, x + (q * fx + vv * fy) / 1000, y - (q * fy - vv * fx) / 1000, d * G.uniform(.08, .24), f + q / L * 4, tail=float(G.choice([0, 2.5, 5])), col=col, way=p.f)
def lump(sh, x, y, d, f):
    """a clod that stuck: a heap of facets with a crumbling edge, damp round its foot, its pieces beside it"""
    r, c_ = d / 2, earth(1.05); hh = G.uniform(1.7, 2.1); p = Patch(sh, x, y, d * 1.3, d * (hh + 2.4), d * 1.5)
    if not p.ok: return
    uc = (p.u + r) / hh - r; ns, nf = p.noise(d * .16, 4, .62), p.noise(1.2, 2); co = np.zeros_like(uc); h = np.zeros_like(uc)
    for i in range(int(G.integers(7, 12))): a, q = G.uniform(0, 6.283), r * .62 * math.sqrt(G.random()) * (i > 0); rr = r * (G.uniform(.55, .75) if i == 0 else G.uniform(.24, .52)); rho = poly(uc - q * math.cos(a), p.v - q * math.sin(a), rr) + .34 * (ns - .5); b = ss(1.05, .93, rho); face = np.clip(.5 + .5 * (uc - q * math.cos(a)) / rr, 0, 1); h = np.where(b > .5, np.clip(1.0 - .95 * ss(.25, .95, face * G.uniform(.6, 1.05) + .5 * (ns - .5)) + .35 * (nf - .5), .02, 1), h); co = np.maximum(co, b)
    B = [(r * G.uniform(-.9, 4.0), r * G.uniform(-.85, .85), r * G.uniform(.22, .60), G.uniform(1, 2.2), 0, G.uniform(.5, 1)) for _ in range(20)]; q = ss(.33, .52, p.balls(B) * (.10 + 1.75 * p.noise(2.2, 4, .66))) * .78 * (.35 + 1.0 * p.streak(9, 1.0)); h = np.where(co > q, h, .66); t = np.where((co < q) & (p.u > r), f + 1 + 5 * np.clip(p.u / (4 * r), 0, 1), f); co = np.maximum(co, q); comet(sh, x, y, d * .92, f, c_, None, G.uniform(4.5, 8.0)); p.lay(co, h, t, c_); fx, fy = p.f
    for _ in range(int(G.integers(26, 52))): a = G.normal(0, 1.2); q = r * (1.05 + 2.6 * G.random() ** 1.8); u, v = q * math.cos(a) * 1.4, q * math.sin(a); speck(sh, x + (u * fx + v * fy) / 1000, y - (u * fy - v * fx) / 1000, .5 + 3.8 * G.random() ** 2.4, f + G.uniform(0, .8), col=c_, leave=(G.uniform(330, 400) if G.random() < .10 else None))
def moon(sh, x, y, w, f, r, span, side):
    """a wet clod that did not stick: it burst and what was left of it slid up the glass with the wind, a long torn smear"""
    comet(sh, x, y, w * 1.15, f, earth(), None, r / w * 1.15); splat(sh, x, y, w * 1.5, f)
moons = np.zeros((VH, VW), np.float32)
def splat(sh, x, y, d, f, way=None):
    """a wet clod that burst at speed: a torn pool drawn out with the air, threads that start in every direction and bend into the wind, broken into beads, and a fan of droplets behind it. Never a star"""
    rad, el, c_ = d / 2, G.uniform(1.15, 1.7), earth(.95); B = [(rad * (.18 + q * math.cos(a) * el * .62), rad * q * math.sin(a) * .60, rad * G.uniform(.17, .42), G.uniform(1, 1.5), 0, G.uniform(.45, 1)) for a, q in zip(G.uniform(0, 6.283, 20), np.sqrt(G.random(20)))]
    B += [(rad * .82 * el * math.cos(a), rad * .80 * math.sin(a), rad * G.uniform(.04, .15), 1.4, a, .9) for a in G.uniform(0, 6.283, G.integers(12, 24))]
    for _ in range(int(G.integers(12, 26))):
        a = G.normal(0, 1.05); L, r0, s, an = rad * (.35 + 3.3 * G.random() ** 1.6 * (.30 + .70 * max(0, math.cos(a)))), rad * G.uniform(.035, .11), 0.0, a; u, v = rad * .72 * el * math.cos(a), rad * .72 * math.sin(a)
        while s < L:
            st = r0 * G.uniform(.7, 1.7); an *= math.exp(-1.5 * st / rad); u += st * math.cos(an); v += st * math.sin(an); s += st
            if G.random() < .80 - .45 * s / L: B.append((u, v, r0 * (1 - .5 * s / L) * G.uniform(.65, 1.3), G.uniform(1, 2), an, .9))
        B.append((u, v, r0 * G.uniform(.7, 1.35), 1.3, an, 1))
    Ls = rad * G.uniform(5, 12); p = Patch(sh, x, y, rad * 2 + 2, max(rad * 5.2, Ls + rad) + 2, rad * 3.2 + 2, way)
    if not p.ok: return
    F = p.balls(B); n1, n2, n3 = p.noise(1.5), p.noise(max(2.0, rad * .35)), p.noise(.7, 2); co = ss(.25, .49, F * (.62 + .76 * n1)); h = co * np.clip(.10 + .50 * ss(.55, 2.3, F) * (.5 + n2) + .55 * ss(.56, .74, n2) * ss(.5, 1.2, F) + .20 * (n3 - .5), 0, 1); co = co * np.clip(.50 + .32 * ss(.4, 1.5, F) + .55 * (n2 - .35), .25, .97); t = f + np.clip((p.u - rad) / (rad * 4), 0, 1) * 1.6
    k = np.clip(p.u / Ls, 0, 1); q = np.where(p.u > 0, ss(1.08, .55, np.abs(p.v) / (rad * (.95 - .45 * k))) * (1 - k) ** 1.3 * ss(.32, .68, p.streak(rad * 4, 1.1)) * .80, 0); t = np.where(q > co, f + 1 + 6 * k, t); h = np.where(q > co, .40, h); co = np.maximum(co, q); p.lay(co, h, t, c_); fx, fy = p.f
    for _ in range(int(G.integers(40, 90))):      # droplets: small and far, or larger and near, each drawn out along its own flight
        a = G.normal(0, .75); q = rad * (1.15 + 6.5 * G.random() ** 1.7 * (.25 + .75 * max(0, math.cos(a)))); a *= .45 + .55 * math.exp(-.35 * q / rad); u, v = q * math.cos(a), q * math.sin(a); dd = .5 + 3.2 * G.random() ** 2.6 * math.exp(-.12 * q / rad); speck(sh, x + (u * fx + v * fy) / 1000, y - (u * fy - v * fx) / 1000, dd, f + G.uniform(0, 1.2), tail=float(G.choice([0, 0, 2.5, 6.0])), col=c_, el=G.uniform(1, 2.6), an=a, way=p.f)
    for _ in range(int(G.integers(6, 18))): a, q = G.uniform(0, 6.283), rad * .95 * math.sqrt(G.random()); speck(sh, x + q * math.cos(a) / 1000, y + q * math.sin(a) / 1000, G.uniform(.9, 1 + rad * .28), f, leave=(G.uniform(339, 345) if G.random() < .16 else None), col=c_)
def smear(sh, x, y, d, f, L, a):
    """dust or thin mud that met a damp spot and was wiped up the glass by the air: translucent, streaky, a denser torn front edge"""
    p = Patch(sh, x, y, d, L + d, d * 1.5)
    if not p.ok: return
    k = np.clip(p.u / L, 0, 1); wob = (p.along(14) - .5) * d * .35 * k; hw = d / 2 * (1 - .70 * k ** 1.3) * (.65 + .7 * p.along(6)); v = p.v - wob; g = p.noise(3.0); body = ss(hw + .9, hw - .9, np.abs(v)) * ss(-d * .42, -d * .12, p.u - .35 * np.abs(v) + (g - .5) * d * .5); co = body * (1 - k) ** .85 * (.10 + .95 * ss(.36, .68, p.streak(26, .9))) * (.45 + .9 * g) * a; edge = body * ss(d * .10, -d * .10, p.u - .35 * np.abs(v)) * .30 * ss(.35, .65, g); co = np.maximum(co, edge); p.lay(co, .22 + .26 * co, f + k * 7, earth(1.1))
def blade(sh, x, y, w, f, L, turn, dry):
    """grass: flat, tapered, bent, with a midrib"""
    p = Patch(sh, x, y, L * .6 + 1, L * .6 + 1, L * .6 + 1)
    if not p.ok: return
    ca, sa, bend = math.cos(turn), math.sin(turn), G.uniform(-.35, .35); base = (np.array((.075, .095, .024)) * (1 - dry) + np.array((.205, .165, .075)) * dry) * G.uniform(.7, 1.2); a, b = p.u * ca + p.v * sa, -p.u * sa + p.v * ca; k = np.clip(a / L + .5, 0, 1); b = b - bend * L * (k - .5) ** 2 * 2; ww = w / 2 * np.clip(np.minimum(k * 9, (1 - k) ** .7 * 1.6), 0, 1); co = ss(ww + .12, ww - .12, np.abs(b)) * (np.abs(a) < L / 2); rib = np.exp(-(b / .16) ** 2); p.lay(co * .97, co * (.40 + .25 * rib), f, base * (1 + .35 * rib)[..., None] * (.65 + .7 * p.noise(4))[..., None])
def stain(sh, x, y, d, f, way=None):
    """a drop of muddy water: no body, only a soft brown film and the smear the wind draws out of it"""
    w, L = d * G.uniform(.9, 1.7), d * G.uniform(2.0, 11.0); f_ = flow(x); w_ = (f_[0] * 1.35 + (way[0] if way else 0) * .4, f_[1] + (way[1] if way else 0) * .4); q = math.hypot(*w_); p = Patch(sh, x, y, w + 1.5, L + w + 1, w + .08 * L + 1.5, (w_[0] / q, w_[1] / q))
    if not p.ok: return
    g = p.noise(max(1.0, d * .4), 3); k = np.clip(p.u / L, 0, 1); v = p.v - G.uniform(-.07, .07) * L * k * k; co = np.maximum(ss(1.5, .35, np.hypot(p.u / 1.3, p.v) / (w * .55) + .9 * (g - .5)), np.where(p.u > 0, ss(1.35, .25, np.abs(v) / (w * .5 * (1 - k) ** .7 + .12)) * (1 - k) ** .9 * (.35 + .9 * ss(.34, .68, p.streak(max(5, d * 3), max(.8, d * .2)))), 0)) * G.uniform(.14, .40) * (.55 + .8 * g); p.lay(co, .10 + .10 * co, f + 1.5 * k + np.maximum(0, (k - .5) / .5) ** 1.5 * G.uniform(8, 20), earth(1.12))
def mud(sh, x, y, D, f, way=None, sat=True):
    """a real splat. Wet earth that burst on the glass: a soft translucent halo of muddy water, a ragged thin centre with only a few thick crumbs left in it, two to four tails of unequal length that the wind drags up and outwards, and droplets thrown ahead of them.
    The tails land with the clod for a good half of their length, the rest creeps on for half a second to a second and then stands"""
    EL = 1.9      # the lens sees the pane at 17 degrees: what shall look like a splat must be drawn out up the glass, as wet mud at 200 km/h is anyway
    ST = lambda Q: [(a * EL, b, c, d_ * EL, e_ * .35, w) for a, b, c, d_, e_, w in Q]; r, c_ = D / 2, earth(.60); f_ = flow(x); w_ = (f_[0] * 1.30 + (way[0] if way else 0) * .35, f_[1] + (way[1] if way else 0) * .35); q = math.hypot(*w_); w_ = (w_[0] / q, w_[1] / q); Ls = D * (G.uniform(4.5, 8.0) if D > 22 else G.uniform(6, 13) if D > 9 else G.uniform(6, 14)); p = Patch(sh, x, y, D * 2.2 + 3, max(Ls + D, D * 3.4) + 3, D * 1.45 + .10 * Ls + 3, w_)
    if not p.ok: return
    u, v = p.u, p.v; g1, g2, g3 = p.noise(max(1.1, D * .09), 4, .64), p.noise(max(2.4, D * .30), 3), p.noise(max(.8, D * .035), 2)
    halo = ss(1.75, .75, np.hypot((u - .30 * r * EL) / (1.30 * EL), v) / r + 1.25 * (g2 - .5)) * G.uniform(.36, .56) * (.40 + 1.0 * g1)
    B = [(r * (.10 + s_ * math.cos(a) * .95), r * s_ * math.sin(a) * .72, r * G.uniform(.10, .34), G.uniform(1, 2.0), G.normal(0, .35), G.uniform(.4, 1)) for a, s_ in zip(G.uniform(0, 6.283, 24), np.sqrt(G.random(24)))]
    for _ in range(int(G.integers(5, 13)) if D > 8 else 3):      # threads thrown out at the rim, bent round by the wind, broken into beads
        a = G.normal(0, 1.15); L_, r0, s_, an = r * (.30 + 2.4 * G.random() ** 1.7 * (.25 + .75 * max(0, math.cos(a)))), r * G.uniform(.03, .085), 0.0, a; uu, vv = r * .78 * math.cos(a), r * .62 * math.sin(a)
        while s_ < L_:
            st = max(.35, r0) * G.uniform(.8, 1.9); an *= math.exp(-1.7 * st / r); uu += st * math.cos(an); vv += st * math.sin(an); s_ += st
            if G.random() < .74 - .4 * s_ / L_: B.append((uu, vv, r0 * (1 - .5 * s_ / L_) * G.uniform(.7, 1.4), G.uniform(1, 2.4), an, .9))
    body = ss(.18, .56, p.balls(ST(B)) * (.34 + 1.34 * g1)) * (.66 + .32 * ss(.32, .70, g2)) * (1 - .30 * ss(.56, .34, g3)); p.F = np.zeros_like(u); nc = int(np.clip(D * .32, 2, 13)); core = ss(.28, .60, p.balls(ST([(r * (.05 + .62 * s_ * math.cos(a)), r * .55 * s_ * math.sin(a), max(.5, r * G.uniform(.07, .22)), G.uniform(1, 1.7), 0, 1) for a, s_ in zip(G.uniform(0, 6.283, nc), np.sqrt(G.random(nc)))])) * (.55 + .9 * g3)) * .94
    tail = np.zeros_like(u)
    for j in range(1 if D < 6 else int(G.integers(2, 5))):
        Lj, wj, off = Ls * (1 if j == 0 else G.uniform(.30, .80)), r * (.90 if j == 0 else G.uniform(.16, .42)), 0 if j == 0 else r * G.uniform(-.62, .62); k = np.clip(u / Lj, 0, 1); prof = wj * (1 - k) ** .72 * (.72 + .56 * p.along(max(2, D * .5))) + .10; q = np.where(u > -r * .15, ss(1.40, .20, np.abs(v - off - G.uniform(-.08, .08) * Lj * k * k) / prof) * (1 - k) ** .80 * (.18 + .98 * ss(.35, .67, p.streak(max(6, D * 3.0), max(.85, D * .075)))) * (.55 + .80 * g2), 0) * G.uniform(.70, .95); tail = np.maximum(tail, q)
    co = 1 - (1 - np.clip(halo, 0, 1)) * (1 - np.clip(tail, 0, 1)) * (1 - np.clip(body, 0, 1)) * (1 - core); th = (.16 * halo + .44 * tail + body * (.54 + .34 * g1) + .92 * core * (1 - .55 * ss(.45, .95, .5 + .5 * v * 0 + (g3 - .5)))) / (halo + tail + body + core + 1e-5); k0 = np.clip((u - r * EL) / Ls, 0, 1); p.lay(co, th, f + (2.6 * np.clip(np.hypot(u / EL, v) / r / 1.45 - .12, 0, 1) if "reel" in ARG and D > 6 else 0) + 2.2 * np.minimum(k0 / .55, 1) + np.maximum(0, (k0 - .55) / .45) ** 1.5 * G.uniform(12, 25), c_)
    if not sat: return
    fx, fy = p.f
    for _ in range(int(9 + 2.4 * D ** .9)):
        a = G.normal(0, .85); q = r * (1.05 + 3.8 * G.random() ** 1.7 * (.30 + .70 * max(0, math.cos(a)))); a *= .5 + .5 * math.exp(-.35 * q / r); uu, vv = q * math.cos(a), q * math.sin(a); dd = float(np.clip(.45 * (1 - G.random()) ** (-1 / 1.6), .45, max(.8, D * .13))); (stain if G.random() < .45 and dd > .8 else speck)(sh, x + (uu * fx + vv * fy) / 1000, y - (uu * fy - vv * fx) / 1000, dd, f + G.uniform(0, 1.2), way=p.f)
wash = np.zeros((VH, VW), np.float32)
from cockpit_water import lanes      # the drops that run up through the mud: where, when, how wide
def lane_map():
    from scipy.spatial import cKDTree
    A, T, B = np.zeros((VH, VW), np.float32), np.full((VH, VW), 255, np.float32), np.zeros((VH, VW), np.float32); kv = VW / ((X1 - X0) * 1000)
    for q in lanes():
        s = np.r_[0, np.cumsum(np.hypot(np.diff(q["x"]), np.diff(q["y"])))] * 1000; t = np.arange(0, s[-1], .4); X, Y, F_, Wd = (np.interp(t, s, q[k]) for k in ("x", "y", "f", "w")); px, py = (X - X0) * 1000 * kv, (Y1 - Y) * 1000 * kv; m = int(9 * kv); a, b, c, d = max(0, int(px.min()) - m), min(VW, int(px.max()) + m), max(0, int(py.min()) - m), min(VH, int(py.max()) + m); yy, xx = np.mgrid[c:d, a:b]; D, I = cKDTree(np.c_[px, py]).query(np.c_[xx.ravel() + .5, yy.ravel() + .5], distance_upper_bound=m); ok = np.isfinite(D); I = np.where(ok, I, 0); D = np.where(ok, D / kv, 99).reshape(yy.shape); I = I.reshape(yy.shape); w = Wd[I] * (.72 + .56 * np.interp(I * .4, np.arange(0, s[-1] + 6, 3.0), G.random(len(np.arange(0, s[-1] + 6, 3.0))))) / 2; g = nz(*yy.shape, yy.shape[0] / kv / 2.2, yy.shape[1] / kv / 2.2, 2); w = w * 2.3; al = ss(w + 1.5, w - 1.3, D + 1.6 * (g - .5)) * (.46 + .22 * ss(.3, .7, g)); rim = np.exp(-((D - w - .35) / .55) ** 2) * ss(.38, .66, g) * .8; S = np.s_[c:d, a:b]; new = np.maximum(al, rim) > .03; T[S] = np.where(new, np.minimum(T[S], np.clip((F_[I] - F0) / STEP, 0, 254)), T[S]); A[S] = np.maximum(A[S], al); B[S] = np.maximum(B[S], rim)
    return A, T, B
def drop(sh, x, y, d, f, L, dur):
    """a drop dragged up through the dust: a ragged, half clean lane, a little mud left in broken lines beside it and as a thin crescent where it stopped"""
    p = Patch(sh, x, y, d + 1, L + d + 1, d * 1.6 + .12 * L + 2)
    if not p.ok: return
    kn = np.linspace(-.2, 1.2, 9); pt = np.cumsum(G.normal(0, .035 * L, 9)); pt -= np.interp(0, kn, pt); mid = lambda k: np.interp(k, kn, pt); k = p.u / L; w = d / 2 * (.45 + .75 * p.along(5)) * (1 - .35 * np.clip(k, 0, 1)); b = p.v - mid(k); on = (k > 0) & (k < 1); rim = np.exp(-((np.abs(b) - w) / .24) ** 2) * on * .55 * ss(.45, .70, p.streak(9, 2.2)); q = np.hypot((p.u - L) / 1.3, b); head = np.exp(-((q - d * .42) / .30) ** 2) * (p.u > L) * .45 * (.4 + .8 * p.noise(2)); co = np.maximum(rim, head); p.lay(co, .22, f + np.clip(k, 0, 1) * dur, earth(1.2)); fx, fy = flow(x); kv = VW / ((X1 - X0) * 1000); m = np.zeros_like(wash); P = [(((x - X0) * 1000 + q * L * fx + float(mid(q)) * fy) * kv, ((Y1 - y) * 1000 + q * L * fy - float(mid(q)) * fx) * kv) for q in np.linspace(0, 1, 24)]
    for i in range(23): cv2.line(m, tuple(np.int32(np.array(P[i]) * 16)), tuple(np.int32(np.array(P[i + 1]) * 16)), float(np.clip(1.05 - .035 * i + G.normal(0, .2), .1, 1)), max(1, round(d * kv * G.uniform(.45, 1.05))), cv2.LINE_AA, 4)
    np.maximum(wash, cv2.GaussianBlur(m, (0, 0), .9), out=wash)
def main():
    out, hits, ev = sys.argv[1], json.load(open(sys.argv[2])), json.load(open(sys.argv[3])); hits = hits.get("hits", hits); E = plan(hits, ev); sec = lambda f: round((f - 1) / 25, 3)
    if "hits" in ARG:
        big = [[sec(e["f"]), round(e["x"], 3), round(e["y"], 3), round((e["d"] / 1.48 if e["k"] == "splat" else e.get("L", 0) if e["k"] == "blade" else e["d"]) / 1000, 4), dict(splat=0, lump=0, moon=0, speck=1, blade=2)[e["k"]]] for e in E if e["k"] in ("splat", "lump", "moon") or (e["k"] == "speck" and e["d"] >= 3) or (e["k"] == "blade" and e["L"] >= 14)]; fine = [e for e in E if e["k"] == "speck" and e["d"] < 3]; fr = sorted({int(e["f"]) for e in fine})
        json.dump(dict(note="what lands on the windscreen in revision 2, made by scripts/cockpit_dirttex.py from the same list that paints it. hits: [t s, x, y (car metres), size (metres: clod diameter, grit diameter, length of a blade), kind 0 clod / 1 grit / 2 grass], everything from 3 mm up. rain: finer specks per film frame [t s, number, mean x, sum of d^3 in mm3]", hits=sorted(big), rain=[[sec(f), len(q), round(float(np.mean([e["x"] for e in q])), 3), round(sum(e["d"] ** 3 for e in q), 1)] for f in fr for q in [[e for e in fine if int(e["f"]) == f]]]), open(ARG["hits"], "w"), indent=0); print("HITS", len(big), {k: sum(b[4] == k for b in big) for k in (0, 1, 2)}, "fine", len(fine))
    if ARG.get("planonly"): return
    os.makedirs(out, exist_ok=True); sh = Sheet(); n = {}; F = dict(drop=drop, smear=smear, speck=speck, splat=splat, blade=blade, lump=lump, moon=moon)
    # revision 4. The list of hits stays as it is, only what is painted at a hit changes: the clods become real splats whose sizes follow a power law (58 mm, 39, 31, 26 ... down to 4), three of five hard chips dissolve into the film
    U = np.random.default_rng(77); big = sorted([e for e in E if e["k"] in ("splat", "lump", "moon")], key=lambda e: -(e["d"] * (1.5 if e["k"] == "lump" else 1.0) * (1 - .55 * float(drv(e["x"], e["y"])) - .50 * float(por(e["x"], e["y"]))))); rank = {id(e): i + 1 for i, e in enumerate(big)}
    for e in E:
        k, x, y, d, f = (e[q] for q in ("k", "x", "y", "d", "f")); rest = {q: v for q, v in e.items() if q not in "kfxyd"}
        if id(e) in rank: i = rank[id(e)]; D_ = (58 * i ** -.40 if i <= 38 else 13.5 * (i / 38) ** -1.6) * U.uniform(.88, 1.12) * (1 - .35 * float(por(x, y))); mud(sh, x, y, float(D_), f, e.get("way")); k = "mud"
        elif k == "speck" and d >= 1.25:
            q = U.random()
            if q < .60: k = "gone"
            else: speck(sh, x, y, d * (1.0 if d < 5 else .82), f, **rest)
            if q < .44: stain(sh, x, y, min(d * 1.25, 9.0), f, e.get("way")); k = "stain"
        else: F[k](sh, x, y, d, f, **rest)
        n[k] = n.get(k, 0) + 1
    soft = .42 * K      # nothing on a wet windscreen has a cut edge
    for a_ in (sh.C, sh.B): cv2.GaussianBlur(a_, (0, 0), soft, dst=a_)
    # ---------- the dust itself: eight puffs that cross the pane from the right, each with streaks and clots of its own
    cxs, share = (.62, .50, .34, .40, .16, .02, -.18, .10), (.11, .13, .15, .13, .17, .13, .11, .07); WG = [np.exp(-.5 * ((vx - c) / .30) ** 2) + .30 for c in cxs]; tot = sum(s * w for s, w in zip(share, WG)); wash_ = (1 - .72 * wash) * (1 - .80 * moons); L_ = []
    grain = cv2.GaussianBlur(G.random((VH, VW)).astype(np.float32), (0, 0), .6); grain = 1 + 1.1 * (grain - grain.mean()); warp = ((vx * 1000 - .25 * vx * 1000 * (vy - 1) - X0 * 1000) / 1708.2 * VW).astype(np.float32); rows = np.mgrid[0:VH, 0:VW][0].astype(np.float32)
    stk = lambda cy, cx, o=4, g=.66: cv2.remap(nz(VH, VW, cy, cx, o, g), warp, rows, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT); lane, fine_, patch_ = stk(1.6, 26, 3), stk(3.0, 120, 3), nz(VH, VW, 5, 11, 4, .62); hair = stk(1.6, 330, 2); cloud_ = nz(VH, VW, 3.4, 6.5, 4, .60); base = (.22 + 1.70 * ss(.36, .66, lane)) * (.50 + 1.05 * ss(.30, .70, fine_)) * (.66 + .68 * ss(.25, .75, hair)) * (.34 + 1.45 * ss(.34, .66, patch_)) * (.30 + 1.60 * ss(.38, .64, cloud_)); base = base ** .66; base = .10 + .90 * base / base.mean(); scr = np.ones_like(vx)
    for x, y, L, w, k in ((.300, .840, 300, 40, .85), (.475, .690, 210, 26, .80), (.115, .760, 250, 34, .75), (.170, 1.080, 190, 30, .70), (.420, 1.060, 170, 22, .75), (.610, .900, 150, 17, .70), (-.130, .840, 260, 36, .60), (-.480, .800, 230, 32, .60)): fx, fy = flow(x); u, v = (vx - x) * 1000 * fx + (y - vy) * 1000 * fy, (vx - x) * 1000 * fy - (y - vy) * 1000 * fx; q = u / L; wd = w * np.clip(1 - np.abs(q) ** 2.2, 0, 1) ** .5 * (.70 + .60 * stk(3, 150, 2)); scr *= 1 - k * ss(1.35, .55, np.abs(v) / np.maximum(wd, .1)) * (np.abs(q) < 1)      # all puffs lie on the same glass: where the air scrubs it stays thin, so the lanes add up instead of averaging out
    for s, w in zip(share, WG): bg, md = nz(VH, VW, 3.2, 8, 3), nz(VH, VW, 11, 26, 4, .64); L_.append(TV * scr * s * w / tot * base * (.40 + 1.25 * ss(.36, .68, bg)) * (.60 + .80 * ss(.32, .70, md)))
    for e in [e for e in E if e["k"] == "splat"]:      # every clod that bursts also blows muddy mist up the glass behind it
        x, y, rad = e["x"], e["y"], e["d"] / 2; fx, fy = e["way"]; dx_, dy_ = (vx - x) * 1000, (y - vy) * 1000; u, v = dx_ * fx + dy_ * fy, dx_ * fy - dy_ * fx; Lf, sp_ = rad * G.uniform(7, 15), G.uniform(.26, .48); an = np.arctan2(v, np.maximum(u + rad * 1.2, 1e-3)); rn = cv2.GaussianBlur(G.random((3, 420)).astype(np.float32), (0, 0), 1.6)[1]; rn = (rn - rn.min()) / (np.ptp(rn) + 1e-6); ray = np.interp(an, np.linspace(-1.3, 1.3, 420), rn); far = Lf * (.55 + .9 * np.interp(an, np.linspace(-1.3, 1.3, 40), G.random(40))); q = np.where(u > -rad, np.exp(-.5 * (an / sp_) ** 2) * (1 - np.clip(u / far, 0, 1)) ** 1.5 * ss(-rad, rad * .3, u) * (.45 + 1.0 * ray), 0) * (.12 + .011 * rad) * G.uniform(.6, 1.3); L_[int(np.argmin([abs(e["f"] + .6 - t) for t in TT]))] += q * (1 - .35 * por(vx, vy))
    L_ = [np.clip(q * grain * wash_ / VMAX, 0, 1) for q in L_]; L_.append(np.clip(.15 + .75 * nz(VH, VW, 9, 14, 4) + .25 * (G.random((VH, VW)).astype(np.float32) - .5), 0, 1)); k3 = np.ones((3, 3), np.uint8); un = sh.C < .02; T, lv = sh.T.copy(), sh.L.copy()
    for _ in range(7): T, lv = np.where(un, cv2.erode(T, k3), T), np.where(un, cv2.erode(lv, k3), lv)
    q8 = lambda a: np.uint8(np.clip(a, 0, 255) + .5); srgb = lambda a: np.where(a <= .0031308, a * 12.92, 1.055 * np.clip(a, 1e-9, None) ** (1 / 2.4) - .055)
    cv2.imwrite(out + "/dirt_dat.png", np.dstack([q8(sh.B * 255), q8(T), q8(sh.C * 255), q8(lv)]), [cv2.IMWRITE_PNG_COMPRESSION, 6]); cv2.imwrite(out + "/dirt_col.png", q8(255 * srgb(cv2.resize(sh.col, (W // 2, H // 2), interpolation=cv2.INTER_AREA)))[..., ::-1])
    A_, T_, B_ = lane_map(); cv2.imwrite(out + "/dirt_lane.png", np.dstack([q8(255 * B_), q8(T_), q8(255 * A_)]))
    for i in range(3): cv2.imwrite(out + f"/dirt_veil{i}.png", np.dstack([q8(255 * L_[i * 3 + j]) for j in (2, 1, 0)]))
    s_ = sum(L_[:8]) * VMAX; mean = lambda m: float(s_[m].mean()); print("DT", n, "| cover %.3f of the pane" % float(sh.C.mean()), "| dust depth: mean %.3f, right half %.3f, in front of the driver %.3f, where the Porsche is seen %.3f, cowl corner right %.3f" % (s_.mean(), mean(vx > 0), mean((abs(vx + .34) < .1) & (abs(vy - 1.02) < .1)), mean((abs(vx - .17) < .08) & (abs(vy - .98) < .1)), mean((vx > .6) & (vy > 1.0) & (vy < 1.2))))
if __name__ == "__main__": main()
