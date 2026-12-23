"""Bake road control maps (UDIM 1001-1010, 140 m each) + kerb/gutter textures -> assets/world/baked"""
import numpy as np, os, cv2, sys, urllib.request
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from PIL import Image, ImageDraw, ImageFont
R = os.path.expanduser("~/ring"); G = R + "/geo"; O = R + "/assets/world/baked"; os.makedirs(O, exist_ok=True); g = dict(np.load(G + "/w_geo.npz")); S0, TL, NX, NY, WD = 3290., 140., 8192, 576, 9.2
def vn(x, y, sx, sy, seed, oct=4, gain=.5):
    out = 0; amp = 1; tot = 0
    for o in range(oct):
        r = np.random.default_rng(seed * 17 + o).random((512, 512)).astype(np.float32); u, v = ((x / sx + 40) * 2 ** o) % 511, ((y / sy + 60) * 2 ** o + 37.3 * o) % 511; i, j = u.astype(np.int32), v.astype(np.int32); a, b = u - i, v - j; a = a * a * (3 - 2 * a); b = b * b * (3 - 2 * b)
        i2, j2 = (i + 1) % 511, (j + 1) % 511; out = out + amp * (r[j, i] * (1 - a) * (1 - b) + r[j, i2] * a * (1 - b) + r[j2, i] * (1 - a) * b + r[j2, i2] * a * b); tot += amp; amp *= gain      # periodic lattice: no step where it wraps
    return out / tot
ss = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
S = g["S"]
# measured reflectance of the asphalt -> tone
P = np.load(G + "/w_strip_pts_ext.npz")["A"]; q = np.load(G + "/w_pts_sd_ext.npz"); s, d = q["s"].astype(float), q["d"].astype(float); m = (P[:, 5] == 2) & (np.abs(d) < 3.6) & (s > 3285) & (s < 4695); nb = (int(1410 / .5), 72); k = ((s[m] - 3285) / .5).astype(int).clip(0, nb[0] - 1) * nb[1] + ((d[m] + 3.6) / .1).astype(int).clip(0, 71)
c = np.bincount(k, minlength=nb[0] * nb[1]).reshape(nb).astype(float); v = np.bincount(k, weights=P[m, 6].astype(float), minlength=nb[0] * nb[1]).reshape(nb); rf = gaussian_filter(v, (1.6, 2.5)) / np.maximum(gaussian_filter(c, (1.6, 2.5)), 1e-3); print("asphalt reflectance dB", np.percentile(rf, [2, 50, 98]).round(1)); rfm = np.median(rf)
# car paths -> lateral offsets
an = np.load(R + "/out/anim.npz"); path = {}
for c_ in ("ego", "lead"):
    px, py, ps = an[c_ + "_x"], an[c_ + "_y"], an[c_ + "_s"]; X, Y, TX, TY = [np.interp(ps, S, g[n]) for n in ("x", "y", "tx", "ty")]; off = (py - Y) * TX - (px - X) * TY; path[c_] = gaussian_filter1d(np.interp(S, ps, off, left=off[0], right=off[-1]), 20)
print("racing line offset range", path["lead"].min().round(2), path["lead"].max().round(2)); line = .5 * (path["ego"] + path["lead"])
FD = R + "/assets/world/fonts"; FN = {k: f"{FD}/{k}.ttf" for k in ("marker", "rock", "brush", "grace", "gochi")}; rng = np.random.default_rng(5)
# ---- evidence (laser reflectance 2025 + orthophoto 2023, see world_survey.py): full-width joints, tone per section, repairs, paired survey ticks at the marshal posts
joints = [3305.7, 4055.0, 4233.0, 4249.7, 4321.7, 4445.0]; SEC = ((3290, 1.08), (3305.7, .98), (4055.0, .93), (4233.0, .97), (4249.7, 1.10), (4321.7, .76), (4445.0, 1.10), (4700, 1.10)); patches = [(3302.6, 3.1, -3.75, 1.5, -.16), (3936.8, 9.2, -3.75, 1.95, -.15), (4243.4, 6.3, -.6, 4.3, -.11)]; ticks = (3421.0, 3634.5, 3834.0, 4007.4, 4199.0)
snakes = [(rng.uniform(3300, 4680), rng.uniform(-3, 3), rng.uniform(4, 18), rng.uniform(-.22, .22), rng.integers(1e6)) for _ in range(17)]
# ---- tyre marks: (s0, s1, offset at start, offset at end, darkness) relative to the driven line; three real braking zones, plus a few slides that leave the line
SK = [(a, a + rng.uniform(28, 75), rng.normal() * .85, rng.normal() * .30, rng.uniform(.25, .85)) for lo, hi, n in ((3900, 3965, 9), (4082, 4165, 15), (4244, 4292, 17), (3425, 3462, 4), (4395, 4460, 8)) for a in rng.uniform(lo, hi, n)]
SL = [(4186, 4238, 1.6, -3.4, .8), (4214, 4262, .4, -3.8, .6), (4128, 4172, -3.9, -1.2, .5), (4296, 4338, -1.8, 3.6, .75), (4312, 4350, -.6, 3.8, .55), (3486, 3531, 1.3, -3.5, .45), (4030, 4078, .2, -3.9, .4)]
WORDS = "TINO|KALLE|JONAS|MIA|LEA|BENNI|UWE|OPA|KIRA|NICO|MARIE|LUKAS|WILLI|JAN+EVA|S+M|EIFEL|RING|GAS!|VOLLGAS|HATZE|24h|MOIN|SERVUS|HOPP|CAMP 7|GRILL|BIER|WURST|FUX|NL|DK|LOVE|HEIZER|TEAM BLAU|ADI|TOM|OLE|PIA|ZOE|FINN|DIRK|7:59|2019|2022|NORDI|SVEN|HOLGI|MUCKE|GO GO|PROST".split("|")
def zone(s): return np.interp(s, [3290, 3640, 3990, 4085, 4095, 4122, 4160, 4175, 4245, 4260, 4322, 4332, 4500, 4520, 4690], [.10, .30, .30, .5, 3., 3., 1., 5.5, 6., 1.5, 3., 24., 24., 12., 12.]) / 40.          # items per metre: sparse on the plunge, dense at Adenauer Forst
gs = np.arange(3292, 4688, .25); cum = np.cumsum(zone(gs) * .25); GR = []; gr_ = np.random.default_rng(77)
for v in np.arange(.5, cum[-1], 1.): s_ = float(np.interp(v + gr_.uniform(-.45, .45), cum, gs)); GR.append((s_, gr_.uniform(-3.5, 3.0), "word" if gr_.random() < .74 else gr_.choice(["heart", "arrow", "smile", "line", "blob", "star"]), gr_.choice(WORDS), gr_.choice(list(FN)), gr_.uniform(.7, 2.1), gr_.uniform(1.4, 5.2), gr_.choice([0, 0, 0, 1, 2, 3]), min(.96, gr_.uniform(.10, .55) if gr_.random() < .55 or s_ < 4085 else .72 * gr_.uniform(.6, .97)), gr_.random(), gr_.integers(1e6)))
GR = [it_ for it_ in GR if not (it_[9] >= .86 and int((it_[9] - .86) / .0351) % 4 == 0)]      # no red road paint: in motion blur it reads as a pink smear without a source
GR += [(4384.6, .6, "target", "", "", 5.2, 6.2, 0, .55, 0, 1), (4424.7, -3.2, "bars", "", "", 6.6, 3.9, 0, .50, 0, 2), (4372.4, 1.0, "word", "FUX", "marker", 2.9, 3.6, 0, .72, 0, 3), (4478.2, -3.8, "word", "EIFEL", "marker", 3.2, 3.8, 0, .85, 0, 4), (4106.5, -2.2, "word", "GO!", "brush", 2.3, 6.5, 0, .22, 0, 5), (4196.0, -3.3, "word", "HATZE", "marker", 2.8, 7.5, 0, .46, 0, 6), (4216.0, -2.9, "word", "RING", "brush", 2.6, 8.0, 0, .50, 0, 7), (4338.0, -2.6, "word", "ADI", "marker", 3.0, 5.0, 0, .50, 0, 8), (4349.0, -.4, "word", "VOLLGAS", "brush", 3.8, 6.0, 0, .46, 0, 9)]
def shape(kind, t, font, w, l, o, seed):          # -> mask[d increasing, s increasing] in road pixels; o: 0 reads for the driver, 1 from the right bank, 2 from the left bank, 3 looking back
    nj, ni = max(8, int(w / (WD / NY))), max(8, int(l / (TL / NX)))
    if kind == "word":
        F = ImageFont.truetype(FN[font], 200); bb = F.getbbox(t); im = Image.new("L", (bb[2] - bb[0] + 44, bb[3] - bb[1] + 44)); ImageDraw.Draw(im).text((22 - bb[0], 22 - bb[1]), t, fill=255, font=F, stroke_width={"rock": 5, "grace": 7, "gochi": 6, "brush": 3}.get(font, 1), stroke_fill=255); a = np.asarray(im, np.float32) / 255; a = {0: lambda q: q[::-1, ::-1].T, 1: lambda q: q[::-1], 2: lambda q: q[:, ::-1], 3: lambda q: q.T}[o](a); return cv2.resize(np.ascontiguousarray(a), (ni, nj), interpolation=cv2.INTER_AREA)
    v, u = np.meshgrid((np.arange(nj) + .5) / nj * 2 - 1, (np.arange(ni) + .5) / ni * 2 - 1, indexing="ij"); r = np.hypot(u, v); q = np.random.default_rng(seed); L_ = lambda e, th: ss(th - np.abs(e), 0, .035)
    if kind in ("heart", "arrow", "smile", "star"):      # brush strokes of one width in metres; x across the road, y along it
        cv = np.zeros((nj, ni), np.uint8); px = lambda P: np.stack([(np.asarray(P)[:, 1] * .43 + .5) * ni, (.5 - np.asarray(P)[:, 0] * .43) * nj], 1).round().astype(np.int32); th = max(3, int(q.uniform(.10, .16) / (WD / NY))); a_ = np.linspace(0, 2 * np.pi, 60)
        if kind == "heart": st_ = [np.c_[np.sin(a_) ** 3, (13 * np.cos(a_) - 5 * np.cos(2 * a_) - 2 * np.cos(3 * a_) - np.cos(4 * a_) + 2.5) / 14.5]]
        elif kind == "arrow": st_ = [np.array([(0, -1), (.05, .9)]), np.array([(-.55, .30), (.05, .95), (.6, .25)])]
        elif kind == "star": b_ = np.pi / 2 + np.arange(6) * 4 * np.pi / 5; st_ = [np.c_[np.cos(b_), np.sin(b_)]]
        else: st_ = [np.c_[np.cos(a_), np.sin(a_)], np.c_[.55 * np.cos(np.linspace(3.5, 5.9, 20)), .55 * np.sin(np.linspace(3.5, 5.9, 20))], np.array([(-.33, .22), (-.33, .42)]), np.array([(.33, .22), (.33, .42)])]
        for s_ in st_: cv2.polylines(cv, [px(np.asarray(s_) + q.normal(size=2) * .02)], False, 255, th, cv2.LINE_AA)
        return cv.astype(np.float32) / 255
    if kind == "line": return L_(v - .7 * np.sin(u * q.uniform(.5, 2.5) + q.uniform(0, 6)) * q.uniform(.2, 1), q.uniform(.05, .13))
    if kind == "target": return np.maximum(L_(r - .92, .035), L_(u, .035) * (np.abs(v) < 1))
    if kind == "bars": return (np.abs(((v + 1) * 3.) % 1 - .5) < .135) * 1.
    return ss(.8 - r + .5 * (q.random() - .5) * np.sin(5 * np.arctan2(v, u)), 0, .2)
def tile(t):
    PAD = 340; sx = S0 + TL * t + (np.arange(-PAD, NX + PAD) + .5) * TL / NX; dy = -WD / 2 + (np.arange(NY) + .5) * WD / NY; X, Y = np.meshgrid(sx.astype(np.float32), dy.astype(np.float32)); hl, hr, ln, dl, de = [np.interp(sx, S, a_).astype(np.float32)[None] for a_ in (g["hl"], g["hr"], line, path["lead"], path["ego"])]
    r0 = map_coordinates(rf, [(X - 3285) / .5 - .5, (Y + 3.6) / .1 - .5], order=1, mode="nearest"); fine = vn(X, Y, .9, .35, 1, 5); mac = vn(X, Y, 14, 1.6, 2, 4); wv = .05 * (vn(X * 0, Y, 1, .5, 90, 3) - .5); sec = np.interp(sx, [q_ for e in SEC[1:-1] for q_ in (e[0] - .02, e[0] + .02)], [q_ for i in range(1, len(SEC) - 1) for q_ in (SEC[i - 1][1], SEC[i][1])])[None]
    tone = (1 + .085 * np.clip(r0 - rfm, -2.2, 2.2)) * sec * (.90 + .20 * mac) * (.93 + .14 * fine); hgt = np.full_like(X, .5); seal = np.zeros_like(X); dust = np.zeros_like(X)
    for (ps, pl, pd, pw, dt) in patches:
        if ps + pl < sx[0] or ps > sx[-1]: continue
        a_ = X - ps; b_ = Y - pd; e = np.minimum(np.minimum(a_, pl - a_), np.minimum(b_, pw - b_)) + .02 * (vn(X, Y, .3, .3, 9, 2) - .5); ins = ss(e, 0, .02); tone *= 1 + dt * ins; seal = np.maximum(seal, ss(.032 - np.abs(e), 0, .02) * .7); hgt += .10 * ins
    cj = .12 + .10 * np.sin(sx / 47)[None] + .05 * (vn(X, Y * 0, 3.0, 1, 12, 3) - .5); seal = np.maximum(seal, ss(.022 - np.abs(Y - cj), 0, .014) * ss(vn(X, Y * 0, 9, 1, 13, 2), .30, .42)); hgt -= .22 * ss(.012 - np.abs(Y - cj), 0, .010)
    for j in joints: w_ = np.abs(X - j - wv - .012 * Y); seal = np.maximum(seal, ss(.030 - w_, 0, .02)); seal = np.maximum(seal, .45 * ss(.09 - w_, 0, .06) * ss(vn(X, Y, .3, .25, 91, 3), .45, .6))
    for (cs, cd, cl, sl, sd) in snakes:
        if cs + cl < sx[0] or cs > sx[-1]: continue
        a_ = np.clip((X - cs) / cl, 0, 1); yy = cd + sl * (X - cs) + .55 * (vn(X, Y * 0 + sd % 97, 1.7, 1, int(sd % 211), 4) - .5); w_ = np.abs(Y - yy); on = ((X > cs) & (X < cs + cl)); seal = np.maximum(seal, ss(.026 - w_, 0, .012) * on * .85)
    rub = 0
    for p_, amp in ((dl, .60), (de, .42)):
        for o_ in (-.79, .79): rub = rub + amp * np.exp(-.5 * ((Y - p_ - o_) / .17) ** 2)
    rub = rub + .42 * np.exp(-.5 * ((Y - ln) / 1.05) ** 2); rub = np.clip(rub * (.62 + .76 * vn(X, Y, 22, .22, 15, 4)), 0, 1.25); mark = np.zeros_like(X)
    for k_, (a, b, o0, o1, dk) in enumerate(SK + SL):
        if b < sx[0] or a > sx[-1]: continue
        slide = k_ >= len(SK); u = np.clip((sx - a) / (b - a), 0, 1); e = u * u * (3 - 2 * u); c = (o0 + (o1 - o0) * (u ** 1.8 if slide else e)) if slide else ln[0] + o0 + (o1 - o0) * e; env = ss(sx - a, 0, 9) * ss(b - sx, 0, 5) * (.70 + .30 * np.sin(sx * 1.9 + k_)); tw = 1.58 * (1 + (.35 * u if slide else 0))
        for sg in (-.5, .5): q_ = (Y - (c + sg * tw)[None]) / (.115 if not slide else .10); mark = np.maximum(mark, dk * env[None] * (np.exp(-.5 * (q_ * 1.05) ** 4) * (.62 + .38 * np.clip(np.abs(q_), 0, 1))))
    mark *= .55 + .75 * vn(X, Y, 2.6, .035, 47, 4); rub = np.clip(rub + .9 * mark, 0, 1.4); tone *= 1 - .26 * np.clip(rub, 0, 1.2); tone *= 1 - .52 * np.clip(mark, 0, 1); tone *= 1 - .10 * ss(vn(X, Y, .28, .28, 16, 3), .68, .80) * np.exp(-.5 * ((Y - ln) / .5) ** 2)
    # pale dust: tyres turning in and out of the service road at s 4141, and dirt dragged across the entry of the right-hander
    for sg, tau, end, amp in ((1, 20., 1.1, .85), (1, 27., .1, .6), (1, 14., 2.0, .7), (-1, 16., 1.6, .7), (-1, 24., .4, .45), (1, 36., -1.0, .35)):
        v_ = (X - 4141.) * sg; c = 4.1 - (4.1 - end) * (1 - np.exp(-np.maximum(v_, 0) / tau)); env = ss(v_, -.4, .5) * np.exp(-np.maximum(v_, 0) / 34.)
        for o_ in (-.75, .75): dust = np.maximum(dust, amp * env * np.exp(-.5 * ((Y - c - o_ * np.clip(v_ / 9, .15, 1)) / .13) ** 2))
    dg_ = ss(vn(X + Y * 2.9, Y - X * .02, 1.25, 9., 93, 4), .52, .74) * ss(X, 4304, 4322) * (1 - ss(X, 4352, 4378)) * ss(Y, -.6, 3.2); dust = np.maximum(dust, .62 * dg_); dust = np.maximum(dust, .32 * ss(.55 - np.minimum(hl - Y, Y + hr), 0, .5) * ss(vn(X, Y, 5, .22, 94, 4), .46, .72)); dust = np.maximum(dust, .30 * np.exp(-.5 * ((Y - ln - .35 * np.sin(X / 31)) / .16) ** 2) * ss(X, 3690, 3720) * (1 - ss(X, 3850, 3900)) * ss(vn(X, Y, 6, .12, 95, 4), .40, .62))
    # damp film: drier where tyres run, wetter toward the edges, along joints and where the road bottoms out
    e_ = np.minimum(hl - Y, Y + hr); wet = .60 + .62 * (vn(X, Y, 46, .38, 21, 6, .62) - .5) + .30 * (vn(X, Y, 1.6, .30, 22, 4) - .5) - .26 * np.clip(rub, 0, 1) + .24 * ss(1.0 - e_ + .55 * (vn(X, Y, 4.5, .45, 56, 4) - .5), 0, 1.) * ss(vn(X, Y * 0 + 3 * np.sign(Y), 8.5, 1, 57, 3), .42, .62) - .10 * ss(.8 - e_, 0, .8) * ss(vn(X, Y * 0 + 3 * np.sign(Y), 8.5, 1, 57, 3), .50, .34) + .12 * seal + .16 * ss(vn(X, Y, 90, 11, 23, 3), .50, .75) - .16 * ss(vn(X, Y, 95, 11, 24, 3), .50, .75) - .17 * np.exp(-.5 * ((X - 4046) / 40) ** 2)
    isl = ss(vn(X, Y, 11, .50, 51, 6, .60), .520, .605) * ss(vn(X, Y, 60, 6, 52, 2), .40, .56); pud = ss(vn(X, Y, 6, .42, 53, 5, .58), .575, .655) * ss(vn(X, Y, 70, 7, 54, 2), .46, .60); wet = wet - .12 * isl + .16 * pud + .22 * (vn(X, Y, 3.4, .16, 55, 4) - .5) - .35 * dust; tone *= 1 + .09 * isl - .06 * pud; wet = wet - .62 * np.exp(-.5 * ((X - 4324) / 17) ** 2) * ss(-Y, 1.9, 2.9) * (.60 + .75 * vn(X, Y, 3.2, .30, 58, 4)); wet = np.clip(wet, .05, 1); tone *= 1 - .55 * seal      # cars cutting the apex of the right-hander keep it dry
    w32 = wet.astype(np.float32); wet = .38 * w32 + .36 * cv2.GaussianBlur(w32, (0, 0), sigmaX=60, sigmaY=14) + .26 * cv2.GaussianBlur(w32, (0, 0), sigmaX=105, sigmaY=40); wet = np.clip(.49 + (wet - .56) * .92, .05, 1)      # water creeps: half-wet borders 20 to 60 cm wide instead of cut-out shapes
    B = np.stack([np.clip(tone * .5, 0, 1), wet, np.clip(hgt, 0, 1), np.clip(rub / 1.4, 0, 1)], -1)
    # paint
    wear = vn(X, Y, .11, .07, 31, 4); wm = vn(X, Y, 6, .5, 32, 3); a = .50 * dust; col = np.zeros((*X.shape, 3), np.float32) + np.array([.066, .050, .035], np.float32); WHITE = np.array([.58, .57, .545], np.float32)
    def lay(al, c, sl=None):
        s_ = sl or (slice(None), slice(None)); A0, C0 = a[s_], col[s_]; out = al + A0 * (1 - al); col[s_] = np.where(out[..., None] > 1e-4, (np.asarray(c, np.float32) * al[..., None] + C0 * (A0 * (1 - al))[..., None]) / np.maximum(out, 1e-4)[..., None], C0); a[s_] = out
    for (g0, gd, kind, tx_, fo, w_, l_, o_, op, hue, sd) in GR:
        if g0 + l_ < sx[0] or g0 > sx[-1]: continue
        if kind == "target": g0, gd = g0 - l_ / 2, gd - w_ / 2
        if kind == "word" and o_ in (1, 2): w_, l_ = min(w_, 1.5), max(l_, .55 * len(tx_) * w_)
        M = shape(kind, tx_, fo, w_, l_, o_, sd); i0 = int((g0 - sx[0]) / (TL / NX)); j0 = int((gd + WD / 2) / (WD / NY)); ii, jj = max(0, i0), max(0, j0); M = M[jj - j0:, ii - i0:]; h_, w2 = min(M.shape[0], NY - jj), min(M.shape[1], X.shape[1] - ii)
        if h_ < 2 or w2 < 2: continue
        sl = (slice(jj, jj + h_), slice(ii, ii + w2)); M = M[:h_, :w2]; ro = vn(X[sl], Y[sl], .9 if o_ in (0, 3) else .06, .05 if o_ in (0, 3) else .8, int(sd % 173), 4); M = ss(M + .30 * (ro - .5) + .22 * (wear[sl] - .5), .40, .62); M = M * (np.abs(Y[sl]) < 3.72); al = M * op * (.62 + .5 * ro) * (1 - .62 * np.clip(rub[sl], 0, 1)) * ss(wear[sl] + .55 * wm[sl] + .55 * op, .48, .80); c = WHITE * (.68 + .2 * op) if hue < .86 else np.array([(.62, .10, .06), (.74, .52, .06), (.08, .16, .50), (.10, .36, .14)][int((hue - .86) / .0351) % 4]); lay(np.clip(al, 0, .97), c, sl)
    for tk in ticks:
        if sx[0] - 1 < tk < sx[-1] + 1: u_ = np.minimum(hl - Y, Y + hr); lay(((np.abs(X - tk) < .055 + .02 * (wear - .5)) & (u_ > .03) & (u_ < .36)) * ss(wear + .4 * wm, .30, .50) * .88, WHITE)
    for c0, sg in ((hl, 1), (-hr, -1)): u_ = (Y - c0) * sg; edge = ss(u_ + .004 * (wear - .5), 0, .012) * (1 - ss(u_ + .012 * (wear - .5), .128, .142)); lay(edge * ss(wear + .55 * wm, .42, .60) * .97, WHITE)
    out_ = -np.minimum(hl - Y, Y + hr); gr_ = ss(out_, .125, .17) * np.clip(.35 + 1.1 * (vn(X, Y, .8, .06, 96, 4) - .3), .15, .95); lay(gr_, np.array([.105, .085, .058]) * (.6 + .9 * vn(X, Y, .05, .03, 97, 3))[..., None]) if False else None; g_c = (np.array([.100, .082, .057], np.float32) * (.55 + .9 * vn(X, Y, .06, .03, 97, 3))[..., None]); col[:] = np.where((gr_ > .02)[..., None], (g_c * gr_[..., None] + col * (a * (1 - gr_))[..., None]) / np.maximum(gr_ + a * (1 - gr_), 1e-3)[..., None], col); a[:] = gr_ + a * (1 - gr_)      # grit and needles swept against the kerb foot
    col *= (.74 + .36 * vn(X, Y, .5, .3, 33, 4))[..., None]; lay(np.clip(.80 * mark, 0, .85) * (a > .02), (.022, .021, .021)); srgb = np.where(col <= .0031308, col * 12.92, 1.055 * np.clip(col, 0, 1) ** (1 / 2.4) - .055); A = np.concatenate([srgb, np.clip(a, 0, 1)[..., None]], -1)
    A, B = A[:, PAD:-PAD], B[:, PAD:-PAD]; n = 1001 + t; cv2.imwrite(f"{O}/road_paint.{n}.png", (np.clip(A[::-1], 0, 1)[..., [2, 1, 0, 3]] * 255 + .5).astype(np.uint8)); cv2.imwrite(f"{O}/road_data.{n}.png", (np.clip(B[::-1], 0, 1)[..., [2, 1, 0, 3]] * 255 + .5).astype(np.uint8)); print("tile", n, "wet %.2f tone %.2f rub %.2f" % (wet.mean(), tone.mean(), np.mean(rub)), flush=True)
import multiprocessing as mp
cv2.setNumThreads(1)
if __name__ == "__main__" and "nopave" not in sys.argv:
    with mp.get_context("fork").Pool(6) as po: po.map(tile, range(10), chunksize=1)
def pav(L, Wd, nx, ny, rows, blen, kerb, seed, worn=0.):
    X, Y = np.meshgrid((np.arange(nx) + .5) * L / nx, (np.arange(ny) + .5) * Wd / ny); X, Y = X.astype(np.float32), Y.astype(np.float32); r_ = np.random.default_rng(seed); col = np.zeros((ny, nx, 3), np.float32); hgt = np.zeros((ny, nx), np.float32); jm = np.ones((ny, nx), np.float32); y0 = 0
    per = lambda sx, sy, sd, oc=4: vn(X, Y, sx, sy, sd, oc)
    for i, w_ in enumerate(rows):
        nb_ = int(round(L / blen)); bl = L / nb_; of = r_.uniform(0, bl) if kerb else (i % 2) * bl * .5; u = ((X + of) % L) / bl; bi = np.minimum(u.astype(int), nb_ - 1); fu = (u - bi) * bl; fv = Y - y0; ed = np.minimum(np.minimum(fu, bl - fu), np.minimum(fv, w_ - fv)) + .004 * (per(.05, .05, 60 + i, 2) - .5); ins = (fv >= 0) & (fv < w_); top = ss(ed, .003, .011); tv = r_.uniform(.80, 1.16, nb_)[bi]; th = r_.uniform(-.35, .35, nb_)[bi]
        hgt = np.where(ins, top * (.72 + .12 * th), hgt); jm = np.where(ins, 1 - top, jm); col = np.where(ins[..., None], tv[..., None] * np.ones(3), col); y0 += w_
    wear = .55 * per(.055, .040, 70, 4) + .45 * per(.45, .16, 76, 4); big = per(1.4, .5, 71, 4)
    if kerb: rd = ((X % 4.06) < 2.03)[..., None]; paint = np.where(rd, np.array([.25, .040, .038]), np.array([.52, .495, .43])); pm = ss(wear + .45 * big - .30 * worn, .54, .66)[..., None]; conc = np.array([.17, .16, .145]); C = (conc * (1 - pm) + paint * pm) * (.80 + .22 * col); smear = np.clip(ss(per(1.8, .06, 72, 4), .58, .76) * .55 + ss(per(6., .038, 77, 4), .54, .70) * .62, 0, .8)[..., None]; C = C * (1 - smear) + .028 * smear; dv = (ss(Y + .10 * per(.9, .2, 78, 3), .50, .82) * .45 + ss(per(2.2, .5, 79, 4), .50, .74) * .30)[..., None]; C = C * (1 - dv) + C * np.array([.42, .38, .31]) * dv
    else: C = np.array([.034, .0295, .0255]) * col * (.70 + .6 * per(.35, .3, 73, 5))[..., None]
    joint = np.array([.045, .045, .028]) if kerb else np.array([.020, .018, .014]); C = C * (1 - jm[..., None]) + joint * jm[..., None]
    if not kerb: f = ss(.010 - np.abs(Y - rows[0] - .02), 0, .006)[..., None] * (.25 + .6 * per(.8, .2, 75, 3)[..., None]); C = C * (1 - f) + np.array([.082, .076, .064]) * f
    moss = ss(per(.7, .12, 74, 4) + .35 * ss(Y, Wd * .80, Wd) + .25 * jm, .74, .92)[..., None] * .75; C = C * (1 - moss) + np.array([.040, .058, .013]) * moss; sr = np.where(C <= .0031308, C * 12.92, 1.055 * np.clip(C, 0, 1) ** (1 / 2.4) - .055); return sr, np.clip(hgt, 0, 1)
for nm, a_ in (("kerbw", dict(L=32.48, Wd=.74, nx=8192, ny=192, rows=(.17, .155, .155, .155, .12), blen=.203, kerb=True, seed=1, worn=.62)), ("kerb", dict(L=32.48, Wd=.74, nx=8192, ny=192, rows=(.17, .155, .155, .155, .12), blen=.203, kerb=True, seed=1)), ("gutter", dict(L=16., Wd=.74, nx=4096, ny=192, rows=(.225, .035, .225, .255), blen=.165, kerb=False, seed=2))):
    C, h = pav(**a_); cv2.imwrite(f"{O}/{nm}_diff.png", (C[::-1, :, ::-1] * 255 + .5).astype(np.uint8)); cv2.imwrite(f"{O}/{nm}_h.png", (h[::-1] * 255).astype(np.uint8))
a = cv2.imread(f"{O}/road_paint.1003.png", -1); b = cv2.imread(f"{O}/road_data.1003.png", -1); pv = np.concatenate([a[:, 1200:3100, :3] * (a[:, 1200:3100, 3:] / 255.) + 60 * (1 - a[:, 1200:3100, 3:] / 255.), np.repeat(b[:, 1200:3100, 2:3], 3, 2), np.repeat(b[:, 1200:3100, 1:2], 3, 2)]); k_ = cv2.imread(O + "/kerb_diff.png")[:, :1900]; gt = cv2.imread(O + "/gutter_diff.png")[:, :1900]; cv2.imwrite(R + "/renders/world/roadmaps.jpg", np.concatenate([pv, k_, gt]).astype(np.uint8), [1, 85])
