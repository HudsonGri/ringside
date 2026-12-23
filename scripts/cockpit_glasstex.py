"""Dirt for the outside of the windscreen. python cockpit_glasstex.py OUTDIR [sheet.png] [nofilm]  ->
wind_film.png   4096x2048 over the glass in plan (u = car x, v = car y): R road film and wiper arcs, G specks and short dashes, B greasy wiped arcs
splat_col.png   atlas 8 x 5 tiles of 320x480: colour + coverage.  splat_dat.png: R arrival time (0 = impact, 1 = end of the tail), G thickness, B edge (dried rim that catches raking light)
rows: 0 fresh insects (32 x 48 mm per tile), 1 mud specks (48 x 72), 2 grass smears (48 x 72), 3 old insects (32 x 48), 4 grit x5 (16 x 24), clump x2 (48 x 72), stone nick (16 x 24). impact point at (.5, .30) of a tile, up = up the glass
What the photos show: a mark is a small dab at the impact point with a few feathered brush strokes drawn up the glass by the airflow. Never a star. Most are 1-3 mm.
Everything here is painted by this script; no photo is used as a texture. Studied on Wikimedia Commons: "Windshield bugs.jpg" (H Dragon, CC BY 2.0), "Windscreen bug splat.jpg" (waferboard, CC BY 2.0), "Windshield phenomenon, Australia, March 2009" 1 and 2 (Tamsin Slater, CC BY-SA 2.0)."""
import sys, math
import numpy as np
from multiprocessing import Pool
from PIL import Image
from scipy.ndimage import gaussian_filter
TW, TH, COLS, ROWS = 320, 480, 8, 5
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
def vn(h, w, nx, ny, seed, oct=1):
    """smooth value noise 0..1 with its own cell count along x and y"""
    r = np.random.default_rng(seed); o = np.zeros((h, w), np.float32); a, s = 1.0, 0
    for k in range(oct): o += a * np.asarray(Image.fromarray(r.random((int(ny * 2 ** k) + 4, int(nx * 2 ** k) + 4)).astype(np.float32)).resize((w, h), Image.BICUBIC)); s += a; a *= .5
    return np.clip(o / s, 0, 1)
class Mark:
    """thickness is built up like paint, colour and coverage follow from it"""
    def __init__(s, mm, seed):
        s.mm, s.seed, s.r = mm, seed, np.random.default_rng(seed); k = TW / mm; y, x = np.mgrid[0:TH, 0:TW].astype(np.float32); s.X, s.Y = (x + .5) / k - mm / 2, (TH * .70 - y - .5) / k; s.H = np.zeros((TH, TW), np.float32); s.T = np.ones_like(s.H); s.dark = np.zeros_like(s.H); s.fibre = np.zeros_like(s.H); s.k = k
    def add(s, h, t=0.0): h = np.clip(h, 0, None); s.T = np.where(h > .02, np.minimum(s.T, t), s.T); s.H = 1 - (1 - np.clip(s.H, 0, .999)) * (1 - np.clip(h, 0, .999))
    def dab(s, x, y, rx, ry, a, rough=.35, seed=0):               # irregular little pool, crusty inside
        n = vn(TH, TW, s.mm * .85, s.mm * 1.05, s.seed * 7 + seed, 3) - .5; c = vn(TH, TW, s.mm * 2.6, s.mm * 2.2, s.seed * 7 + seed + 1, 2); d = np.hypot((s.X - x) / rx, (s.Y - y) / ry) + rough * n * 3.0; s.add(a * ss(1.12, .45, d) * np.clip(1.9 * c - .35, .10, 1.25), .10 * np.clip(d, 0, 1))
    def dash(s, x, y, w, L, a, lean=0.0, bend=0.0, skew=0.0, strokes=6, seed=1, soft=1.0):
        """a tapered brush mark: thin film under a bundle of strokes of unequal length, denser at the foot, feathered at the end"""
        r = np.random.default_rng(s.seed * 31 + seed); nz = lambda a_, b_, k_, o_=2: vn(TH, TW, s.mm * a_, s.mm * b_, s.seed * 13 + seed * 5 + k_, o_); u = s.Y - y + (nz(.55, .10, 1) - .5) * 2.6 * w; t = u / L; xc = x + lean * (s.Y - y) + bend * u * np.abs(u) / L + w * .30 * (nz(.05, .16, 2) - .5) * np.clip(t * 3, 0, 1); v = s.X - xc
        Ls = np.where(v < 0, L * (1 - max(skew, 0)), L * (1 + min(skew, 0))) * (.72 + .56 * nz(.9, .03, 3)); q = np.clip(u / Ls, 0, 1); wd = w * (1 - q) ** .62 * (.74 + .52 * nz(.10, .22, 4)); foot = ss(-w * .7, w * .7, u + 1.5 * w * (nz(1.3, .5, 9) - .5)); fe = (.22 + .75 * q) * soft
        st, gr = nz(1.7, .08, 5), nz(2.4, .75, 6); film = ss(wd + fe, wd - fe * .8, np.abs(v)) * foot * np.exp(-1.0 * q) * (1 - q) ** .45 * (1 - np.clip(.25 + 1.0 * q, 0, .92) * ss(.60, .34, st)) * (1 - .62 * ss(.10, .55, q) * ss(.56, .40, gr)); s.add(a * 1.05 * film, np.clip(t, 0, 1) * .95 + .04)      # film splits into strokes, then into grains
        for i in range(strokes):
            x0 = r.uniform(-.92, .92) * w; u0 = L * (0 if i == 0 else r.uniform(0, .28)); Li = (L * r.uniform(.75, 1.05) if i == 0 else L * r.uniform(.18, .80)) * (1 - .5 * max(0, x0 / w * skew)); sg = r.uniform(.11, .30) * soft; c = v - x0 * (1 + r.uniform(-.15, .25) * t) - .16 * w * (nz(.04, .30, 20 + i, 1) - .5); qi = (u - u0) / Li
            s.add(a * r.uniform(.40, 1.0) * np.exp(-(c / (sg * (1.2 - .8 * np.clip(qi, 0, 1)))) ** 2) * np.clip(1 - qi, 0, 1) ** .9 * ss(-.03, .06, qi) * (.35 + .9 * nz(.05, .55, 40 + i, 2)), np.clip(t, 0, 1) * .95 + .04)
    def specks(s, n, spread, rmin, rmax, a, tail=4.0, seed=9):     # droplets thrown off the impact, each with its own short tail
        r = np.random.default_rng(s.seed * 17 + seed)
        for i in range(n):
            x, y, q = r.normal(0, spread * .55), r.normal(spread * .55, spread * .8), np.clip(rmin * (rmax / rmin) ** (r.random() ** 2.2), rmin, rmax); L = q * r.uniform(1.5, tail * 1.6); u, v = s.Y - y, s.X - x - .12 * (s.Y - y) * r.normal(0, .6); h = np.where(u < 0, np.exp(-((u / q) ** 2 + (v / q) ** 2) * 1.4), np.exp(-(v / (q * (1 - .6 * np.clip(u / L, 0, 1)))) ** 2 * 1.4) * np.clip(1 - u / L, 0, 1) ** 1.3); s.add(a * r.uniform(.45, 1) * h, np.clip(y / 30, .02, .6))
    def crumb(s, x, y, rx, ry, rot): c, n = math.cos(rot), math.sin(rot); dx, dy = s.X - x, s.Y - y; d = np.hypot((dx * c + dy * n) / rx, (-dx * n + dy * c) / ry) + .5 * (vn(TH, TW, s.mm * 1.4, s.mm * 2, s.seed + 5, 2) - .5); m = ss(1.15, .75, d); s.dark = np.maximum(s.dark, m); s.add(m * .9, .03)
    def strand(s, x, y, L, w, ang, bend, a=1.0):                   # one piece of grass lying in the airflow
        dx, dy = s.X - x, s.Y - y; u, v = dx * math.sin(ang) + dy * math.cos(ang), dx * math.cos(ang) - dy * math.sin(ang); v = v - bend * u * u / L; q = np.clip(u / L, 0, 1); m = ss(1.15, .8, np.abs(v) / (w * (1 - q) ** .5 * (.55 + .45 * ss(0, .25, q)) + 1e-3)) * (u > 0) * (u < L); s.fibre = np.maximum(s.fibre, m * a); s.add(m * .8 * a, .05)
    def wipe(s, k, seed=3):                                        # a blade has been over it: thinned in bands along the arc, dragged a little sideways
        Q = s.Y + .22 * s.X; b = np.interp(Q.ravel(), np.linspace(-30, 60, 900), gaussian_filter(np.random.default_rng(s.seed + seed).random(900), 5) * 6 - 2.5).reshape(Q.shape) + 1.1 * (vn(TH, TW, s.mm * .7, s.mm * 1.6, s.seed + seed + 1, 2) - .5); s.H = s.H * (1 - k * ss(.15, .85, b)); g = np.zeros_like(s.H); m = np.exp(-np.arange(1, 46) / 13.0); m /= m.sum()
        for i, q in enumerate(m): g += q * np.roll(s.H, (-int(.22 * (i + 1)), i + 1), (0, 1))
        s.H = np.clip(s.H * (1 - .25 * k) + g * .34 * k, 0, 1)
    def done(s, thin, thick, crumbc, dens=2.9, fib=(.10, .13, .035)):
        e = np.minimum(np.minimum(np.arange(TW), TW - 1 - np.arange(TW))[None, :], np.minimum(np.arange(TH), TH - 1 - np.arange(TH))[:, None]); H = gaussian_filter(s.H, .6) * np.clip(e / 10, 0, 1) * np.clip(.42 + 1.15 * vn(TH, TW, s.mm * 3.1, s.mm * 2.3, s.seed + 77, 2), 0, 1.25); A = 1 - np.exp(-dens * H); m = np.clip(H * 1.35, 0, 1)[..., None]; C = np.array(thin, np.float32) * (1 - m) + np.array(thick, np.float32) * m; C = C * (1 - s.dark[..., None]) + np.array(crumbc, np.float32) * s.dark[..., None]; C = C * (1 - s.fibre[..., None]) + np.array(fib, np.float32) * s.fibre[..., None]
        A = np.maximum(A, .90 * np.maximum(s.dark, s.fibre) * np.clip(e / 10, 0, 1)); gy, gx = np.gradient(gaussian_filter(H, 1.6)); rim = np.clip(np.hypot(gx, gy) * s.k * .55, 0, 1) * (H > .01); return np.dstack([C, A]).astype(np.float32), np.dstack([np.where(A > .008, gaussian_filter(s.T, .8), 1), H, rim]).astype(np.float32)
MILK, YEL, GRN, CRM, AMB = (.80, .80, .74), (.66, .60, .27), (.55, .60, .30), (.74, .69, .52), (.62, .46, .24); BODY = (.050, .034, .022)
def insect(sd):
    s = Mark(32, sd); r = s.r; k = (sd * 7) % 8; w = [1.25, 2.1, .95, 2.6, 1.6, .85, 1.9, 1.3][k]; L = [14, 21, 11, 25, 16, 13, 18, 9][k]; sk = [.45, -.5, .2, .55, -.35, -.15, .5, -.4][k]; s.dash(0, .2, w, L, .80, r.normal(0, .06), r.normal(0, .09), sk, 5 + k % 4, 1); s.dab(r.normal(0, .2) * w, .1 * w, w * r.uniform(.80, 1.10), w * r.uniform(.65, .95), .80, .75, 2)
    if k in (1, 3, 6): s.dash(r.uniform(-1, 1) * w, 1.0, w * .45, L * r.uniform(.35, .6), .5, r.normal(0, .06), 0, 0, 3, 4)
    s.specks(int(r.integers(3, 9)), 3.2, .10, .38, .7, seed=5)
    if k in (1, 3, 4): s.crumb(r.normal(0, .4), r.normal(.2, .4), r.uniform(.42, .75), r.uniform(.24, .36), r.uniform(0, 3))
    return s.done(MILK, [YEL, GRN, CRM, YEL, AMB, CRM, GRN, YEL][k], BODY)
def old(sd):
    s = Mark(32, sd); r = s.r; k = sd % 8; w = r.uniform(.8, 1.7); L = r.uniform(8, 24); s.dash(0, .2, w, L, r.uniform(.50, .72), r.normal(0, .06), r.normal(0, .09), r.uniform(-.6, .6), int(r.integers(3, 7)), 1, 1.1); s.dab(r.normal(0, .2) * w, 0, w * .95, w * .8, r.uniform(.50, .75), .75, 2); s.specks(int(r.integers(2, 6)), 3.0, .10, .32, .5, seed=5); s.wipe([.0, .75, .35, .9, .0, .55, .8, .2][k]); return s.done((.74, .73, .66), [(.58, .52, .32), (.62, .56, .42), (.52, .50, .32), (.60, .50, .32)][k % 4], BODY, 2.3)
def mud(sd):
    s = Mark(48, sd); r = s.r; k = sd % 8; q = r.uniform(1.3, 2.9); s.dab(0, 0, q, q * r.uniform(.9, 1.3), 1.0, .55, 2); s.dash(0, .5, q * .85, r.uniform(8, 21), .62, r.normal(0, .05), r.normal(0, .06), r.uniform(-.5, .5), int(r.integers(3, 6)), 1, 1.5); s.specks(int(r.integers(9, 20)), 6.5, .16, .85, .95, 2.2, 5)
    for i in range(int(r.integers(1, 4))): x, y, z = r.normal(0, 4), r.normal(3, 4), r.uniform(.5, 1.2); s.dab(x, y, z, z * 1.2, .95, .55, 20 + i); s.dash(x, y, z * .7, r.uniform(3, 9), .45, 0, 0, 0, 2, 30 + i, 1.2)
    return s.done((.36, .325, .275), (.155, .130, .105), (.05, .04, .03), 2.3)
def grass(sd):
    s = Mark(48, sd); r = s.r; s.dash(0, 0, r.uniform(.8, 1.5), r.uniform(12, 30), .55, r.normal(0, .04), r.normal(0, .08), r.uniform(-.5, .5), 4, 1, 1.2); s.dab(0, 0, 1.0, 1.4, .5, seed=2); s.specks(int(r.integers(4, 10)), 6, .12, .45, .7, 3, 5)
    if sd % 4 != 1: s.strand(r.normal(0, .5), r.uniform(-1, 2), r.uniform(5, 11), r.uniform(.28, .48), r.normal(0, .16), r.normal(0, .16))
    return s.done((.46, .50, .28), (.27, .33, .10), (.06, .05, .03), 1.5, [(.105, .135, .035), (.22, .19, .08)][sd % 3 == 0])
def grit(sd):
    s = Mark(16, sd); r = s.r; q = r.uniform(.42, .85); s.dab(0, 0, q, q * r.uniform(.9, 1.3), 1.0, .5, 2); s.dash(0, .2, q * .7, r.uniform(2.5, 8), .5, r.normal(0, .06), 0, r.uniform(-.4, .4), 2, 1, .8); s.specks(int(r.integers(2, 7)), 2.2, .07, .22, .9, 2.5, 5); return s.done((.40, .37, .32), [(.19, .17, .145), (.12, .11, .10), (.27, .25, .22), (.15, .115, .08), (.09, .08, .07)][sd % 5], (.05, .04, .03), 2.0)
def clump(sd):
    s = Mark(48, sd); r = s.r; s.dab(0, 0, 3.4, 3.0, 1.0, .6, 2); s.dash(0, 1, 2.8, 24, .6, 0, .05, .3, 6, 1, 1.6); s.specks(22, 7, .2, 1.0, .95, 2.2, 5)
    for i in range(3): s.strand(r.normal(0, 2.4), r.uniform(-1, 5), r.uniform(5, 11), r.uniform(.28, .45), r.normal(0, .28), r.normal(0, .16))
    return s.done((.34, .31, .24), (.135, .110, .080), (.05, .04, .03), 2.3, (.12, .14, .045))
def nick(sd): s = Mark(16, sd); s.dab(0, 0, .60, .48, .9, .7, 2); d = np.hypot(s.X * .9, s.Y - .2) + .5 * (vn(TH, TW, 9, 12, sd, 2) - .5); s.add(.5 * np.exp(-((d - .95) / .22) ** 2) * ss(-.1, .7, s.X + .5 * s.Y), 0); return s.done((.88, .90, .90), (.92, .94, .94), (.05, .05, .05), 1.5)
JOBS = [(insect, 1 + i) for i in range(8)] + [(mud, 41 + i) for i in range(8)] + [(grass, 71 + i) for i in range(8)] + [(old, 88 + i) for i in range(8)] + [(grit, 120 + i) for i in range(5)] + [(clump, 131), (clump, 132), (nick, 141)]
def run(k): f, sd = JOBS[k]; return (k, *f(sd))
def film(out):
    """the pane as it was before the shot: thin road film, two wiper fields, hundreds of tiny marks"""
    H, W = 2048, 4096; y, x = np.mgrid[0:H, 0:W].astype(np.float32); X = (x / W - .5) * 1.708; Y = 1.546 - y / H * 1.054; r = np.random.default_rng(5)      # plan metres; image top = far edge (cowl), bottom = roof edge
    big, mid, fine = vn(H, W, 6, 4, 1, 3), vn(H, W, 60, 30, 2, 3), vn(H, W, 420, 210, 3, 2); run_ = vn(H, W, 300, 5, 4, 2); dirt = np.clip(.33 + .55 * (big - .5) + .30 * (mid - .5) + .22 * (run_ - .5) + .16 * (fine - .5), 0, 1); dirt += .24 * np.clip((np.abs(X) - .52) / .22, 0, 1) + .20 * np.clip((.66 - Y) / .10, 0, 1)
    arcs = [((-.34, 1.60), .22, .905, -1.12, .93), ((.27, 1.60), .20, .885, -1.02, 1.00)]; clean = np.zeros_like(X); line = np.zeros_like(X); smear = np.zeros_like(X)      # two blades: pivot, inner and outer reach, sweep limits from straight up the glass
    for n, ((px, py), r0, r1, a0, a1) in enumerate(arcs):
        d, a = np.hypot(X - px, Y - py), np.arctan2(X - px, py - Y); rr = r1 + .006 * np.sin(a * 5 + n) + .008 * (mid - .5); ins = ss(-.009, .009, rr - d) * ss(0, .02, d - r0) * ss(0, .03, a - a0) * ss(0, .03, a1 - a); clean = np.maximum(clean, ins)      # soft limits: a hard arc reads as a drawn line
        sw = ss(a0 - .03, a0 + .05, a) * ss(a1 + .03, a1 - .05, a); line = np.maximum(line, (np.exp(-((d - rr) / .010) ** 2) * (.15 + .8 * np.clip(vn(H, W, 34, 20, 20 + n, 3) - .38, 0, 1)) + np.exp(-np.clip(d - rr, 0, 1) / .030) * (d > rr) * .22) * sw)
        for k in range(26): q = r0 + (r1 - r0) * r.beta(2.2, 1.3); wd = r.uniform(.0012, .0045); s0, s1 = np.sort(r.uniform(a0, a1, 2)); smear = np.maximum(smear, np.exp(-((d - q - .002 * np.sin(a * 7 + k)) / wd) ** 2) * ss(0, .25, a - s0) * ss(0, .25, s1 - a) * r.uniform(.08, .28))
    R = np.clip(dirt * (1 - .78 * clean) + line * .70 + smear * (.35 + .65 * clean) * .8, 0, 1); G = np.zeros((H, W), np.float32); k = W / 1708.0
    def mark(px, py, q, L, amp, fan):                              # q, L in mm; tail runs towards the roof (image down) and fans outwards
        ux, uy = math.sin(fan), math.cos(fan); e = int((L + 3 * q) * k + 3); y0, y1, x0, x1 = max(py - e, 0), min(py + e, H), max(px - e, 0), min(px + e, W); dx, dy = (x[y0:y1, x0:x1] - px) / k, (y[y0:y1, x0:x1] - py) / k; u, v = dx * ux + dy * uy, dx * uy - dy * ux; t = np.clip(u / L, 0, 1); w = q * (1 - .55 * t); aa = .32; h = np.where(u < 0, ss(1 + aa / q, 1 - aa / q, np.hypot(u, v) / q), ss(1 + aa / q, 1 - aa / q, np.abs(v) / w) * (1 - t) ** 1.25 * (.45 + .55 * np.exp(-3 * t))); G[y0:y1, x0:x1] = np.maximum(G[y0:y1, x0:x1], amp * h)
    n = 1900
    for i in range(n):
        px, py = int(r.integers(8, W - 8)), int(r.integers(8, H - 8)); q = float(np.clip(r.lognormal(-.62, .48), .22, 1.5)); L = q * r.uniform(2.5, 10); amp = r.uniform(.45, 1.0); Xp = X[py, px]
        if clean[py, px] > .5:
            if r.random() < .38: continue
            amp *= r.uniform(.55, 1.0)
        mark(px, py, q, L, amp, .5 * Xp + r.normal(0, .10))
    for i in range(700): px, py = int(r.integers(8, W - 8)), int(r.integers(8, H - 8)); mark(px, py, float(r.uniform(.18, .42)), .5, r.uniform(.12, .40), 0) if clean[py, px] < .5 or r.random() < .4 else None      # dust grains and dried drops
    B = np.zeros((H, W), np.float32)
    for (n, q, s0, s1, wd) in ((0, .62, -.55, -.05, .011), (1, .70, .10, .62, .014)):      # an insect wiped across the glass earlier: greasy arcs that fade out
        (px, py) = arcs[n][0]; d, a = np.hypot(X - px, Y - py), np.arctan2(X - px, py - Y); u = np.clip((a - s0) / (s1 - s0), 0, 1); B = np.maximum(B, np.exp(-((d - q) / (wd * (1 + 1.5 * u))) ** 2) * ss(s0, s0 + .03, a) * (a < s1) * (1 - u) ** 1.3 * (.45 + .55 * vn(H, W, 260, 200, 50 + n, 2)) * .8)
    Image.fromarray((np.dstack([R, np.clip(G, 0, 1), np.clip(B, 0, 1)]) * 255 + .5).astype(np.uint8)).save(out + "/wind_film.png"); return float((G > .1).mean())
if __name__ == "__main__":
    out = sys.argv[1]; col = np.zeros((ROWS * TH, COLS * TW, 4), np.float32); dat = np.zeros((ROWS * TH, COLS * TW, 3), np.float32)
    with Pool(12) as p:
        q = p.apply_async(film, (out,)) if "nofilm" not in sys.argv else None
        for k, c, d in p.imap_unordered(run, range(len(JOBS))): j, i = divmod(k, COLS); S = (slice(j * TH, (j + 1) * TH), slice(i * TW, (i + 1) * TW)); col[S] = c; dat[S] = d
        if q: print("specks cover", round(q.get() * 100, 3), "% of the pane")
    srgb = lambda c: np.where(c <= .0031308, c * 12.92, 1.055 * np.maximum(c, 1e-6) ** (1 / 2.4) - .055); Image.fromarray((np.clip(np.dstack([srgb(col[..., :3]), col[..., 3]]), 0, 1) * 255 + .5).astype(np.uint8)).save(out + "/splat_col.png"); Image.fromarray((np.clip(dat, 0, 1) * 255 + .5).astype(np.uint8)).save(out + "/splat_dat.png"); print("glass textures", len(JOBS), "tiles")
    if len(sys.argv) > 2:
        a = col[..., 3:]; w = np.r_[np.full(ROWS * TH // 2, 0), np.full(ROWS * TH - ROWS * TH // 2, 0)][:, None, None]; Image.fromarray((srgb(np.hstack([.035 * (1 - a) + .55 * col[..., :3] * a, .75 * (1 - a) + .62 * col[..., :3] * a])) * 255).clip(0, 255).astype(np.uint8)).resize((COLS * TW, ROWS * TH // 2), Image.LANCZOS).save(sys.argv[2])
