"""Paint the race suit in fabric space (metres): panels, felled seams, stitching, rib knit, piping, embroidery, wear. Pieces are rasterised from the UV layout.
python driver_tex.py [N]  -> driver/tex/suit_color.png, suit_height.png (16 bit, 0.5 = 0, +-1.5 mm), suit_mask.png (R knit/rib, G embroidery/print gloss, B grime)"""
import sys, os
import numpy as np
import numba as nb
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, binary_dilation, map_coordinates
from driver_rig import J0 as J, SC
import driver_pattern as PT

N = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 8192
RJ = {k: v * SC for k, v in J.items()}
LA = np.linalg.norm(RJ["elb.R"] - RJ["sho.R"])
LT = LA + np.linalg.norm(RJ["wri.R"] - RJ["elb.R"])
FONT = "driver_src/fonts/"
srgb = lambda c: np.array(c, np.float32) / 255
# palette: the blue / black / red colourway of the real suit, blue a little livelier than the catalogue navy, red pulled towards the helmet's orange
BLUE, CHAR, KNIT, RED, WHITE = map(srgb, ((35, 53, 99), (43, 44, 47), (25, 25, 27), (205, 43, 28), (212, 214, 217)))
NAVY, GREY, ORANGE, BLACK = BLUE, srgb((134, 137, 142)), RED, srgb((22, 22, 24))


@nb.njit(cache=True)
def raster(uv, at, W, H, out, mask):
    n, k = uv.shape[0], at.shape[2]
    for t in range(n):
        x0, y0, x1, y1, x2, y2 = uv[t, 0, 0], uv[t, 0, 1], uv[t, 1, 0], uv[t, 1, 1], uv[t, 2, 0], uv[t, 2, 1]
        d = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(d) < 1e-12:
            continue
        xa, xb = max(int(min(x0, x1, x2) - 1), 0), min(int(max(x0, x1, x2) + 2), W)
        ya, yb = max(int(min(y0, y1, y2) - 1), 0), min(int(max(y0, y1, y2) + 2), H)
        for j in range(ya, yb):
            for i in range(xa, xb):
                px, py = i + .5, j + .5
                b = ((px - x0) * (y2 - y0) - (x2 - x0) * (py - y0)) / d
                c = ((x1 - x0) * (py - y0) - (px - x0) * (y1 - y0)) / d
                a = 1 - b - c
                e = -0.35 if not mask[j, i] else -1e-6
                if a >= e and b >= e and c >= e:
                    if a >= -1e-6 and b >= -1e-6 and c >= -1e-6:
                        mask[j, i] = True
                    for q in range(k):
                        out[q, j, i] = a * at[t, 0, q] + b * at[t, 1, q] + c * at[t, 2, q]


def sm(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def noise(shape, px, seed, octs=4, gain=.55):
    """smooth noise, px = feature size of the first octave in pixels, roughly unit variance"""
    r = np.random.default_rng(seed)
    out = np.zeros(shape, np.float32)
    a = 1.0
    for o in range(octs):
        s = max(px / 2 ** o, 1.0)
        c = r.normal(size=(int(shape[0] / s) + 4, int(shape[1] / s) + 4)).astype(np.float32)
        y = np.linspace(1, 1 + shape[0] / s, shape[0], dtype=np.float32)
        x = np.linspace(1, 1 + shape[1] / s, shape[1], dtype=np.float32)
        yi, xi = np.floor(y).astype(int), np.floor(x).astype(int)
        fy, fx = (y - yi)[:, None], (x - xi)[None]
        fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
        q = c[yi][:, xi] * (1 - fy) * (1 - fx) + c[yi + 1][:, xi] * fy * (1 - fx) + c[yi][:, xi + 1] * (1 - fy) * fx + c[yi + 1][:, xi + 1] * fy * fx
        out += a * q
        a *= gain
    return out / out.std()


class Piece:
    def __init__(s, reg, g, uvd, px):
        m = g["treg"] == reg
        F = g["F"][m]
        uv = uvd["UV"][m].astype(float) * N
        s.o = np.floor(uv.reshape(-1, 2).min(0)).astype(int) - 6
        e = np.ceil(uv.reshape(-1, 2).max(0)).astype(int) + 6
        s.W, s.H = (e - s.o)
        s.px = px                                              # metres per pixel
        P, S, R = g["X"][F], g["S"][F], g["PH"][F].copy()
        wide = (R.max(1) - R.min(1)) > np.pi
        R[wide] = np.where(R[wide] < 0, R[wide] + 2 * np.pi, R[wide])
        rad = s.radius(reg, g)
        w = R * rad(S)
        at = np.concatenate([S[..., None], R[..., None], w[..., None], P], 2)
        out = np.zeros((6, s.H, s.W), np.float32)
        mask = np.zeros((s.H, s.W), np.bool_)
        raster((uv - s.o), at, s.W, s.H, out, mask)
        s.s, s.ph, s.w, s.x, s.y, s.z = out
        if reg >= 2:                                           # limb coordinates kink where the bone chain bends: refit smoothly
            q = (uv - s.o).reshape(-1, 2)
            c0, sc = q.mean(0), np.abs(q - q.mean(0)).max(0)
            pw = [(i, j) for i in range(8) for j in range(8) if i + j <= 7]
            bas = lambda X, Y: np.stack([X ** i * Y ** j for i, j in pw], -1)
            Bq = bas(*((q - c0) / sc).T)
            own = (g["reg"][F] == reg).reshape(-1)              # border corners of the next piece use another convention
            ok = ~np.repeat(wide, 3) & own
            s1, r1 = S.reshape(-1), g["PH"][F].reshape(-1)
            cS = np.linalg.lstsq(Bq[own], s1[own], rcond=None)[0]
            cR = np.linalg.lstsq(Bq[ok], r1[ok], rcond=None)[0]
            print("limb fit", reg, "rms S mm", round(float(np.std(Bq[own] @ cS - s1[own]) * 1000), 2), "phi deg", round(float(np.degrees(np.std(Bq[ok] @ cR - r1[ok]))), 2))
            Y, X = np.mgrid[0:s.H, 0:s.W].astype(np.float32)
            X, Y = (X + .5 - c0[0]) / sc[0], (Y + .5 - c0[1]) / sc[1]
            s.s, s.ph = np.zeros_like(X), np.zeros_like(X)
            for (i, j), a, b in zip(pw, cS, cR):
                t = X ** i * Y ** j
                s.s += np.float32(a) * t
                s.ph += np.float32(b) * t
            del X, Y
        s.ph = np.degrees(s.ph)
        s.m = mask
        s.rad = rad(s.s)
        if reg >= 2:
            s.w = np.radians(s.ph) * s.rad
        s.reg = reg
        sh = (s.H, s.W)
        s.col = np.zeros(sh + (3,), np.float32)
        s.hgt = np.zeros(sh, np.float32)                       # metres
        s.rib = np.zeros(sh, np.float32)
        s.emb = np.zeros(sh, np.float32)
        s.grime = np.zeros(sh, np.float32)
        s.seams = []

    def radius(s, reg, g):
        k = g["reg"] == reg
        S, X = g["S"][k], g["X"][k]
        if reg < 2:
            return lambda q: np.full_like(q, 0.17)
        b = np.linspace(S.min(), S.max(), 24)
        r = []
        side = "RL"[(reg - 2) % 2]
        pts = [g[f"Q_{j}_{side}"] for j in (("sho", "elb", "wri") if reg < 4 else ("hip", "kne", "ank"))]
        d = np.full(len(X), 9.0)
        for a, c in zip(pts[:-1], pts[1:]):
            t = np.clip(((X - a) @ (c - a)) / ((c - a) @ (c - a)), -.3, 1.3)
            d = np.minimum(d, np.linalg.norm(X - a - t[:, None] * (c - a), axis=1))
        for q in b:
            kk = np.abs(S - q) < (b[1] - b[0])
            r.append(np.median(d[kk]) if kk.any() else np.nan)
        r = np.array(r)
        ok = np.isfinite(r)
        return lambda q: np.interp(q, b[ok], r[ok]).astype(np.float32)

    # --- painting
    def fill(s, c, sd=None):
        if sd is None:
            s.col[:] = c
        else:
            a = sm(-s.px, s.px, sd)[..., None]
            s.col = s.col * (1 - a) + c * a

    def seam(s, sd, along, kind="felled", piping=None, lim=None, thread=None, pucker=1.0):
        """register a seam at sd = 0 (signed metres); along = coordinate running along it"""
        k = np.abs(sd) < 0.016
        if lim is not None:
            k &= lim
        d = np.where(k, sd, 9)
        a = np.abs(d)
        s.hgt += np.where(k, -0.00055 * np.exp(-(d / 0.0009) ** 2), 0)           # needle valley
        if kind == "hem":                                      # folded edge lying on the next panel: one clean step, one row of thread
            s.hgt += np.where(k, 0.00085 * sm(0.0, .0006, d) * sm(.0064, .0054, d) - .00045 * np.exp(-((d + .0006) / .0007) ** 2), 0)
        if kind == "felled":
            s.hgt += np.where(k, 0.00072 * sm(0.0, .0010, d) * sm(.0098, .0084, d), 0)
        # the thread draws the cloth up: short ripples across the seam, fading out over ~12 mm
        nz = getattr(s, "_nz", None)
        if nz is None:
            nz = s._nz = (noise((s.H, s.W), .014 / s.px, 71 + s.reg, 2), noise((s.H, s.W), .035 / s.px, 72 + s.reg, 2))
        wide_ = np.abs(sd) < 0.03
        if lim is not None:
            wide_ &= lim
        # no two are alike: spacing wanders, single ones run long, whole stretches lie flat, and the two sides of the seam do not mirror each other
        no = getattr(s, "_no", None)
        if no is None:
            no = s._no = [noise((s.H, s.W), a_ / s.px, 171 + 9 * i_ + s.reg, 2) for i_, a_ in enumerate((.024, .009, .017, .011, .013))]
        side_ = sd > 0
        fq = 2 * np.pi * along / 0.0081 + 3.4 * no[0] + 1.5 * nz[0] + np.where(side_, .9 * no[3], -.7 * no[4])
        reach = .0042 + .0082 * np.clip(.42 + .55 * np.where(side_, no[1], no[3]), 0, 1.35)
        deep = np.clip(-.45 + 1.0 * nz[1], 0, 1.3) * np.clip(.70 + .65 * np.where(side_, no[2], no[4]), .05, 1.7)
        pk = np.exp(-(sd / reach) ** 2) * (.80 * np.sin(fq) + .30 * np.sin(1.63 * fq + 2.1 * no[1])) * deep
        s.hgt += np.where(wide_, 0.00060 * pucker * pk, 0)
        rows = (0.0021, 0.0078) if kind == "felled" else (0.0042,) if kind == "hem" else (-0.0024, 0.0024)
        ph = (along % 0.0033) / 0.0033
        dash = sm(.02, .12, ph) * sm(.84, .74, ph)
        for r in rows:
            q = np.exp(-((d - r) / 0.00036) ** 2) * dash
            s.hgt += np.where(k, 0.00034 * q - 0.00030 * np.exp(-((d - r) / 0.0011) ** 2), 0)
            tc = thread if thread is not None else np.clip(s.col * 1.75 + .055, 0, 1)
            s.col = s.col * (1 - .8 * q[..., None]) + tc * (.8 * q[..., None])
        if piping is not None:
            q = np.exp(-((d + 0.0014) / 0.0011) ** 4)
            s.col = s.col * (1 - q[..., None]) + piping * q[..., None]
            s.hgt += np.where(k, 0.0011 * q, 0)

    def quilt(s, sd, a, pitch=0.021, depth=0.0011):
        """stitched channels: padded pillows between rows of thread, inside sd > 0"""
        m = sm(.0015, .004, sd)
        c = np.abs(((a / pitch) % 1.0) - .5) * 2                # 1 on the stitch line, 0 in the middle
        s.hgt += m * depth * (1 - c ** 5) - m * depth * .5
        nz = noise((s.H, s.W), .010 / s.px, 90 + s.reg, 2)
        s.hgt += m * .00028 * np.exp(-((1 - c) / .35) ** 2) * nz
        q = m * np.exp(-((1 - c) * pitch / 2 / .00045) ** 2)
        s.col *= (1 - .30 * q)[..., None]

    def ribs(s, sd, across, pitch=0.0036, depth=0.0005):
        a = sm(0, .002, sd)
        s.rib = np.maximum(s.rib, a)
        c = np.cos(2 * np.pi * across / pitch)
        s.hgt += a * depth * (c * .5)
        s.col *= (1 - .22 * a * (.5 - .5 * c))[..., None]

    def stamp(s, img, u, v, width, color, raised=0.0006, gloss=1.0, outline=None):
        """img: alpha array; (u,v) local metric coordinates centred on the mark, u along reading direction, v up"""
        h, w = img.shape
        ht = width * h / w
        X = (u / width + .5) * (w - 1)
        Y = (.5 - v / ht) * (h - 1)
        k = (X > 1) & (X < w - 2) & (Y > 1) & (Y < h - 2) & s.m
        a = np.zeros_like(s.hgt)
        a[k] = map_coordinates(img, [Y[k], X[k]], order=1)
        if outline is not None:
            o = np.zeros_like(a)
            o[k] = map_coordinates(np.clip(gaussian_filter(img, 6) * 4, 0, 1), [Y[k], X[k]], order=1)
            s.col = s.col * (1 - o[..., None]) + outline * o[..., None]
            s.hgt += .5 * raised * o
        st = 0.5 + 0.5 * np.cos(2 * np.pi * (v + .25 * u) / 0.0011)      # satin stitch
        s.col = s.col * (1 - a[..., None]) + color * (a * (.90 + .10 * st))[..., None]
        e = a * sm(0.0, .9, gaussian_filter(a, 2.5))
        s.hgt += raised * e + .00008 * a * st * (raised > .0002)
        s.emb = np.maximum(s.emb, a * gloss)


def logo(n):
    """alpinestars marks: star and wordmark outlines traced from the public-domain vector on Wikimedia Commons"""
    return np.asarray(Image.open(f"driver_src/logo/{n}.png").convert("L"), np.float32) / 255


def text(t, font, size=300, track=0, shear=0.0):
    f = ImageFont.truetype(FONT + font, size)
    w = sum(f.getlength(c) + track for c in t)
    im = Image.new("L", (int(w + size), int(size * 1.6)), 0)
    d = ImageDraw.Draw(im)
    x = size * .5
    for c in t:
        d.text((x, size * .2), c, font=f, fill=255)
        x += f.getlength(c) + track
    if shear:
        im = im.transform(im.size, Image.AFFINE, (1, shear, -shear * im.height / 2, 0, 1, 0), Image.BICUBIC)
    a = np.asarray(im, np.float32) / 255
    r, c = np.where(a > .2)
    p = 12
    return np.pad(a[r.min():r.max() + 1, c.min():c.max() + 1], p)


SANS = "Arimo.ttf"


def fia_label(W=1500):
    """collar label of the homologated suit, embroidered in white"""
    H = int(W * .44)
    im = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(im)
    d.rectangle((10, 10, W - 11, H - 11), outline=255, width=13)
    f = lambda s: ImageFont.truetype(FONT + SANS, s)
    d.text((520, 40), "Standard 8856-2018", font=f(92), fill=255, stroke_width=2, stroke_fill=255)
    d.text((520, 150), "DC.345.23-O", font=f(140), fill=255, stroke_width=3, stroke_fill=255)
    d.text((48, 520), "Not valid after: 2034", font=f(100), fill=255, stroke_width=2, stroke_fill=255)
    cx, cy, r = 268, 262, 200
    d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=255, width=12)
    for k in (.42, .8):
        d.ellipse((cx - r * k, cy - r, cx + r * k, cy + r), outline=255, width=8)
    for k in (-.5, .5):
        d.line((cx - r * .86, cy + r * k, cx + r * .86, cy + r * k), fill=255, width=8)
    d.rectangle((cx - r - 24, cy - 74, cx + r + 24, cy + 74), fill=0)
    t = "FIA"
    w = f(178).getlength(t)
    d.text((cx - w / 2, cy - 104), t, font=f(178), fill=255, stroke_width=9, stroke_fill=255)
    wm = Image.fromarray((logo("word") * 255).astype(np.uint8)).resize((880, 113), Image.LANCZOS)
    im.paste(wm, (530, 350))
    return np.asarray(im, np.float32) / 255


def mesh_knit(p, sd, u, v):
    """3D aramid knit: small rib cells, matt black"""
    a = sm(0, .0012, sd)
    c = np.cos(2 * np.pi * u / .0021) * .5 + .5
    e = np.cos(2 * np.pi * v / .0034 + np.pi * (np.floor(u / .0021) % 2)) * .5 + .5
    p.hgt += a * .00042 * (c * .7 + e * .5 - .6)
    p.col *= (1 - .30 * a * (1 - c * (.4 + .6 * e)))[..., None]
    p.rib = np.maximum(p.rib, a)


def smock(p, sd, along, across, pitch=.0066, depth=.00026):
    """stretch insert: elastic threads gather the cloth into short irregular welts"""
    a = sm(.002, .008, sd)
    n1 = noise((p.H, p.W), .011 / p.px, 130 + p.reg, 2)
    n2 = noise((p.H, p.W), .026 / p.px, 131 + p.reg, 2)
    n3 = noise((p.H, p.W), .015 / p.px, 132 + p.reg, 2)
    p.hgt += a * depth * (.75 * np.sin(2 * np.pi * along / (pitch * 1.25) + 3.6 * n1 + 1.6 * n2) + .35 * np.sin(2 * np.pi * along / (pitch * .8) + 3.0 * n3)) * np.clip(.40 + .55 * n2, 0, 1.3)


def piping(p, sd, win, w=.0021):
    """red cord sewn into a seam at sd = 0; win = signed length window"""
    q = np.exp(-(np.abs(sd) / w) ** 5) * sm(0, .010, win)
    p.col = p.col * (1 - q[..., None]) + RED * q[..., None]
    p.hgt += .0013 * np.exp(-(sd / (w * .8)) ** 2) * sm(0, .010, win)
    for k in (-1, 1):
        p.hgt -= .0004 * np.exp(-((sd - k * (w + .0006)) / .0007) ** 2) * sm(0, .010, win)


def pr(p, img, u, v, width, col=None, gloss=1.0):
    """heat-transfer print: flat, slightly glossy, 0.15 mm thick, hairline cracks where the cloth folds"""
    p.stamp(img, u, v, width, WHITE if col is None else col, .00015, gloss)


def sleeve(p, sg):
    s, w, r = p.s, p.w, p.rad
    q = PT.sleeve(s, p.ph, r)
    ph = PT.wrap(p.ph)
    d2 = np.pi / 180 * r
    p.fill(BLUE)
    p.fill(CHAR, q["inner"])
    p.fill(CHAR, q["elbow"])
    p.fill(KNIT, q["knit"])
    p.fill(CHAR * .95, q["arm"])
    p.fill(KNIT, q["cuff"])
    mesh_knit(p, np.minimum(q["knit"], -q["cuff"]), w, s)
    p.ribs(q["cuff"], w, .0027, .0008)
    smock(p, np.minimum(np.minimum(q["elbow"], -q["strip"]), -q["knit"]), s, w)
    free = q["cuff"] < -.001
    out = q["elbow"] < 0
    p.seam(-q["back"], s, "felled", lim=free & (out | (s > PT.LA + .02)))
    p.seam(q["front"], s, "felled", lim=free)
    p.seam(-q["elbow"], s + w, "hem", lim=free & (ph < 60) & (q["elbow"] < .012), pucker=.22)
    p.seam(-q["strip"], w, "plain", lim=(q["elbow"] > .002) & free, pucker=.5)
    p.seam(-q["cuff"], w, "felled", pucker=1.3)
    p.seam(q["arm"], w, "plain")
    # outer seam: from under the shoulder cap down the outside of the arm to the elbow panel, then along the forearm to the cuff
    oc = np.interp(s, [0, .06, .16, PT.LA - .05], [9, 5, -3, -9])
    p.seam((ph - oc) * d2, s, "felled", lim=free & (s > .018) & (s < PT.LA) & (q["elbow"] < -.001),
           pucker=1.45 * (1 - .82 * np.exp(-((s - .115) / .034) ** 2)))      # pulled flat over the middle of the upper arm, gathered at shoulder and elbow
    of = np.interp(s, [PT.LA, PT.LA + .10, PT.LT], [80, 76, 72])
    p.seam((ph - of) * d2, s, "felled", lim=free & (s > PT.LA) & (q["elbow"] < -.001),
           pucker=1.40 * (.30 + .70 * np.clip(np.abs(s - (PT.LA + .105)) / .05, 0, 1)))
    piping(p, q["back"], np.minimum(q["pipe"], np.where(out, .02, -1)))
    # forearm wordmark: right arm reads elbow -> wrist, left arm wrist -> elbow, tops towards the front
    c = PT.LA + .083
    v = (ph - 44) * d2
    pr(p, logo("word"), (s - c) * sg, v, .118)
    p.grime += .7 * np.exp(-((s - PT.LA) / .055) ** 2) * sm(-175, -80, ph) * sm(50, -20, ph) + .75 * sm(PT.LT - .16, PT.LT - .05, s) + .2 * sm(PT.LA, PT.LT, s)


def torso(p, back):
    x, z = p.x, p.z / SC
    q = PT.torso(x, z, back)
    ax = np.abs(x)
    p.fill(BLUE)
    p.fill(CHAR, q["side"])
    if back:
        p.fill(CHAR, q["low"])
    else:
        p.fill(BLUE, q["belt"])
        p.fill(KNIT, np.minimum(q["belt"], (ax - .128)))
    p.fill(BLUE, q["collar"])
    p.fill(KNIT, (z - 1.452) * SC)
    low = q["low"] if back else q["belt"]
    ns = (q["collar"] < 0) & (low < 0)
    p.seam(q["side"], p.z, "felled", lim=ns)
    for k in (.013, .030):                                      # quilting lines that follow the armhole panel
        p.seam(q["side"] - k, p.z, "plain", lim=ns & (z > 1.20), pucker=.9)
    p.seam(-low, x, "felled")
    p.seam(-q["collar"], x, "felled")
    piping(p, q["side"], q["pipe"] * SC)
    if back:
        smock(p, q["low"], p.z, x, .0058, .0005)
        pr(p, logo("star"), x, p.z - 1.392 * SC, .064)
        p.stamp(fia_label(), x, p.z - 1.437 * SC, .074, WHITE, .0005)
        pr(p, logo("word"), x, p.z - .952 * SC, .112)
        for k in (1, -1):                                       # dart seams of the shaped back
            p.seam((ax - .030 - (1.30 - z) * .10) * 1.0, p.z, "plain", lim=(z < 1.30) & (z > 1.10) & (x * k > 0), pucker=.6)
    else:
        # zip under a flat placket, belt tab, collar tab, chest marks
        fl = .022 - np.abs(x - .004)
        p.hgt += .0014 * sm(0, .0012, fl) * (q["collar"] < 0)
        p.seam(-fl, p.z, "felled", lim=q["collar"] < 0, pucker=.7)
        mesh_knit(p, np.minimum(q["belt"], ax - .128), p.z, x)
        tab = np.minimum(np.minimum(.075 - np.abs(x + .030), q["belt"] - .004), .072 - np.hypot(np.maximum(x - .020, 0) + .0, (p.z - 1.02 * SC) * 1.0))
        p.hgt += .0016 * sm(0, .0010, tab)
        p.seam(tab, x, "plain", lim=tab > -.004, pucker=.4)
        pr(p, logo("star"), -(x - .092), p.z - 1.020 * SC, .046)
        pr(p, logo("word"), -(x + .045), p.z - 1.436 * SC, .070)
    p.grime += .22 * sm(1.10, .99, z)


def leg(p, sg):
    s, r, w = p.s, p.rad, p.w
    ph = PT.wrap(p.ph)
    q = PT.leg(s, p.ph, r)
    p.fill(BLUE)
    p.fill(CHAR, q["inn"])
    p.fill(CHAR, q["pocket"])
    p.fill(CHAR, q["knee"])
    p.fill(RED, q["gore"])
    smock(p, q["knee"], s, w)
    p.seam(-q["inn"], s, "felled")
    p.seam(-q["knee"], s + w, "felled", lim=q["inn"] < 0)
    p.seam(-q["pocket"], s, "felled")
    d2 = np.pi / 180 * r                                       # side seam outside from the pocket to the ankle, front seam from the groin to the knee panel
    p.seam((ph - np.interp(s, [.20, .45, .85], [12, 4, 0])) * d2, s, "felled", lim=(s > .245) & (q["knee"] < -.001) & (q["pocket"] < -.001), pucker=1.3)
    p.seam((ph - np.interp(s, [.45, .60, .85], [66, 58, 50])) * d2, s, "felled", lim=(s > .44) & (q["knee"] < -.001), pucker=1.3)      # from the knee panel down the shin: the one the lens sees
    p.seam((ph - np.interp(s, [.03, .20, .36], [78, 70, 60])) * d2, s, "felled", lim=(s > .03) & (s < .40) & (q["knee"] < -.001) & (q["pocket"] < -.001), pucker=1.5 * (.35 + .65 * np.clip(np.abs(s - .20) / .10, 0, 1)))
    piping(p, (np.interp(s, [.02, .22], [58, 6]) - ph) * np.pi / 180 * r, np.minimum(s - .03, .215 - s))
    pr(p, logo("star"), (s - .66) * sg, (ph + 40) * np.pi / 180 * r, .105)
    p.stamp(text("RACING AHEAD", "Michroma-Regular.ttf", 240, 14), (s - .66) * sg, (ph + 62) * np.pi / 180 * r, .110, RED, .00015)
    p.grime += .5 * np.exp(-((s - .43) / .06) ** 2) * sm(0, 60, ph) + .25


def creases(p, zone, seed, along=None):
    """small sharp creases where the cloth is worked: a net of thin ridges, rubbed pale on top"""
    f = 1 / p.px
    a = noise((p.H, p.W), .017 * f, seed, 3, .5)
    b = noise((p.H, p.W), .009 * f, seed + 1, 2, .5)
    r1 = np.clip(1 - np.abs(a + .25 * b) / .16, 0, 1)
    r2 = np.clip(1 - np.abs(b - .3 * a) / .20, 0, 1)
    r = np.maximum(r1 ** 1.6, .55 * r2 ** 1.6) * np.clip(zone, 0, 1)
    p.hgt += .00046 * r - .00016 * gaussian_filter(r, .0022 * f)
    p.col *= (1 + .24 * r - .10 * np.clip(gaussian_filter(r, .0020 * f) - r * .5, 0, 1))[..., None]


def finish(p, seed):
    """cloth irregularity, fading on ridges, lint, stains"""
    sh = (p.H, p.W)
    f = 1 / p.px
    n1 = noise(sh, .060 * f, seed)
    n2 = noise(sh, .006 * f, seed + 1, 4, .7)
    n3 = noise(sh, .0016 * f, seed + 2, 2)
    p.hgt += .000028 * n2 * (1 - .6 * p.rib) + .00001 * n3 + .00012 * n1
    # laundered cloth: raised places pale, valleys and seam ditches hold dust
    lo = gaussian_filter(p.hgt, .0030 * f)
    hi = np.clip((p.hgt - lo) / .00030, -1.5, 1.5) * (1 - .7 * p.emb)
    p.col *= np.clip(1 + .085 * hi, .8, 1.25)[..., None]
    zone = .16 + 0 * n1
    if p.reg in (2, 3):
        ph = PT.wrap(p.ph)
        zone = zone + .95 * np.exp(-((p.s - PT.LA) / .055) ** 2) + .75 * np.exp(-(p.s / .070) ** 2) * (sm(-55, -85, ph) + sm(60, 95, ph)) + .5 * sm(PT.LT - .19, PT.LT - .12, p.s)
    elif p.reg in (4, 5):
        zone = zone + .8 * np.exp(-((p.s - .02) / .06) ** 2) + .7 * np.exp(-((p.s - .43) / .06) ** 2)
    creases(p, zone * (1 - p.rib) * (.55 + .45 * np.clip(n1, -1, 1)), seed + 40)
    fade = 1 + .045 * n1 + .012 * n2
    p.col *= np.clip(fade, .8, 1.25)[..., None]
    gr = np.clip(p.grime * (.65 + .35 * n1) + .10 * np.clip(n1 - .8, 0, 2), 0, 1)
    p.grime = gr
    dirt = srgb((58, 52, 46))
    a = (gr * .34)[..., None]                                  # damp, rubbed-in dirt: darker and greyer, never a clean edge
    p.col = p.col * (1 - .30 * gr[..., None]) * (1 - a) + dirt * a
    rng = np.random.default_rng(seed + 9)
    # lint: short pale fibres
    k = int(p.m.sum() * p.px ** 2 * 500)
    ys, xs = np.where(p.m[::7, ::7])
    if len(ys):
        i = rng.integers(0, len(ys), k)
        im = Image.new("L", (p.W, p.H), 0)
        d = ImageDraw.Draw(im)
        for a_, y, x in zip(rng.uniform(0, np.pi, k), ys[i] * 7, xs[i] * 7):
            L = rng.uniform(.0010, .0045) * f
            c = rng.normal() * .5
            q = [(x + t * L * np.cos(a_ + c * t), y + t * L * np.sin(a_ + c * t)) for t in np.linspace(-.5, .5, 6)]
            d.line(q, fill=int(rng.uniform(40, 150)), width=1)
        l = np.asarray(im, np.float32) / 255
        p.col = p.col * (1 - l[..., None] * .6) + .62 * l[..., None] * .6


if __name__ == "__main__":
    os.makedirs("driver/tex", exist_ok=True)
    g = np.load("driver/garment.npz")
    uvd = np.load("driver/garment_uv.npz")
    A, k = float(uvd["A"]), uvd["k"]
    C = np.zeros((N, N, 3), np.float32) + BLUE
    H = np.zeros((N, N), np.float32)
    M = np.zeros((N, N, 3), np.float32)
    names = ("front", "back", "sleeveR", "sleeveL", "legR", "legL")
    for r in range(6):
        p = Piece(r, g, uvd, A / N / k[r])
        {0: lambda: torso(p, False), 1: lambda: torso(p, True), 2: lambda: sleeve(p, 1), 3: lambda: sleeve(p, -1), 4: lambda: leg(p, 1), 5: lambda: leg(p, -1)}[r]()
        finish(p, 11 * r + 3)
        m = binary_dilation(p.m, iterations=5)
        y, x = p.o[1], p.o[0]
        sl = np.s_[max(y, 0):y + p.H, max(x, 0):x + p.W]
        q = np.s_[max(-y, 0):, max(-x, 0):]
        mm = m[q]
        C[sl][mm] = p.col[q][mm]
        H[sl][mm] = p.hgt[q][mm]
        for i, a in enumerate((p.rib, p.emb, p.grime)):
            M[sl][..., i][mm] = a[q][mm]
        print("painted", names[r], p.W, p.H, "mm/px", round(p.px * 1000, 3), flush=True)
    wr = lambda a: a[::-1]                                     # v axis up
    Image.fromarray((np.clip(wr(C), 0, 1) * 255 + .5).astype(np.uint8)).save("driver/tex/suit_color.png", compress_level=2)
    Image.fromarray((np.clip(wr(H) / .003 + .5, 0, 1) * 65535).astype(np.uint16)).save("driver/tex/suit_height.png", compress_level=2)
    Image.fromarray((np.clip(wr(M), 0, 1) * 255).astype(np.uint8)).save("driver/tex/suit_mask.png", compress_level=2)
    Image.fromarray((np.clip(wr(C)[:: N // 2048, :: N // 2048], 0, 1) * 255).astype(np.uint8)).save("renders/drv/suit_color.jpg", quality=92)
