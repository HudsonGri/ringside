"""Paint the racing gloves in glove space (metres): own design, external finger seams, knuckle panel, gathered wrist, gauntlet with own mark, silicone palm.
python driver_glove_tex.py fields   -> driver/glove_fields.npz (needed by driver_glove_uv.py)
python driver_glove_tex.py paint [N] -> driver/tex/glove_{color,height,mask}.png"""
import sys, os
import numpy as np
import driver_glove as G

GS = 0.93


def fields():
    g = np.load("driver/grip.npz")
    V, F, W = g["rest"], g["F"], g["W"]
    J = {k[2:]: g[k] for k in g.files if k.startswith("J_")}
    n = len(V)
    best = np.full(n, 9.0)
    ym = np.zeros(n)
    dig = np.zeros(n, int) - 1
    s = np.zeros(n)
    ax = np.zeros(n)
    for j, k in enumerate(("thumb",) + G.FG):
        P = J[k]
        L = 0.0
        for a, b in zip(P[:-1], P[1:]):
            l = np.linalg.norm(b - a)
            u = (b - a) / l
            t = (V - a) @ u
            tc = np.clip(t, 0, l)
            c = a + tc[:, None] * u
            d = np.linalg.norm(V - c, axis=1)
            m = d < best
            best[m], ym[m], dig[m], s[m] = d[m], c[m, 1], j, (L + tc)[m]
            side = np.cross([0, 1.0, 0], u)
            ax[m] = ((V - c) @ (side / np.linalg.norm(side)))[m]
            L += l
    # palm and gauntlet: mid plane between back and palm at the same x, z
    z = V[:, 2]
    mid = np.zeros(n)
    zz = np.arange(V[:, 2].min(), 0.115, 0.006)
    ys = np.array([[V[np.abs(z - q) < .006, 1].max(), V[np.abs(z - q) < .006, 1].min()] for q in zz])
    mid = np.interp(z, zz, ys.mean(1))
    palm = 1 - np.clip(sum(W[:, G.BON.index(b)] for b in G.BON if b not in ("fore", "palm")), 0, 1)
    y0 = palm * mid + (1 - palm) * ym
    L_ = G.lap(F, n)
    for _ in range(20):
        y0 = .5 * y0 + .5 * (L_ @ y0)
    d = V[:, 1] - y0
    np.savez("driver/glove_fields.npz", d=d, dig=dig, s=s, ax=ax, palm=palm)
    print("fields ok", n, "verts", len(F), "tris; d mm", np.percentile(d * 1000, [1, 50, 99]).round(1))


def poly_sd(u, v, pts):
    """signed distance to a polygon, positive inside"""
    P = np.asarray(pts, np.float32)
    d = np.full(u.shape, 9.0, np.float32)
    ins = np.zeros(u.shape, bool)
    for (x0, y0), (x1, y1) in zip(P, np.roll(P, -1, 0)):
        ex, ey = x1 - x0, y1 - y0
        t = np.clip(((u - x0) * ex + (v - y0) * ey) / (ex * ex + ey * ey), 0, 1)
        d = np.minimum(d, np.hypot(u - x0 - t * ex, v - y0 - t * ey))
        c = (y0 > v) != (y1 > v)
        with np.errstate(divide="ignore", invalid="ignore"):
            ins ^= c & (u < (x1 - x0) * (v - y0) / (y1 - y0) + x0)
    return np.where(ins, d, -d)


def line_d(u, v, pts):
    d = np.full(u.shape, 9.0, np.float32)
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        ex, ey = x1 - x0, y1 - y0
        t = np.clip(((u - x0) * ex + (v - y0) * ey) / (ex * ex + ey * ey), 0, 1)
        d = np.minimum(d, np.hypot(u - x0 - t * ex, v - y0 - t * ey))
    return d


def paint(N, hand):
    """after the Alpinestars Tech-1 ZX v4 (layout read off the official photos, redrawn): navy knit, black gauntlet, red-orange badge and lines"""
    from PIL import Image, ImageDraw, ImageFont
    from driver_tex import raster, sm, noise, text, logo, FONT, SANS, BLUE, CHAR, KNIT, RED, WHITE, map_coordinates, gaussian_filter
    from scipy.ndimage import distance_transform_edt
    mir = -1.0 if hand == "L" else 1.0
    g = np.load("driver/grip.npz")
    f = np.load("driver/glove_fields.npz")
    u = np.load("driver/glove_uv.npz")
    V, F = g["rest"], g["F"]
    A = float(u["A"])
    px = A / N
    J = {k[2:]: g[k] for k in g.files if k.startswith("J_")}
    at = np.concatenate([V[F], f["d"][F][..., None], f["s"][F][..., None], f["ax"][F][..., None], f["palm"][F][..., None]], 2)
    out = np.zeros((7, N, N), np.float32)
    mask = np.zeros((N, N), np.bool_)
    raster(u["UV"].astype(float) * N, at, N, N, out, mask)
    x, y, z, d, s, ax, palm = out
    dg = np.full((N, N), -1, np.int8)
    o2 = np.zeros((1, N, N), np.float32)
    for j in range(5):
        m2 = np.zeros((N, N), np.bool_)
        o2[:] = 0
        raster(u["UV"].astype(float) * N, (f["dig"][F] == j).astype(float)[..., None], N, N, o2, m2)
        dg[o2[0] > .5] = j
    NV = BLUE * .80
    H = np.zeros((N, N), np.float32)
    C = np.zeros((N, N, 3), np.float32) + NV
    rib = np.zeros((N, N), np.float32)
    gls = np.zeros((N, N), np.float32)
    nz = noise((N, N), .012 / px, 5, 3)
    n1 = noise((N, N), .030 / px, 6, 3)
    back = d > 0
    finger = palm < .5
    k_ = .00046                                                # metres per pixel of the measured photo
    zg = lambda Y: -.020 - (Y - 525) * (.089 / 272)
    ph = lambda X, Y: (-(X - 355) * k_, .117 - (Y - 280) * k_)
    pg = lambda X, Y: (-(X - 355) * k_ * 1.0, zg(Y))
    pts = lambda *a: [ph(*q) for q in a]
    zmin = V[:, 2].min()
    arc = np.arctan2(y - .0075 * sm(-.005, -.07, z), x) * .037

    def fill(c, sd, w=1.0):
        nonlocal C
        a = (sm(-px, px, sd) * w)[..., None]
        C = C * (1 - a) + np.asarray(c, np.float32) * a

    def stitch(sd, along, inset, lim=None, tc=None, k=1.0):
        nonlocal C, H
        l = 1.0 if lim is None else lim
        q_ = (along % .0030) / .0030
        q = np.exp(-((sd - inset) / .00034) ** 2) * sm(.02, .12, q_) * sm(.84, .74, q_) * l
        H += k * (.00016 * q - .0002 * np.exp(-((sd - inset) / .0010) ** 2) * l)
        t = np.clip(C * 1.5 + .05, 0, 1) if tc is None else tc
        C = C * (1 - .8 * q[..., None]) + t * (.8 * q[..., None])

    def stamp(im, uu, vv, W, col, where=True, h=.0002, gl=.8):
        nonlocal C, H, gls
        hh, w = im.shape
        X_, Y_ = (uu / W + .5) * (w - 1), (.5 - vv * w / hh / W) * (hh - 1)
        k = where & (X_ > 1) & (X_ < w - 2) & (Y_ > 1) & (Y_ < hh - 2)
        a = np.zeros_like(H)
        a[k] = map_coordinates(im, [Y_[k], X_[k]], order=1)
        C = C * (1 - a[..., None]) + np.asarray(col, np.float32) * a[..., None]
        H += h * a
        gls = np.maximum(gls, gl * a)

    # --- knit body: dual-sided honeycomb, oval cells 3.4 x 2.0 mm
    def comb(w, dep=.00028, dark=.34):
        nonlocal C, H
        a_, b_ = np.where(z < -.02, arc, x) / .0030, z / .0019
        r_ = np.hypot(((a_ + .5 * (np.floor(b_) % 2)) % 1 - .5) * 1.5, ((b_ % 1) - .5) * 1.1)
        c = sm(.46, .22, r_) * w
        H -= dep * c
        C *= (1 - dark * c)[..., None]

    # palm: charcoal suede, silicone cells with channels where the hand folds
    pal = np.where(z > -.012, -d - .0012, -9)
    fill(CHAR * .85, pal)
    ch = np.minimum.reduce([line_d(x, z, [(.040, .046), (.012, .060), (-.044, .052)]), line_d(x, z, [(.036, .080), (.004, .086), (-.044, .076)]), line_d(x, z, [(.024, .020), (.012, .060)]), np.abs(z - .1135) + np.where(finger, .0, 0)])
    cell = np.hypot(((x / .0036 + .5 * (np.floor(z / .0031) % 2)) % 1 - .5) * .0036, ((z / .0031) % 1 - .5) * .0031)
    dots = sm(.0013, .0009, cell) * sm(0, .003, pal) * sm(.0022, .0036, ch) * sm(.002, .010, z)
    C = C * (1 - .8 * dots[..., None]) + np.float32([.035, .035, .038]) * (.8 * dots)[..., None]
    H += .00042 * dots
    gls = np.maximum(gls, dots * .8)
    for j, k in ((2, "middle"), (3, "ring")):                  # solid grip pads on two finger tips
        L_ = np.linalg.norm(np.diff(J[k], axis=0), axis=1).sum()
        sd = np.where((dg == j) & (d < 0), np.minimum(.0062 - np.abs(ax), np.minimum(s - (L_ - .030), L_ - .001 - s)), -1)
        fill([.030, .030, .032], sd)
        H += .0005 * sm(0, .001, sd)
        gls = np.maximum(gls, sm(0, .0008, sd))

    # --- gauntlet: black knit panel from a diagonal wrist seam to the bound hem
    zs = -.012 + .036 * np.clip((.040 - x) / .080, 0, 1)      # seam climbs towards the little finger
    zs = np.where(back, zs, -.012)
    ga = zs - z
    fill(KNIT * 1.35, ga)
    comb(np.where(d > -.0012, 1.0, 0) + np.where((d <= -.0012) & (z < -.012), 1.0, 0))
    stitch(ga, arc, .0016)
    H += .0007 * np.exp(-(ga / .0011) ** 2)
    # elastic smocking on the inside of the wrist
    wg = np.exp(-((z + .018) / .012) ** 2) * sm(.0, -.008, d)
    H += wg * .00042 * np.sin(2 * np.pi * (z + .0022 * np.abs(((arc / .009) % 1) * 2 - 1)) / .0058)
    hem = (zmin + .0098) - z
    fill(KNIT * .75, hem)
    H += .0013 * sm(.0, .0012, hem) * sm(.0112, .0092, hem)
    stitch(hem, arc, -.0014)
    # ribbed stretch strip on the little-finger side
    rs = np.where(z < -.010, .0095 - np.abs(np.abs(arc) - np.pi * .037 * .98 + np.where(d < 0, 0, .0)), -1)
    m = sm(0, .001, rs)
    cr = np.cos(2 * np.pi * arc / .0026)
    H += m * .0005 * cr * .5
    C *= (1 - .3 * m * (.5 - .5 * cr))[..., None]
    rib = np.maximum(rib, m)

    # --- badge on the back of the hand: outlined shield with the star, moulded and glossy
    bd = pts((326, 312), (396, 304), (452, 344), (446, 368), (372, 388), (352, 440), (322, 486), (277, 487), (261, 430), (264, 404), (300, 342))
    sd = np.where(back, poly_sd(x, z, bd), -1)
    fill(CHAR * 1.3, sd + .0048, w=1.0)
    fill(WHITE, sd + .0022)
    fill(RED, sd)
    H += .0010 * sm(-.0050, -.0034, sd) + .0004 * sm(-.0022, -.0012, sd)
    a_ = np.radians(51)
    cx, cz = ph(344, 398)
    # photo axes: right = -x, up = z. star runs from the wrist-thumb corner to the knuckles; on the left hand it is a mirrored print
    uu, vv = -(x - cx), z - cz
    ru, rv = uu * np.cos(a_) + vv * np.sin(a_), -uu * np.sin(a_) + vv * np.cos(a_)
    stamp(logo("star"), ru + .002, rv * mir, .086, WHITE, back & (sd > .0002), .0004)
    for q in ((398, 312, 386, 372), (424, 330, 408, 368)):
        l_ = line_d(x, z, [ph(q[0], q[1]), ph(q[2], q[3])])
        fill(WHITE, np.where(back & (sd > 0), .0011 - l_, -1))
    gls = np.maximum(gls, sm(-.0045, -.003, sd) * .9)
    # printed lines
    for ln in ([(449, 386), (384, 403), (352, 496), (274, 538)],):
        fill(RED, np.where(back & ~finger, .0010 - line_d(x, z, [ph(*q) for q in ln]), -1))
    fill(RED, np.where(back, .0010 - line_d(x, z, [(-.034, -.028), (-.024, -.046), (-.012, -.086), (-.036, zmin + .014)]), -1))
    for dz in (0, .0052):                                      # double line stepping across the fingers
        l_ = line_d(x, z, [ph(318, 138 + dz / k_), ph(338, 143 + dz / k_), ph(350, 184 + dz / k_), ph(384, 204 + dz / k_), ph(462, 246 + dz / k_)])
        fill(RED, np.where(back & (dg >= 2), .0008 - l_, -1))
    # thumb-side reinforcement with white edge lines
    pt = pts((246, 205), (258, 222), (268, 250), (284, 262), (286, 312), (264, 366), (258, 392), (236, 392), (232, 205))
    sd = np.where(d > -.006, poly_sd(x, z, pt), -1)
    fill(CHAR * 1.25, sd)
    for o_ in (.0012, -.0036):
        fill(WHITE, np.where((sd < .02) & (d > -.004) & (x < .056), .0008 - np.abs(sd - o_), -1) * 1.0)
    H += .0005 * sm(0, .001, sd)
    # index finger tab
    L_ = np.linalg.norm(np.diff(J["index"], axis=0), axis=1).sum()
    sd = np.where((dg == 1) & back, np.minimum(np.minimum(.0078 - np.abs(ax), s - (L_ - .042) - .5 * np.maximum(np.abs(ax) - .003, 0)), L_ - .003 - s - .5 * np.maximum(np.abs(ax) - .003, 0)), -1)
    fill(RED, sd)
    H += .0006 * sm(0, .001, sd)
    gls = np.maximum(gls, sm(0, .001, sd) * .9)
    stamp(logo("star"), s - (L_ - .022), ax * -1.0 * mir, .034, WHITE, (dg == 1) & back & (sd > 0))

    # --- gauntlet marks: wordmark reads towards the hand, homologation label inside
    stamp(logo("word"), z - (-.066), (x - .004) * mir, .078, WHITE, back & (z < -.018), .0004)
    if True:
        W, HH = 760, 940
        im = Image.new("L", (W, HH), 235)
        dr = ImageDraw.Draw(im)
        ft = lambda q: ImageFont.truetype(FONT + SANS, q)
        dr.rectangle((8, 8, W - 9, HH - 9), outline=20, width=7)
        for yy in (170, 330, 560, 740):
            dr.line((8, yy, W - 9, yy), fill=30, width=5)
        for (tx, yy, q) in (("In compliance with", 28, 52), ("FIA Standard 8856-2018", 92, 60), ("Manufacturer name:", 186, 46), ("Homologation N\u00b0:", 580, 46), ("DC.297.23-G", 640, 74), ("Not valid after: 2034", 770, 62)):
            dr.text((30, yy), tx, font=ft(q), fill=15)
        wm = Image.fromarray(255 - (logo("word") * 230).astype(np.uint8)).resize((640, 82), Image.LANCZOS)
        im.paste(wm, (50, 420))
        lab = np.asarray(im, np.float32) / 255
        uu, vv = (arc - .020) * -1.0 * mir * 1.0, z - (-.078)
        uu = (x - .012) * mir                                   # seen from the palm side: right = +x for the right hand
        X_, Y_ = (uu / .036 + .5) * (W - 1), (.5 - vv / (.036 * HH / W)) * (HH - 1)
        k = (d < 0) & (z < -.03) & (X_ > 1) & (X_ < W - 2) & (Y_ > 1) & (Y_ < HH - 2)
        C[k] = (map_coordinates(lab, [Y_[k], X_[k]], order=1) * .86)[..., None]
        H[k] = .0005
    stamp(logo("star"), (x - .006) * mir, z - (-.036), .034, RED, (d < 0) & (z < -.022))

    # --- external seams: dark overlocked welts down both sides of every finger, running back over the knuckles
    along = np.where(finger, s, z)
    w_ = np.exp(-(np.abs(d) / .0013) ** 4) * sm(.004, .014, z)
    web = [(J[a_][0] + J[b_][0]) / 2 for a_, b_ in (("index", "middle"), ("middle", "ring"), ("ring", "pinky"))]
    wz = .117
    for c in web:
        l_ = line_d(x, z, [(c[0], wz + .010), (c[0] * .94, wz - .014)])
        w_ = np.maximum(w_, np.where(back, np.exp(-(l_ / .0017) ** 4), 0))
    fuzz = .8 + .2 * noise((N, N), .0011 / px, 9, 2)
    H += .0015 * w_ * fuzz
    C = C * (1 - .85 * w_[..., None]) + KNIT * .9 * (.85 * w_)[..., None]
    stitch(np.abs(d), along, .0027, lim=sm(.006, .016, z), k=.7)
    # joints fold on the back of the fingers, tension creases from the thumb web
    for j, k in enumerate(("thumb",) + G.FG):
        seg = np.linalg.norm(np.diff(J[k], axis=0), axis=1)
        for q, w in ((seg[0], 1.0), (seg[0] + seg[1], .8)):
            e = np.exp(-((s - q) / .0070) ** 2)
            H += np.where((dg == j) & finger, w * .00045 * e * np.sin(2 * np.pi * (s - q) / .0050 + 1.3 * nz), 0)
    for q in range(5):
        a_ = np.radians(62 + 7 * q)
        px_, pz_ = .044 - .0033 * q, .054 + .0080 * q
        dl, al = (x - px_) * np.sin(a_) - (z - pz_) * np.cos(a_), (x - px_) * np.cos(a_) + (z - pz_) * np.sin(a_)
        H += np.where(back & (palm > .3), .0004 * np.exp(-(dl / .0014) ** 2) * np.exp(-(al / .010) ** 2), 0)
    # wear
    n2 = noise((N, N), .004 / px, 8, 3, .7)
    H += .00003 * n2
    C *= np.clip(1 + .05 * n1 + .02 * n2, .8, 1.25)[..., None]
    gr = np.clip(.40 * sm(.06, .15, z) * (.6 + .4 * n1) + .45 * sm(.002, -.006, d) + .25 * sm(zmin + .03, zmin, z), 0, 1)
    C = C * (1 - .22 * gr[..., None]) + np.array([.20, .18, .16], np.float32) * (.16 * gr)[..., None]
    M = np.stack([rib, gls, gr], -1)
    di, ij = distance_transform_edt(~mask, return_indices=True)
    di = di < 14
    for arr in (C, H, M):
        arr[di] = arr[ij[0], ij[1]][di]
    os.makedirs("driver/tex", exist_ok=True)
    wr = lambda a: a[::-1]
    Image.fromarray((np.clip(wr(C), 0, 1) * 255 + .5).astype(np.uint8)).save(f"driver/tex/glove{hand}_color.png", compress_level=2)
    Image.fromarray((np.clip(wr(H) / .004 + .5, 0, 1) * 65535).astype(np.uint16)).save(f"driver/tex/glove{hand}_height.png", compress_level=2)
    Image.fromarray((np.clip(wr(M), 0, 1) * 255).astype(np.uint8)).save(f"driver/tex/glove{hand}_mask.png", compress_level=2)
    Image.fromarray((np.clip(wr(C)[:: N // 1024, :: N // 1024], 0, 1) * 255).astype(np.uint8)).save(f"renders/drv/glove{hand}_color.jpg", quality=92)
    print("glove painted", hand, N, "mm/px", round(px * 1000, 3))


if __name__ == "__main__":
    if sys.argv[1] == "fields":
        fields()
    else:
        for h in "RL":
            paint(int(sys.argv[2]) if len(sys.argv) > 2 else 3072, h)
