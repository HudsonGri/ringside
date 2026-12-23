"""small printed parts: badge epaulettes, HANS labels, tape, iris. python driver_decals.py -> driver/tex/*.png"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy.ndimage import gaussian_filter, map_coordinates
from driver_tex import logo, text, FONT, SANS, BLUE, CHAR, KNIT, RED, WHITE, sm, noise
from driver_glove_tex import poly_sd, line_d

T = "driver/tex/"


def put(name, C, H=None, rng=.003):
    Image.fromarray((np.clip(C[::-1], 0, 1) * 255 + .5).astype(np.uint8)).save(f"{T}{name}_color.png", compress_level=3)
    if H is not None:
        Image.fromarray((np.clip(H[::-1] / rng + .5, 0, 1) * 65535).astype(np.uint16)).save(f"{T}{name}_height.png", compress_level=3)


def epaulette(side, W=2800, L=1400):
    """red shoulder cap of the GP Tech v4. u: back -> front along the armhole 0..140 mm, v: neck -> armhole 0..70 mm (uv in metres); outline as in driver_extras.shoulder"""
    EW, EL = .140, .070
    v, u = np.mgrid[0:L, 0:W].astype(np.float32)
    u, v = (u + .5) / W * EW, (v + .5) / L * EL
    px = EW / W
    C = np.zeros((L, W, 3), np.float32) + RED
    r = np.random.default_rng(4)
    a = gaussian_filter(r.normal(size=(L, W)), (9, 2.6))
    b = gaussian_filter(r.normal(size=(L, W)), (2.6, 9))
    q = (a / a.std() + b / b.std()) * .6
    C *= np.clip(1 + .045 * q, .6, 1.5)[..., None].astype(np.float32)
    H = (.00002 * q).astype(np.float32)
    k = v / EL
    lo, hi = .012 * (1 - k), .112 + .028 * k ** 1.3             # ends of the cap at this height
    slant = np.hypot(1, .028 * 1.3 * k ** .3 / EL)
    sd = np.minimum(np.minimum((u - lo) / np.hypot(1, .012 / EL), (hi - u) / slant), np.minimum(v, EL - v))      # distance to the edge, inside +

    def fill(c, s, h=0.0):
        nonlocal C, H
        t = sm(-px, px, s)
        C = C * (1 - t[..., None]) + np.asarray(c, np.float32) * t[..., None]
        H += h * t

    # white frame: open band parallel to the edge, corners rounded
    inner = [(.016, .0085), (.1065, .0085), (.1175, .030), (.1265, .0545), (.1235, .0615), (.0105, .0615), (.0085, .046)]
    fr = poly_sd(u, v, inner)
    fr = gaussian_filter(fr.astype(np.float32), .0022 / px)
    fill(WHITE, np.minimum(fr + .0013, .0013 - fr), .00016)
    # the star: white contour, red inside, cut by the frame
    im = logo("star")
    hh, w = im.shape
    t_ = np.radians(-7 if side == "R" else 7)
    e, f = (np.array([1.0, 0]), np.array([0, -1.0])) if side == "R" else (np.array([-1.0, 0]), np.array([0, -1.0]))      # reads along the armhole, top towards the neck
    e, f = e * np.cos(t_) + f * np.sin(t_), -e * np.sin(t_) + f * np.cos(t_)
    c = (.0790, .0365)                                         # sits towards the front, where the lens sees it past the seat
    x, y = (u - c[0]) * e[0] + (v - c[1]) * e[1], (u - c[0]) * f[0] + (v - c[1]) * f[1]
    S = .098
    X, Y = (x / S + .5) * (w - 1), (.5 - y * w / hh / S) * (hh - 1)
    a = map_coordinates(im, [Y, X], order=1, cval=0.0).astype(np.float32)
    m = a > .5
    from scipy.ndimage import distance_transform_edt
    sdl = (distance_transform_edt(m) - distance_transform_edt(~m)) * px       # + inside the mark
    line = np.minimum(sdl + .0011, .0013 - sdl)
    fill(WHITE, np.minimum(line, fr - .0022), .00016)
    # turned edge, double topstitch with thread, seam across the front third
    H += .0009 * sm(.0, .0016, sd) - .0004 * np.exp(-((sd - .0026) / .0010) ** 2) - .0004 * np.exp(-((sd - .0062) / .0010) ** 2)
    al = np.where(np.minimum(v, EL - v) < np.minimum(u - lo, hi - u), u, v)
    st = 0
    for row in (.0026, .0062):
        p = (al % .0029) / .0029
        st = np.maximum(st, np.exp(-((sd - row) / .00034) ** 2) * sm(.02, .12, p) * sm(.84, .74, p))
    s2 = (u - .101) * .96 + (v - .035) * .28
    p = (v % .0029) / .0029
    st = np.maximum(st, np.exp(-((s2 - .0016) / .00034) ** 2) * sm(.02, .12, p) * sm(.84, .74, p) * (sd > .004))
    H -= .0005 * np.exp(-(s2 / .0008) ** 2) * (sd > .001)
    C = C * (1 - .7 * st[..., None]) + np.clip(C * .55, 0, 1) * (.7 * st[..., None])
    H += .00030 * st
    n = noise((L, W), 500, 21, 3)
    pk = np.sin(2 * np.pi * al / .0066 + 1.5 * n) * np.exp(-((sd - .004) / .0045) ** 2)
    H += .00035 * pk
    C *= np.clip(1 + .04 * n, .8, 1.2)[..., None]
    put("epaulette" + side, C, H)


def hans_label():
    """homologation sticker for the yoke, 46 x 20 mm"""
    W, H = 1380, 600
    im = Image.new("RGB", (W, H), (214, 214, 212))
    d = ImageDraw.Draw(im)
    f = lambda s: ImageFont.truetype(FONT + SANS, s)
    d.rectangle((0, 0, W, 150), fill=(24, 24, 26))
    d.text((34, 22), "HANS", font=f(108), fill=(226, 226, 226), stroke_width=4, stroke_fill=(226, 226, 226))
    d.text((470, 44), "DEVICE  III   20\u00b0  M", font=f(74), fill=(226, 226, 226))
    d.text((34, 178), "FIA Standard 8858-2010", font=f(78), fill=(20, 20, 22), stroke_width=1, stroke_fill=(20, 20, 22))
    d.text((34, 278), "Homologation No. HSD.014.14.G", font=f(56), fill=(20, 20, 22))
    d.text((34, 352), "Date of manufacture 03.2026", font=f(56), fill=(20, 20, 22))
    d.text((34, 426), "Serial 0047 1186", font=f(56), fill=(20, 20, 22))
    r = np.random.default_rng(2)
    x = 34
    while x < 860:
        w = int(r.integers(3, 12))
        d.rectangle((x, 510, x + w, 575), fill=(20, 20, 22))
        x += w + int(r.integers(4, 11))
    for i in range(300):                                       # hologram dot
        a = i / 300
        d.ellipse((1080 + 95 * a, 300 + 95 * a, 1290 - 95 * a, 510 - 95 * a), outline=(int(150 + 70 * np.sin(a * 21)), int(165 + 60 * np.sin(a * 17 + 2)), int(185 + 60 * np.sin(a * 13 + 4))))
    im.save(T + "hans_label.png")


def tether_label():
    """sewn tab of the sliding tether, 19.5 x 34 mm: standard, date, and the orange field that shows it is the right way round"""
    W, H = 780, 1360
    im = Image.new("RGB", (W, H), (222, 221, 216))
    d = ImageDraw.Draw(im)
    f = lambda s: ImageFont.truetype(FONT + SANS, s)
    k = (22, 22, 24)
    d.rectangle((0, 1010, W, H), fill=(214, 74, 22))
    d.line([(250, 1130), (390, 1290), (540, 1060)], fill=k, width=62, joint="curve")
    for y, s, q, b in ((60, 150, "FIA", 5), (240, 84, "TETHER", 2), (350, 84, "8858-2010", 2), (480, 60, "SLIDING  TYPE", 0), (560, 60, "Made 03.2026", 0), (640, 60, "Lot 0047-1186", 0), (740, 48, "Do not cut, sew", 0), (800, 48, "or modify.", 0)):
        d.text((60, y), q, font=f(s), fill=k, stroke_width=b, stroke_fill=k)
    for x in range(20, W - 20, 44):                            # stitching round the edge
        for y in (22, H - 26):
            d.rectangle((x, y, x + 26, y + 6), fill=(60, 60, 62))
    im = im.filter(ImageFilter.GaussianBlur(1.0))
    im.save(T + "tether_label.png")


def iris(N=512):
    y, x = (np.mgrid[0:N, 0:N] + .5) / N * 2 - 1
    r, a = np.hypot(x, y), np.arctan2(y, x)
    g = np.random.default_rng(6)
    f = sum(g.normal() * np.cos(k * a + g.uniform(0, 6)) for k in range(18, 110)) / 9
    s = np.clip(.5 + .18 * f * sm(.35, .6, r), 0, 1)
    c = np.array([.20, .155, .105]) * (1 - s[..., None]) + np.array([.38, .33, .24]) * s[..., None]
    c = c * (1 - .75 * sm(.80, .98, r))[..., None]
    c = np.where((r < .36)[..., None], .012, c)
    k = sm(.96, 1.0, r)[..., None]
    c = c * (1 - k) + np.array([.80, .77, .74]) * k
    Image.fromarray((np.clip(c, 0, 1) * 255).astype(np.uint8)).save(T + "iris.png")


if __name__ == "__main__":
    epaulette("R")
    epaulette("L")
    hans_label()
    tether_label()
    iris()
    print("decals ok")
