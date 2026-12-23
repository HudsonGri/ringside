"""Draw the three cockpit displays as image sequences from a telemetry CSV.

usage: cockpit_screens.py TELEMETRY.csv OUTDIR [--frames 350] [--fps 25] [--s0 3440] [--only cluster,center,timer] [--stills]
       cockpit_screens.py --demo OUT.csv            (writes a synthetic trace for testing)

CSV columns (header row, any order, extra ones ignored): t, speed_kmh, rpm, gear, throttle(0-1), brake(0-1), steer_deg (+ = left), lap_time(s), s (ring metres, optional: places the map dot)
Writes OUTDIR/clusterg_0001.jpg.. (2048x1024; b = redrawn with lit ring, needle and glow, c = plain fuel bar in the right-hand window, d = the gear in that window, e = steady red shift light, f = LCD gear, hood shadow), centerc_0001.jpg.. (1280x640; c = with the gear), timer_0001.png.. (512x256). Frame f shows t = (f-1)/fps.
Fonts: ../assets/fonts (Saira family, Michroma: SIL OFL, Google Fonts; DSEG: SIL OFL, keshikan). Track outline: OpenStreetMap contributors (ODbL).
"""
import sys, os, csv, math, colorsys
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
FD = next((d for d in (os.path.expanduser("~/ring/assets/fonts"), os.path.join(HERE, "fonts"), os.environ.get("RING_FONTS", "")) if d and os.path.isdir(d)), ".")
RING = [tuple(map(int, p.split(","))) for p in """-528,-1343 -604,-1321 -684,-1314 -760,-1329 -831,-1308 -875,-1242 -933,-1190 -971,-1123 -1045,-1098 -1124,-1085 -1172,-1031 -1201,-960 -1267,-914 -1332,-869 -1399,-824 -1464,-778 -1521,-722 -1571,-660 -1622,-598 -1672,-536 -1711,-467 -1718,-388 -1696,-312 -1665,-238 -1650,-160 -1638,-81 -1636,-1 -1644,79 -1654,158 -1674,235 -1704,310 -1737,382 -1770,455 -1800,529 -1829,604 -1868,673 -1924,730 -1993,770 -2066,803 -2127,850 -2103,921 -2030,953 -1956,983 -1883,1016 -1821,1064 -1756,1112 -1696,1163 -1641,1221 -1583,1276 -1521,1327 -1469,1387 -1434,1459 -1403,1533 -1392,1611 -1390,1690 -1336,1746 -1307,1814 -1330,1883 -1273,1939 -1209,1987 -1149,2039 -1096,2100 -1039,2156 -981,2211 -930,2272 -885,2338 -874,2416 -894,2493 -922,2566 -999,2576 -1072,2608 -1137,2654 -1157,2723 -1088,2763 -1019,2803 -958,2855 -937,2930 -900,3000 -850,3062 -775,3083 -700,3058 -633,3015 -567,2969 -524,2904 -465,2917 -398,2954 -319,2960 -239,2965 -159,2961 -82,2942 -9,2957 26,3028 26,3107 79,3159 153,3189 229,3215 306,3236 384,3253 463,3269 540,3290 604,3337 669,3384 740,3418 798,3375 807,3296 800,3216 800,3136 805,3056 821,2978 853,2906 906,2845 971,2799 1042,2764 1116,2734 1191,2706 1271,2705 1351,2708 1431,2702 1510,2693 1589,2684 1668,2668 1745,2646 1819,2619 1884,2572 1948,2525 2020,2490 2094,2461 2173,2471 2245,2507 2313,2549 2376,2597 2436,2650 2508,2682 2587,2695 2666,2706 2744,2726 2791,2676 2750,2611 2686,2563 2626,2511 2560,2466 2530,2406 2591,2422 2638,2484 2706,2525 2782,2549 2858,2572 2938,2583 3006,2622 3066,2674 3112,2740 3114,2817 3133,2891 3178,2957 3252,2973 3323,2938 3401,2921 3477,2896 3535,2843 3591,2787 3668,2772 3731,2726 3784,2666 3813,2594 3784,2520 3757,2445 3768,2371 3832,2325 3910,2306 3936,2234 3944,2155 3925,2082 3848,2068 3768,2074 3689,2079 3641,2023 3601,1955 3553,1891 3522,1817 3521,1738 3524,1659 3525,1579 3510,1503 3452,1449 3375,1429 3308,1387 3253,1330 3205,1266 3170,1194 3130,1125 3069,1075 3001,1034 2934,992 2856,975 2779,951 2705,923 2628,902 2548,900 2483,944 2417,987 2343,965 2276,920 2216,869 2245,801 2308,753 2382,723 2458,698 2525,660 2563,590 2581,512 2563,435 2507,379 2437,340 2367,302 2298,261 2230,220 2161,179 2093,138 2024,97 1955,56 1887,14 1818,-27 1750,-68 1681,-109 1613,-151 1545,-192 1476,-234 1409,-277 1341,-319 1273,-362 1205,-404 1138,-447 1070,-489 1002,-532 934,-574 867,-617 799,-659 731,-702 666,-747 612,-806 561,-868 510,-930 459,-991 413,-1056 377,-1128 322,-1186 266,-1243 229,-1312 151,-1316 83,-1358 16,-1319 -43,-1264 -91,-1201 -154,-1200 -192,-1270 -238,-1334 -306,-1376 -381,-1402 -456,-1379 -528,-1343""".split()]
RING_LEN = 20782.0
MAXR, RED = 9000, 8500
def font(name, size, _c={}):
    k = (name, size)
    if k not in _c: _c[k] = ImageFont.truetype(os.path.join(FD, name), size)
    return _c[k]
SX, SC, SM, SB, MI = "SairaExtraCondensed-Bold.ttf", "SairaCondensed-SemiBold.ttf", "SairaCondensed-Medium.ttf", "SairaCondensed-Bold.ttf", "Michroma.ttf"
D7, D7I, D14 = "DSEG7Classic-Bold.ttf", "DSEG7Classic-BoldItalic.ttf", "DSEG14Classic-Regular.ttf"
WHITE, GREY, DIM, AMBER, REDC, TEAL, GREEN = (236, 240, 242), (150, 158, 164), (74, 82, 88), (255, 176, 40), (255, 44, 28), (86, 206, 214), (96, 226, 120)

def telemetry(path, frames, fps):
    rows = list(csv.DictReader(open(path))); K = {k.strip().lower(): k for k in rows[0]}
    col = lambda n, dflt=0.0: np.array([float(r[K[n]] or dflt) for r in rows]) if n in K else None
    t = col("t"); ft = np.arange(frames) / fps + t[0]; out = {"t": ft - t[0]}
    for n in ("speed_kmh", "rpm", "throttle", "brake", "steer_deg", "lap_time"):
        c = col(n); out[n] = np.interp(ft, t, c) if c is not None else (ft - t[0] + 78.42 if n == "lap_time" else np.zeros(frames))
    g = col("gear"); out["gear"] = g[np.clip(np.searchsorted(t, ft, side="right") - 1, 0, len(t) - 1)].round().astype(int) if g is not None else np.full(frames, 4)
    if out["throttle"].max() > 1.5: out["throttle"] /= 100
    if out["brake"].max() > 1.5: out["brake"] /= 100
    out["dist"] = np.concatenate([[0], np.cumsum((out["speed_kmh"][1:] + out["speed_kmh"][:-1]) / 7.2 / fps)])
    s = col("s"); out["ring_s"] = np.interp(ft, t, s) if s is not None else None
    return out

def lap(t, dec=2):
    m = int(t // 60); s = t - 60 * m
    return f"{m}:{s:0{3 + dec}.{dec}f}"
def shown(T, i):
    """what a stopwatch with its own clock shows at film frame i: it refreshes 17.2 times a second, out of step with the pictures, so the hundredths look arbitrary. lap timer and centre screen share it"""
    t = float(T["lap_time"][i]); n = math.floor((t + .0213) * 17.2); return max(0.0, n / 17.2 - .0103 + .019 * ((n * .6180339) % 1.0))
def text(d, xy, s, f, fill, anchor="mm", tracking=0):
    if not tracking: d.text(xy, s, font=f, fill=fill, anchor=anchor); return
    w = sum(d.textlength(c, font=f) + tracking for c in s) - tracking; x = xy[0] - (w / 2 if anchor[0] == "m" else w if anchor[0] == "r" else 0)
    for c in s: d.text((x, xy[1]), c, font=f, fill=fill, anchor="l" + anchor[1]); x += d.textlength(c, font=f) + tracking

# ------------------------------------------------------------------ cluster
CW, CH = 2048, 1024; CX, CY, RO, RI = 1024, 850, 640, 602; A0, A1 = 196.0, -16.0   # tach sweep, degrees, counter-clockwise from +x
yy, xx = np.mgrid[0:CH, 0:CW].astype(np.float32)
_dx, _dy = xx - CX, CY - yy; _r = np.hypot(_dx, _dy); _a = np.degrees(np.arctan2(_dy, _dx)); _a = np.where(_a < -90, _a + 360, _a); _frac = (A0 - _a) / (A0 - A1)
def _band(r0, r1, soft=2.0): return np.clip((_r - r0) / soft, 0, 1) * np.clip((r1 - _r) / soft, 0, 1)
def _ramp(f):
    f = f[..., None]; a, b, c = (np.array(v, np.float32) for v in ((158, 226, 244), (255, 172, 52), (255, 46, 24)))
    return np.where(f < .90, a + (b - a) * np.clip((f - .80) / .06, 0, 1), b + (c - b) * np.clip((f - .925) / .02, 0, 1))      # ice blue, amber from 7300, red at the limiter
def _bloom(I, r=11, k=.55, tint=(.62, .92, 1.0)):
    """light that leaks round a lit sign: a blurred copy added on top"""
    a = np.asarray(I, np.float32); g = np.asarray(I.filter(ImageFilter.GaussianBlur(r)), np.float32); return a + g * k * np.array(tint, np.float32)
def cluster_static():
    v = np.clip(1 - np.hypot((xx - CX) / 1250, (yy - 560) / 760), 0, 1)[..., None]; on = ((_frac >= 0) & (_frac <= 1)).astype(np.float32); soft_on = np.clip((_frac + .05) / .05, 0, 1) * np.clip((1.05 - _frac) / .05, 0, 1); C_ = _ramp(np.clip(_frac, 0, 1))
    im = np.array((4, 6, 9), np.float32) + v * np.array((8, 13, 18), np.float32)
    im += (np.exp(-np.clip(RI - _r, 0, None) / 120) * (_r < RI + 3) * soft_on * .115)[..., None] * C_ + (np.exp(-np.clip(_r - RO, 0, None) / 42) * (_r > RO - 3) * soft_on * .10)[..., None] * C_      # backlight haze on both sides of the ring
    trk = (_band(RI, RO) * on)[..., None]; im = im * (1 - trk) + trk * (np.array((15, 23, 29), np.float32) + 10 * np.clip((_r[..., None] - RI) / (RO - RI), 0, 1)); hot = _frac * MAXR
    im += trk * (hot >= RED)[..., None] * np.array((190, 14, 6), np.float32) + trk * ((hot >= 7300) & (hot < RED))[..., None] * np.array((62, 38, 6), np.float32)
    im += (_band(RI - 12, RI - 2, 2.5) * on * .92)[..., None] * C_ + (np.exp(-((_r - (RI - 7)) / 20) ** 2) * on * .26)[..., None] * C_      # the lit ring and its glow
    I = Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)); S = Image.new("RGB", (CW, CH)); d = ImageDraw.Draw(S)
    for i in range(0, 91):
        f = i / 90; a = math.radians(A0 + (A1 - A0) * f); c, s = math.cos(a), math.sin(a); big = i % 10 == 0; mid = i % 5 == 0; r1 = RI - 20; r0 = r1 - (52 if big else 32 if mid else 20)
        d.line([(CX + r0 * c, CY - r0 * s), (CX + r1 * c, CY - r1 * s)], fill=REDC if f * MAXR >= RED else (232, 244, 250) if big else (134, 160, 172), width=13 if big else 8 if mid else 5)
        if big: d.text((CX + (RI - 128) * c, CY - (RI - 128) * s), str(i // 10), font=font(SB, 78), fill=REDC if i >= 85 else (226, 240, 247), anchor="mm")
    text(d, (CX - 185, 742), "km/h", font(SM, 50), GREY); text(d, (CX + 215, 812), "GEAR", font(MI, 24), DIM, tracking=3); d.line([(CX + 20, 520), (CX + 20, 760)], fill=(44, 52, 57), width=3)      # gear sits right of centre: that half stays visible past rim and paddle
    text(d, (CX + 292, 905), "CORSA", font(MI, 30), AMBER, tracking=5); text(d, (CX - 292, 905), "ESC OFF", font(MI, 26), (236, 190, 60), tracking=3)
    for x0 in (36, 1700):   # side pods
        d.rounded_rectangle([x0, 250, x0 + 312, 960], 26, outline=(44, 52, 57), width=3, fill=(8, 11, 13))
    text(d, (192, 296), "OIL", font(MI, 26), GREY, tracking=3); text(d, (192, 640), "WATER", font(MI, 26), GREY, tracking=3)
    text(d, (1856, 296), "TYRES  °C", font(MI, 24), GREY, tracking=2); text(d, (1856, 716), "BEST", font(MI, 24), GREY, tracking=3)
    # car silhouette between the tyre temps
    d.rounded_rectangle([1800, 372, 1912, 640], 34, outline=(120, 130, 136), width=4); d.rounded_rectangle([1822, 446, 1890, 560], 14, outline=(84, 92, 98), width=3)
    for wx in (1776, 1914):
        for wy in (392, 560): d.rounded_rectangle([wx, wy, wx + 22, wy + 62], 6, fill=(128, 138, 143))
    return Image.fromarray(np.clip(np.maximum(np.asarray(I, np.float32), 0) + _bloom(S, 10, .50), 0, 255).astype(np.uint8))
def right_panel():
    """what shows through the narrow window right of the dial: a slim bar of fuel in dull amber, and beside it the gear (drawn per frame by gear_window): the big digit in the dial sits behind the driver's fist, this one the lens always sees. the dial's ring ends at the divider"""
    I = Image.new("RGB", (CW, CH), (6, 8, 10)); d = ImageDraw.Draw(I)
    for k in range(10): y1 = 806 - 28 * k; d.rectangle([1634, y1 - 19, 1664, y1], fill=(108, 74, 28) if k < 6 else (24, 27, 29))
    return np.asarray(I)
def gear_digit(d, box, g, size, hot):
    """the gear as a big plain digit; for a quarter of a second after a change dark on a light plate, as race displays do"""
    x0, y0, x1, y1 = box; s = "N" if g == 0 else "R" if g < 0 else str(g)
    if hot: d.rounded_rectangle(box, 16, fill=(150, 214, 226))
    text(d, ((x0 + x1) / 2, (y0 + y1) / 2 + size * .012), s, font(SX, size), (8, 12, 15) if hot else (214, 224, 229))
_yy, _xx = np.mgrid[0:CH, 0:CW].astype(np.float32); _q = np.clip((_yy - 215 - 60 * ((_xx - CX) / 900) ** 2) / 210, 0, 1); HOOD = (.44 + .56 * _q * _q * (3 - 2 * _q))[..., None]      # the hood keeps the light off the upper quarter: the picture sinks back there
def gear_lcd(o, box, g, hot):
    """the gear beside the dial as a real liquid crystal digit: seven segments with gaps, the unlit ones just visible, a fine pixel grid over all of it. For six frames after a change dark on a lit field, at two thirds of the old brightness"""
    x0, y0, x1, y1 = box; w, h = x1 - x0, y1 - y0; L = Image.new("RGB", (w, h), (92, 131, 139) if hot else (6, 8, 10)); d = ImageDraw.Draw(L); f = font(D7, 158); d.text((w / 2, h / 2), "8", font=f, fill=(80, 116, 123) if hot else (17, 20, 22), anchor="mm"); d.text((w / 2, h / 2), str(max(g, 0)), font=f, fill=(6, 10, 12) if hot else (206, 216, 220), stroke_width=3, stroke_fill=(6, 10, 12) if hot else (206, 216, 220), anchor="mm"); a = np.asarray(L.filter(ImageFilter.GaussianBlur(1.1)), np.float32); yy, xx = np.mgrid[0:h, 0:w]; a = a * np.where((yy % 9 < 1.8) | (xx % 9 < 1.8), .60, 1.05)[..., None]; o[y0:y1, x0:x1] = np.clip(a, 0, 255).astype(np.uint8)
def cluster(f):
    T = _T; i = f - 1; rpm, spd, g = T["rpm"][i], T["speed_kmh"][i], int(T["gear"][i]); fr = min(rpm / MAXR, 1.0)
    im = np.asarray(_S["cluster"], np.float32).copy(); col = _ramp(np.clip(_frac, 0, 1))
    on = np.clip((fr - _frac) * 420, 0, 1) * (_frac >= 0); b = _band(RI + 5, RO - 5) * on; shade = .50 + .45 * np.clip((_r - RI) / (RO - RI), 0, 1) ** 1.4
    im = im * (1 - b[..., None]) + col * (b * shade)[..., None]; im += col * (np.exp(-np.abs(_r - (RI + RO) / 2) / 50) * np.clip((fr - _frac) * 40, 0, 1) * (_frac >= -.02) * .12)[..., None]
    da = np.radians(_a - (A0 + (A1 - A0) * fr)); al, pe = _r * np.cos(da), np.abs(_r * np.sin(da)); rm = np.clip((al - 318) / 30, 0, 1) * np.clip((RO + 8 - al) / 3, 0, 1); w = 11.5 - 5.5 * np.clip((al - 318) / (RO - 318), 0, 1)      # needle: red blade with a hot core and its own glow
    im += (np.exp(-(pe / 30) ** 1.25) * rm * .50)[..., None] * np.array((255, 58, 18), np.float32); k = np.clip((w - pe) / 1.8, 0, 1) * rm; im = im * (1 - k[..., None]) + k[..., None] * np.array((255, 74, 34), np.float32); k = np.clip((w * .34 - pe) / 1.6, 0, 1) * rm; im = im * (1 - k[..., None]) + k[..., None] * np.array((255, 222, 200), np.float32)
    S = Image.new("RGB", (CW, CH)); d = ImageDraw.Draw(S); flash = bool((T["gear"][i:i + 10] > g).any())      # shift light: steady red for the last nine frames before an upshift, never before a downshift
    text(d, (CX + 215, 632), "N" if g == 0 else "R" if g < 0 else str(g), font(SX, 300), REDC if flash else (232, 243, 248))
    text(d, (CX - 185, 640), f"{spd:.0f}", font(SB, 148), (226, 240, 247))
    n = 12; lit = int(np.clip((rpm - 6200) / (RED - 6200), 0, 1) * n + .001)     # shift lamps
    for k in range(n):
        x = CX - 330 + k * 60; c = (TEAL if k < 5 else AMBER if k < 9 else REDC); c = c if k < lit and not (flash and k > 8) else (22, 27, 30)
        d.rounded_rectangle([x, 34, x + 46, 62], 10, fill=c)
    t = T["t"][i]; oil, wat = 108 + 1.6 * math.sin(t * .21) + .25 * t, 94 + .8 * math.sin(t * .3 + 1)
    for y, v, lo, hi in ((400, oil, 60, 150), (744, wat, 50, 130)):
        text(d, (192, y), f"{v:.0f}°", font(SC, 116), (226, 240, 247)); q = (v - lo) / (hi - lo)
        for k in range(14): d.rectangle([64 + k * 18, y + 92, 64 + k * 18 + 12, y + 122], fill=((158, 226, 244) if k / 14 < q and k < 11 else AMBER if k / 14 < q else (34, 40, 44)))
    lat = -np.interp(t, T["t"], T["steer_deg"]) * spd * 6e-4
    for (x, y, b0, sgn) in ((1738, 424, 81, 1), (1975, 424, 79, -1), (1738, 592, 86, 1), (1975, 592, 85, -1)):
        text(d, (x, y), f"{b0 + sgn * 1.4 * lat + .12 * t:.0f}", font(SC, 58), GREEN)
    text(d, (1856, 790), lap(T["best"]), font(SC, 78), (226, 240, 247)); dl = T["delta"][i]
    d.rounded_rectangle([1742, 846, 1970, 930], 14, fill=(14, 74, 34) if dl < 0 else (88, 18, 10)); text(d, (1856, 886), f"{dl:+.2f}", font(SC, 70), (190, 255, 205) if dl < 0 else (255, 200, 190))
    m = np.asarray(S, np.float32).max(2, keepdims=True) > 14; o = np.clip(np.where(m, 0, im) + _bloom(S, 12, .50), 0, 255).astype(np.uint8); o[:, 1588:] = _S["right"][:, 1588:]; gear_lcd(o, (1680, 556, 1814, 778), g, bool(i > 5 and T["gear"][i - 6] != g)); return Image.fromarray(np.clip(o * HOOD, 0, 255).astype(np.uint8))

# ------------------------------------------------------------------ centre screen: track page
MW, MH = 1280, 640
def _map():
    P = np.array(RING, float); mn, mx = P.min(0), P.max(0); k = min(560 / (mx[0] - mn[0]), 500 / (mx[1] - mn[1])); Q = (P - (mn + mx) / 2) * k
    return np.c_[330 + Q[:, 0], 322 - Q[:, 1]]
def center_static():
    I = Image.new("RGB", (MW, MH), (6, 8, 10)); d = ImageDraw.Draw(I)
    for y in range(0, MH, 4): d.line([(0, y), (MW, y)], fill=(8, 11, 13))
    M = [tuple(p) for p in _map()]; d.line(M, fill=(52, 60, 65), width=17, joint="curve"); d.line(M, fill=(206, 212, 214), width=7, joint="curve")
    x, y = M[0]; d.line([(x - 16, y - 12), (x + 16, y + 12)], fill=REDC, width=7)
    text(d, (40, 40), "NORDSCHLEIFE", font(MI, 25), GREY, "lm", 3); text(d, (40, 604), "20.832 km", font(SM, 32), DIM, "lm")
    d.line([(676, 28), (676, 612)], fill=(40, 47, 51), width=3)
    text(d, (712, 44), "LAP 4", font(MI, 25), GREY, "lm", 3); text(d, (1184, 352), "GEAR", font(MI, 20), GREY, tracking=2); text(d, (712, 244), "DELTA", font(MI, 22), GREY, "lm", 2); text(d, (990, 244), "SPEED", font(MI, 22), GREY, "lm", 2)
    text(d, (712, 404), "THR", font(MI, 20), GREY, "lm"); text(d, (712, 456), "BRK", font(MI, 20), GREY, "lm")
    return I
def center(f):
    T = _T; i = f - 1; I = _S["center"].copy(); d = ImageDraw.Draw(I); M = _map(); s = (T["ring_s"][i] if T["ring_s"] is not None else T["s0"] + T["dist"][i]) / RING_LEN * (len(M) - 1)
    k0 = 0; pts = [tuple(p) for p in M[k0:int(s) + 1]]; q = M[int(s)] + (M[int(s) + 1] - M[int(s)]) * (s % 1); pts.append(tuple(q))
    d.line(pts, fill=AMBER, width=8, joint="curve"); d.ellipse([q[0] - 21, q[1] - 21, q[0] + 21, q[1] + 21], fill=(60, 30, 4)); d.ellipse([q[0] - 14, q[1] - 14, q[0] + 14, q[1] + 14], fill=(255, 92, 28), outline=WHITE, width=3)
    g = int(T["gear"][i]); gear_digit(d, (1128, 88, 1240, 330), g, 252, bool(i > 5 and T["gear"][i - 6] != g)); text(d, (712, 142), lap(shown(T, i)), font(SB, 142), WHITE, "lm")
    dl = T["delta"][i]; text(d, (712, 316), f"{dl:+.2f}", font(SB, 100), GREEN if dl < 0 else REDC, "lm"); text(d, (990, 316), f"{T['speed_kmh'][i]:.0f}", font(SB, 100), WHITE, "lm")
    for y, v, c in ((404, T["throttle"][i], GREEN), (456, T["brake"][i], REDC)):
        d.rounded_rectangle([800, y - 14, 1240, y + 14], 6, fill=(24, 29, 32)); w = 440 * float(np.clip(v, 0, 1))
        if w > 8: d.rounded_rectangle([800, y - 14, 800 + w, y + 14], 6, fill=c)
    d.rectangle([712, 496, 1240, 612], fill=(10, 14, 16)); n = 150; j = np.clip(np.arange(i - n + 1, i + 1), 0, None); v = T["speed_kmh"][j]
    P = [(712 + 528 * a / (n - 1), 608 - 108 * np.clip((b - 120) / 150, 0, 1)) for a, b in enumerate(v)]; d.line(P, fill=TEAL, width=5, joint="curve")
    return I

# ------------------------------------------------------------------ lap timer: transflective LCD, green backlight
def timer(f):
    """1024x496 positive LCD: seven-segment lap time with ghost segments, delta with centre-zero bar, lap, predicted time, status icons"""
    T = _T; i = f - 1; W, H = 1024, 496; y, x = np.mgrid[0:H, 0:W].astype(np.float32); g = .90 + .16 * np.exp(-((x - 60) / 420) ** 2) - .10 * (y / H) + .05 * np.exp(-((x - W) / 260) ** 2); I = Image.fromarray(np.clip(np.array((156, 170, 126), np.float32) * g[..., None], 0, 255).astype(np.uint8)); ink, ghost = (24, 30, 22), (143, 156, 115)
    j = i - (i % 2); t = shown(T, i); m = int(t // 60); s = t - 60 * m; dl = T["delta"][j]; L, G_ = Image.new("L", (W, H), 0), Image.new("L", (W, H), 0); d, dg = ImageDraw.Draw(L), ImageDraw.Draw(G_)
    d.text((26, 42), "LAP", font=font(SB, 44), fill=255, anchor="lm"); dg.text((190, 64), "88", font=font(D7I, 50), fill=255, anchor="rs"); d.text((190, 64), "4", font=font(D7I, 50), fill=255, anchor="rs"); d.text((330, 42), "GPS", font=font(SB, 38), fill=255, anchor="lm")
    for k in range(5): d.rectangle([402 + k * 15, 58 - 8 - k * 7, 412 + k * 15, 58], fill=255 if k < 4 else 60)
    d.text((560, 42), "REC", font=font(SB, 38), fill=255 if (f // 12) % 2 else 40, anchor="lm"); d.rounded_rectangle([888, 24, 980, 62], 6, outline=255, width=5); d.rectangle([980, 36, 990, 50], fill=255); [d.rectangle([897 + k * 20, 33, 911 + k * 20, 53], fill=255) for k in range(3)]; d.line([(20, 84), (W - 20, 84)], fill=255, width=4)
    dg.text((994, 300), "8:88.88", font=font(D7I, 196), fill=255, anchor="rs"); d.text((994, 300), f"{m}:{s:05.2f}", font=font(D7I, 196), fill=255, anchor="rs"); d.line([(20, 336), (W - 20, 336)], fill=255, width=4)
    d.text((26, 392), "\u0394", font=font("Saira.ttf", 60), fill=255, anchor="lm"); dg.text((330, 424), "-8.88", font=font(D7I, 80), fill=255, anchor="rs"); d.text((330, 424), f"{'-' if dl < 0 else ''}{abs(dl):.2f}", font=font(D7I, 80), fill=255, anchor="rs"); d.text((470, 368), "PRED", font=font(SB, 34), fill=255, anchor="lm"); d.text((470, 412), lap(T["best"] + dl, 1), font=font(SB, 58), fill=255, anchor="lm"); d.text((760, 368), "BEST", font=font(SB, 34), fill=255, anchor="lm"); d.text((760, 412), lap(T["best"], 1), font=font(SB, 58), fill=255, anchor="lm")
    d.rectangle([24, 452, W - 24, 482], outline=255, width=3); c = W / 2; w = np.clip(dl / 1.0, -1, 1) * (W / 2 - 30); d.rectangle([min(c, c + w), 457, max(c, c + w), 477], fill=255); d.line([(c, 444), (c, 488)], fill=255, width=5); [d.line([(c + k * 122, 468), (c + k * 122, 482)], fill=255, width=3) for k in range(-3, 4)]
    I.paste(ghost, (0, 0), G_); sh = L.filter(ImageFilter.GaussianBlur(4)).point(lambda v: v // 2); I.paste((110, 120, 87), (6, 8), sh); I.paste(ink, (0, 0), L); return I
# ------------------------------------------------------------------ GoPro rear screen: overlay only (transparent), drawn over the live feed by the material; standin() is the still used until the feed exists
def standin():
    W, H = 640, 360; y, x = np.mgrid[0:H, 0:W].astype(np.float32); hz = 170; sky = np.array((186, 194, 202), np.float32) - (y / hz)[..., None] * 16; d = np.clip((y - hz) / (H - hz), 1e-3, 1); half = 26 + 420 * d; road = np.abs(x - W * .5) < half; edge = np.abs(np.abs(x - W * .5) - half * .93) < 2 + 7 * d; g = np.where(road[..., None], np.array((92, 94, 98), np.float32), np.array((70, 78, 48), np.float32)); g = np.where(edge[..., None], 214, g); v = np.where((y < hz)[..., None], sky, g); h = 60 + 46 * np.sin(x * .031 + 1) * np.sin(x * .013) + 90 * (np.abs(x - W * .5) / W * 2) ** 1.5; v = np.where(((y < hz) & (y > hz - h))[..., None], np.array((58, 62, 44), np.float32), v); v = np.where((y > 262)[..., None], np.array((34, 36, 40), np.float32), v); return Image.fromarray(v.clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.6))
def gohud(f):
    T = _T; i = f - 1; W, H = 768, 512; v = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(v); on = int(T["t"][i] * 2) % 2 == 0; s = 847 + T["t"][i]; w_ = (255, 255, 255, 255)
    for k in range(34): a = int(120 * (1 - k / 34)); d.line([(0, 40 + k), (W, 40 + k)], fill=(0, 0, 0, a)); d.line([(0, H - 41 - k), (W, H - 41 - k)], fill=(0, 0, 0, a))
    d.rectangle([0, 0, W, 39], fill=(0, 0, 0, 255)); d.rectangle([0, H - 40, W, H], fill=(0, 0, 0, 255))
    if on: d.ellipse([24, 17, 54, 47], fill=(255, 40, 34, 255))
    d.text((68, 34), f"{int(s // 60):02d}:{int(s % 60):02d}", font=font(SB, 52), fill=w_, anchor="lm"); d.text((W - 92, 34), "61%", font=font(SC, 42), fill=w_, anchor="rm"); d.rounded_rectangle([W - 80, 20, W - 28, 47], 5, outline=w_, width=4); d.rectangle([W - 74, 26, W - 45, 41], fill=w_); d.rectangle([W - 27, 28, W - 21, 39], fill=w_)
    d.text((W / 2, H - 32), "5.3K  |  50  |  W", font=font(SB, 46), fill=w_, anchor="mm"); d.text((26, H - 32), "1H:12", font=font(SC, 40), fill=w_, anchor="lm"); ro = float(T["ay"][i]) * 1.6 if "ay" in T else 0.0; c, n = np.cos(np.radians(ro)), np.sin(np.radians(ro))
    for a, b in ((-92, -34), (34, 92)): d.line([(W / 2 + a * c, H / 2 + a * n), (W / 2 + b * c, H / 2 + b * n)], fill=(255, 255, 255, 190), width=4)
    d.line([(W / 2 - 14, H / 2), (W / 2 + 14, H / 2)], fill=(255, 206, 40, 220), width=4); return v
DRAW = {"clusterg": cluster, "centerc": center, "timerb": timer, "gohud": gohud}; EXT = {"clusterg": "jpg", "centerc": "jpg", "timerb": "png", "gohud": "png"}
def _init(path, frames, fps, s0, out="."):
    global _T, _S, _OUT
    _OUT = os.path.abspath(out)
    _T = telemetry(path, frames, fps); _T["s0"] = s0; t = _T["t"]; _T["best"] = 429.61
    _T["delta"] = -.34 - .012 * t + .05 * np.sin(t * .8); _S = {"cluster": cluster_static(), "right": right_panel(), "center": center_static()}
def _one(a):
    k, f, out = a; im = DRAW[k](f); p = f"{out}/{k}_{f:04d}.{EXT[k]}"
    im.save(p, quality=94, subsampling=0) if EXT[k] == "jpg" else im.save(p)
def demo(path):
    fps = 100; t = np.arange(0, 16, 1 / fps); v = np.interp(t, [0, 3.2, 3.3, 8.2, 8.3, 11.0, 12.2, 14, 16], [186, 214, 214, 246, 246, 256, 252, 196, 150]); g = np.where(t < 3.2, 4, np.where(t < 8.2, 5, 6)); g = np.where(t > 13.0, 5, g); g = np.where(t > 13.7, 4, g)
    rpm = v * np.select([g == 4, g == 5, g == 6], [39.2, 33.0, 28.6]); thr = np.where(t < 12.1, 1.0, 0.0); thr[(abs(t - 3.25) < .05) | (abs(t - 8.25) < .05)] = .1; br = np.clip((t - 12.3) * 4, 0, .9); st = 14 * np.sin(t * .9) * np.exp(-t / 14)
    with open(path, "w") as f:
        f.write("t,speed_kmh,rpm,gear,throttle,brake,steer_deg,lap_time\n")
        for r in zip(t, v, rpm, g, thr, br, st, t + 78.42): f.write(",".join(f"{x:.4f}" for x in r) + "\n")
if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "--demo": demo(a[1]); sys.exit()
    def opt(n, d): return type(d)(a[a.index(n) + 1]) if n in a else d
    src, out = a[0], a[1]; fps, s0 = opt("--fps", 25.0), opt("--s0", 3345.0); ts_ = [float(q["t"]) for q in csv.DictReader(open(src))]; frames = opt("--frames", 0) or int(round((ts_[-1] - ts_[0]) * fps)) + 1; ks = opt("--only", "clusterg,centerc,timerb,gohud").split(",")
    os.makedirs(out, exist_ok=True); fr = [1, frames // 2, frames] if "--stills" in a else range(1, frames + 1)
    with Pool(min(8, os.cpu_count()), _init, (src, frames, fps, s0, out)) as p: p.map(_one, [(k, f, out) for f in fr for k in ks], chunksize=4)
    print("screens:", len(fr) * len(ks), "images ->", out)
