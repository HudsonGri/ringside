"""Small tileable maps used by the driver materials (all generated here, nothing borrowed): webbing, carbon twill, wear (scratches / dust / smudges).
python driver_maps.py -> driver/tex/{web_color,web_height,carbon,wear}.png"""
import os
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter


def save(a, n, bits=8):
    a = np.clip(a, 0, 1)
    Image.fromarray((a * (65535 if bits == 16 else 255) + .5).astype(np.uint16 if bits == 16 else np.uint8)).save(f"driver/tex/{n}.png", compress_level=3)


def webbing(N=1024):
    """50 mm x 50 mm of seat-belt webbing; u across, v along. fine warp cords in five herringbone lanes, tubular selvedge"""
    v, u = np.mgrid[0:N, 0:N] / N
    cords = 50
    lane = np.abs(((u * 5) % 1) - .5) * 2
    w = u * cords
    k = v * 50 + 3.0 * lane                                    # herringbone phase
    c = np.abs(np.sin(np.pi * w))                             # cord profile
    t = .5 + .5 * np.sin(2 * np.pi * (k + .5 * (np.floor(w) % 2)))
    h = .55 * c ** .6 + .30 * t * c
    e = np.minimum(u, 1 - u) * 50
    h += .35 * np.exp(-((e - 1.0) / .8) ** 2)
    rng = np.random.default_rng(3)
    n = gaussian_filter(rng.normal(size=(N, N)), (6, .8), mode="wrap")
    n2 = gaussian_filter(rng.normal(size=(N, N)), 30, mode="wrap")
    h += .10 * n / n.std() * .5
    save(h / 1.4, "web_height", 16)
    f = .72 + .28 * (h - h.min()) / (h.max() - h.min()) + .025 * n / n.std() + .03 * n2 / n2.std()
    save(f, "web_shade")


def carbon(N=1024, tows=10):
    """2x2 twill, tows x tows; R: tow lightness, G: direction (0 warp, 1 weft), B: height"""
    y, x = np.mgrid[0:N, 0:N] / N * tows
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    warp = ((i - j) % 4) < 2
    fx, fy = x - i, y - j
    prof = np.where(warp, np.sin(np.pi * fx), np.sin(np.pi * fy)) ** .5
    fib = np.random.default_rng(1).normal(size=(N, N))
    fw = gaussian_filter(fib, (14, .6), mode="wrap")
    ff = gaussian_filter(fib, (.6, 14), mode="wrap")
    f = np.where(warp, fw / fw.std(), ff / ff.std())
    save(np.stack([.55 + .12 * f + .2 * (prof - .5), np.where(warp, 0., 1.), prof], -1), "carbon")


def wear(N=2048):
    """R: hairline scratches, G: dust specks, B: finger smudges / wipe marks. 0.25 m tile"""
    rng = np.random.default_rng(11)

    def lines(n, lmin, lmax, wmin, wmax, amin, amax, curve, S=2):
        im = Image.new("L", (N * S, N * S), 0)
        d = ImageDraw.Draw(im)
        for _ in range(n):
            x, y = rng.uniform(0, N, 2)
            a = rng.uniform(0, 2 * np.pi)
            L = rng.uniform(lmin, lmax) * N
            c = rng.normal() * curve
            t = np.linspace(-.5, .5, 24)
            px = x + L * np.cumsum(np.cos(a + c * t)) / 24
            py = y + L * np.cumsum(np.sin(a + c * t)) / 24
            v = int(255 * rng.uniform(amin, amax))
            for ox in (-N, 0, N):
                for oy in (-N, 0, N):
                    if (px + ox).max() > 0 and (px + ox).min() < N and (py + oy).max() > 0 and (py + oy).min() < N:
                        d.line([((p + ox) * S, (q + oy) * S) for p, q in zip(px, py)], fill=v, width=max(1, int(rng.uniform(wmin, wmax) * S)))
        return np.asarray(im.resize((N, N), Image.BOX), np.float32) / 255

    s = lines(900, .01, .10, .5, .9, .15, .7, .8) + lines(45, .05, .3, .6, 1.3, .3, .9, .5)
    g = np.zeros((N, N), np.float32)
    im = Image.new("L", (N * 2, N * 2), 0)
    d = ImageDraw.Draw(im)
    for _ in range(5200):
        x, y = rng.uniform(0, 2 * N, 2)
        r = .5 + rng.exponential(.75)
        d.ellipse((x - r, y - r * rng.uniform(.6, 1), x + r, y + r), fill=int(255 * rng.uniform(.25, 1)))
    g = np.asarray(im.resize((N, N), Image.BOX), np.float32) / 255
    n = gaussian_filter(rng.normal(size=(N, N)), 70, mode="wrap")
    m = gaussian_filter(rng.normal(size=(N, N)), (5, 46), mode="wrap")
    b = np.clip(.5 + .28 * n / n.std(), 0, 1) * np.clip(.5 + .22 * m / m.std(), 0, 1)
    for _ in range(26):                                       # finger prints: ridged ovals
        x, y = rng.uniform(80, N - 80, 2)
        a, rr = rng.uniform(0, np.pi), rng.uniform(44, 62)
        yy, xx = np.mgrid[int(y) - 80:int(y) + 80, int(x) - 80:int(x) + 80]
        dx, dy = (xx - x) * np.cos(a) + (yy - y) * np.sin(a), -(xx - x) * np.sin(a) + (yy - y) * np.cos(a)
        q = np.hypot(dx / 1.0, dy / 1.5)
        e = np.clip((rr - q) / 14, 0, 1)
        b[yy, xx] = np.maximum(b[yy, xx], e * (.55 + .4 * np.sin(np.hypot(dx, dy * .8 + 18) * .9)) * rng.uniform(.4, .9))
    save(np.stack([s, g, b], -1), "wear")


if __name__ == "__main__":
    os.makedirs("driver/tex", exist_ok=True)
    webbing()
    carbon()
    wear()
    print("maps ok")
