"""Own sign artwork -> assets/world/signs. Marshal post numbers and the km plate follow the real track; no sponsors."""
from PIL import Image, ImageDraw, ImageFont
import os, urllib.request
O = os.path.expanduser("~/ring/assets/world/signs"); os.makedirs(O, exist_ok=True); F = O + "/font.ttf"
if not os.path.exists(F): urllib.request.urlretrieve("https://github.com/google/fonts/raw/main/ofl/barlowcondensed/BarlowCondensed-SemiBold.ttf", F)
FD = os.path.expanduser("~/ring/assets/world/fonts"); os.makedirs(FD, exist_ok=True)      # hand lettering for banners and road paint
for n_, u_ in (("marker", "apache/permanentmarker/PermanentMarker-Regular.ttf"), ("rock", "apache/rocksalt/RockSalt-Regular.ttf"), ("brush", "ofl/caveatbrush/CaveatBrush-Regular.ttf"), ("grace", "ofl/coveredbyyourgrace/CoveredByYourGrace.ttf"), ("gochi", "ofl/gochihand/GochiHand-Regular.ttf")):
    if not os.path.exists(f"{FD}/{n_}.ttf"): urllib.request.urlretrieve("https://github.com/google/fonts/raw/main/" + u_, f"{FD}/{n_}.ttf")
f = lambda s: ImageFont.truetype(F, s); MK = lambda s: ImageFont.truetype(os.path.expanduser("~/ring/assets/world/fonts/marker.ttf"), s)
def bd(n, w, h, bg, items):
    im = Image.new("RGB", (w, h), bg); d = ImageDraw.Draw(im)
    for it in items: it(d)
    im.save(f"{O}/{n}.png")
tx = lambda x, y, s, t, c, a="mm", ft=f: (lambda d: d.text((x, y), t, fill=c, font=ft(s), anchor=a)); rc = lambda x0, y0, x1, y1, c: (lambda d: d.rectangle((x0, y0, x1, y1), fill=c)); W, K = (184, 184, 171), (24, 26, 28)
bd("km8", 372, 516, W, [rc(8, 8, 364, 12, K), tx(186, 175, 300, "8", K), tx(186, 335, 70, "km", K), rc(40, 400, 186, 480, (22, 88, 160)), rc(186, 400, 332, 480, (232, 190, 30))])
for n in range(93, 98): bd(f"b{n}", 372, 300, W, [rc(0, 0, 372, 14, K), rc(0, 286, 372, 300, K), tx(186, 126, 262, str(n), K), rc(30, 236, 342, 243, K), tx(186, 268, 40, "FUCHSRÖHRE" if n < 97 else "ADENAUER FORST", K)])
bd("ring", 1200, 372, (20, 24, 26), [tx(600, 150, 190, "NORDSCHLEIFE", (226, 226, 222)), rc(120, 262, 1080, 272, (190, 30, 28)), tx(600, 318, 62, "20,832 km", (226, 226, 222))]); bd("plate", 200, 156, (172, 172, 160), [rc(4, 4, 196, 8, K), tx(100, 38, 46, "BETRETEN", K), tx(100, 84, 46, "VERBOTEN", (146, 34, 28)), tx(100, 128, 34, "Lebensgefahr", K)])
def weather(n, seed, fade=.30, alg=.55):      # bleached print, run-off streaks from the top edge, algae along the foot
    import numpy as np
    q = np.random.default_rng(seed); p = f"{O}/{n}.png"; a = np.asarray(Image.open(p).convert("RGB"), float) / 255; h, w = a.shape[:2]; y = np.linspace(0, 1, h)[:, None]; up = lambda sy, sx: np.asarray(Image.fromarray((q.random((sy, sx)) * 255).astype("uint8")).resize((w, h), Image.BICUBIC), float) / 255
    a = a + (np.array([.60, .60, .55]) - a) * (fade * (.35 + 1.1 * (.55 * up(5, 14) + .45 * up(40, 120))))[..., None]; st = np.clip((up(3, 170) - .56) * 3., 0, 1) * np.clip(1.15 - y, 0, 1) ** .6; a = a * (1 - .30 * st[..., None]); al = np.clip((y - .55) * 2.2, 0, 1) * np.clip(up(8, 40) * 2.2 - .5, 0, 1) * alg; a = a + (np.array([.27, .31, .18]) - a) * al[..., None]; Image.fromarray((np.clip(a, 0, 1) * 255).astype("uint8")).save(p)
BL, PW = (26, 50, 84), (172, 172, 160)      # section board: dark ground, pale print, so that it never clips and still reads as printed when it smears past
def bend(d): p = [(112, 318), (112, 232), (128, 204), (222, 160), (240, 130), (240, 112)]; d.line(p, fill=PW, width=42, joint="curve"); [d.ellipse((x - 20, y - 20, x + 20, y + 20), fill=PW) for x, y in p[1:-1]]; d.polygon([(240, 40), (186, 120), (294, 120)], fill=PW)
bd("adenauer", 1440, 360, BL, [rc(10, 10, 1430, 350, PW), rc(20, 20, 1420, 340, BL), bend, tx(352, 130, 172, "ADENAUER FORST", PW, "lm"), rc(352, 238, 1390, 246, PW), tx(352, 292, 76, "Streckenkilometer 8,5", PW, "lm")]); weather("adenauer", 5, .22)
for k in range(11): v = 8 + (3400 + 100 * k - 3696) / 1000; bd(f"hm{k}", 160, 110, W, [tx(80, 52, 84, ("%.1f" % v).replace(".", ","), K), rc(10, 96, 150, 101, (22, 88, 160))])
bd("ban0", 1600, 256, (168, 166, 152), [tx(800, 124, 190, "GRÜNE HÖLLE", (22, 62, 34), "mm", MK)]); bd("ban1", 1300, 256, (24, 52, 104), [tx(650, 124, 170, "CAMP 7  EIFEL", (232, 230, 220), "mm", MK)]); bd("ban2", 1100, 256, (196, 150, 24), [tx(550, 124, 180, "HATZE!", (26, 26, 26), "mm", MK)]); bd("sos", 160, 240, (206, 96, 20), [rc(12, 12, 148, 100, W), tx(80, 54, 66, "TEL", K), rc(60, 130, 100, 210, (40, 40, 40))])
print(sorted(os.listdir(O)))
