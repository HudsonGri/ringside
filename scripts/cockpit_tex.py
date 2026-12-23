"""Texture set for the cockpit. usage: cockpit_tex.py OUTDIR [fetch|make|all]
fetch: ambientCG CC0 maps (roughness + displacement only, greyscale) and one Poly Haven CC0 overcast HDRI for test renders
make : own maps - carbon 2x2 twill, harness webbing, windscreen dirt masks, sticker atlas, extinguisher label, suede mottling"""
import sys, os, io, json, zipfile, math, urllib.request, urllib.parse
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
OUT = sys.argv[1]; what = sys.argv[2] if len(sys.argv) > 2 else "all"; os.makedirs(OUT, exist_ok=True)
UA = {"User-Agent": "ring-film-research/1.0"}
FD = next((d for d in (os.path.expanduser("~/ring/assets/fonts"), os.environ.get("RING_FONTS", "")) if d and os.path.isdir(d)), ".")
def get(u): return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=300).read()
def fetch():
    want = {"Leather026": ("2K", ("Roughness", "Displacement")), "Plastic012A": ("1K", ("Roughness", "Displacement")), "Rubber004": ("1K", ("Roughness", "Displacement")), "Carpet016": ("1K", ("Color", "Displacement")),
            "Fingerprints005": ("2K", None), "Smear005": ("2K", None), "Scratches003": ("2K", None), "SurfaceImperfections013": ("2K", None), "SurfaceImperfections015": ("2K", None), "Foam003": ("1K", ("Displacement", "Color")), "Metal009": ("1K", ("Roughness", "Displacement"))}
    for a, (res, maps) in want.items():
        if any(f.startswith(a + "_") for f in os.listdir(OUT)): continue
        try:
            z = zipfile.ZipFile(io.BytesIO(get(f"https://ambientcg.com/get?file={a}_{res}-JPG.zip"))); names = [n for n in z.namelist() if n.lower().endswith((".jpg", ".png"))]
            for n in names:
                k = n.rsplit(".", 1)[0].split("_")[-1]
                if maps and k not in maps: continue
                if k in ("NormalDX", "NormalGL", "Color") and not (maps and k in maps): continue
                im = Image.open(io.BytesIO(z.read(n))); im = im.convert("RGB") if k == "Color" else im.convert("L"); im.save(f"{OUT}/{a}_{k}.jpg", quality=92)
            print("ok", a, [f for f in os.listdir(OUT) if f.startswith(a + "_")], "of", names, flush=True)
        except Exception as e: print("ERR", a, repr(e)[:160], flush=True)
    if not os.path.exists(OUT + "/test.hdr"):
        for h in ("mossy_forest", "kloofendal_overcast_puresky", "forest_slope"):
            try: open(OUT + "/test.hdr", "wb").write(get(f"https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/{h}_2k.hdr")); print("ok hdri", h); break
            except Exception as e: print("ERR hdri", h, repr(e)[:120])
def F(n, s): return ImageFont.truetype(os.path.join(FD, n), s)
def save(a, n): Image.fromarray(np.clip(a * 255 + .5, 0, 255).astype(np.uint8)).save(f"{OUT}/{n}")
def fbm(h, w, octs, seed, px=True):
    """tileable-ish value noise"""
    r = np.random.default_rng(seed); out = np.zeros((h, w), np.float32); amp = 1; tot = 0
    for o in octs:
        g = r.random((o, o * w // h if w >= h else o), dtype=np.float32); g = np.pad(g, ((0, 1), (0, 1)), mode="wrap"); im = Image.fromarray(g).resize((w + w // g.shape[1] + 1, h + h // g.shape[0] + 1), Image.BICUBIC); out += amp * np.asarray(im)[:h, :w]; tot += amp; amp *= .55
    return out / tot
def carbon():
    """R: 0 warp / 1 weft, G: height of the tow crown, B: resin/fibre streak variation. One tile = 8x8 tows (16 mm for 2 mm tows)"""
    n, T = 1024, 8; c = n // T; y, x = np.mgrid[0:n, 0:n]; i, j = x // c, y // c; u, v = (x % c + .5) / c, (y % c + .5) / c; weft = ((i + j) % 4) < 2
    # crown across the tow, falling where it dives under its neighbour
    run = np.where(weft, (i + j) % 4 + u, (i + j) % 4 - 2 + (1 - 0) * v * 0 + ((j + i) % 4 - 2) * 0 + v); along = np.where(weft, ((i + j) % 4 + u) / 2, (((i + j) % 4 - 2) + v) / 2)
    across = np.where(weft, v, u); h = np.sqrt(np.clip(1 - (2 * across - 1) ** 2 * .92, 0, 1)) * (.45 + .55 * np.sin(np.pi * np.clip(along, 0, 1)) ** .6)
    r = np.random.default_rng(3); s1 = r.random((n, 1)).repeat(n, 1); s2 = r.random((1, n)).repeat(n, 0); st = np.where(weft, s1, s2); tow = r.random((T, T))[j, i]
    save(np.dstack([weft.astype(float), h * (1 - .10 * st), .5 * st + .5 * tow]), "carbon_twill.png")
def webbing():
    """50 mm harness webbing: 512 px across = 50 mm, tile 25 mm along. R height, G albedo factor"""
    w, h = 1024, 512; y, x = np.mgrid[0:h, 0:w].astype(float); n = 34; u = x / w * n; v = y / h * 14; k = np.floor(u); a = .5 + .5 * np.cos(2 * np.pi * (u - k - .5)); tw = (v + k * .5) % 1.0; b = .55 + .45 * np.sin(np.pi * tw); hgt = a ** .5 * b
    edge = np.minimum(x, w - x) / w; e = np.clip((.035 - edge) / .035, 0, 1); hgt = hgt * (1 - e) + e * (.75 + .25 * np.sin(v * 6.283 * 2)); alb = .80 + .20 * hgt + .10 * (fbm(h, w, (4, 9, 40), 5) - .5); stripe = (abs(x / w - .28) < .012) | (abs(x / w - .72) < .012); alb = np.where(stripe, alb * .72, alb)
    save(np.dstack([hgt, np.clip(alb, 0, 1), np.zeros_like(hgt)]), "webbing.png")
def screen_dirt():
    """windscreen masks, 4096x2048, u = left..right, v = bottom..top. R haze + wiper arcs, G dust specks, B insects/stone chips"""
    W, H = 4096, 2048; y, x = np.mgrid[0:H, 0:W].astype(np.float32); u, v = x / W, 1 - y / H; r = np.random.default_rng(11)
    haze = .10 + .16 * fbm(H, W, (3, 6, 12, 30), 1) + .22 * np.clip(1 - v * 5.5, 0, 1) ** 1.5 + .10 * np.clip(1 - np.minimum(u, 1 - u) * 9, 0, 1)
    arcs = np.zeros((H, W), np.float32)
    for px, py, R0, R1, a0, a1 in ((.30, -.42, .55, 1.32, 20, 165), (.70, -.42, .60, 1.30, 25, 150)):
        dx, dy = (u - px) * 2.0, (v - py); R = np.hypot(dx, dy); an = np.degrees(np.arctan2(dy, dx)); m = (R > R0) & (R < R1) & (an > a0) & (an < a1); prof = r.random(2600).astype(np.float32); prof = np.convolve(prof, np.ones(3) / 3, "same"); sp = (r.random(2600) > .985).astype(np.float32); sp = np.convolve(sp, [.4, 1, .4], "same"); q = np.interp(R, np.linspace(.3, 1.6, 2600), .10 * prof + .85 * np.clip(sp, 0, 1)); fade = .35 + .65 * fbm(H, W, (5, 11), int(px * 100)); arcs = np.maximum(arcs, m * q * fade); haze = np.where(m, haze * .62, haze); arcs = np.maximum(arcs, .55 * np.exp(-((R - R1) / .004) ** 2) * ((an > a0) & (an < a1)) * fade)
    a = np.clip(haze + .40 * arcs, 0, 1); D = Image.new("L", (W, H), 0); d = ImageDraw.Draw(D)
    for _ in range(5200):
        cx, cy, s = r.random() * W, H * (1 - r.random() ** 1.3), r.choice([.6, .8, 1.1, 1.7], p=[.60, .27, .11, .02]); d.ellipse([cx - s, cy - s, cx + s, cy + s], fill=int(90 + 150 * r.random()))
    D = np.asarray(D.filter(ImageFilter.GaussianBlur(.6)), np.float32) / 255; B = Image.new("L", (W, H), 0); d = ImageDraw.Draw(B)
    for _ in range(46):
        cx, cy = r.random() * W, H * (.06 + .88 * r.random()); s = 3 + 7 * r.random() ** 2; ang = math.atan2(cy - H * 1.1, cx - W / 2)
        for _ in range(int(5 + 16 * r.random())): q = s * r.random() ** .5 * 1.5; t = r.random() * 6.28; e = s * (.10 + .35 * r.random()); px, py = cx + q * math.cos(t), cy + q * math.sin(t); d.ellipse([px - e, py - e, px + e, py + e], fill=int(120 + 135 * r.random()))
        L = s * (2 + 5 * r.random()); d.line([(cx, cy), (cx - L * math.cos(ang) * .4, cy + L * math.sin(ang) * -.9)], fill=110, width=max(1, int(s * .35)))
    B = np.asarray(B.filter(ImageFilter.GaussianBlur(.9)), np.float32) / 255; save(np.dstack([a, D, B]), "windscreen_dirt.png")
def suede():
    n = 1024; a = fbm(n, n, (4, 8, 17, 41, 97), 21); a = (a - a.min()) / (a.max() - a.min()); fine = np.random.default_rng(2).random((n, n)).astype(np.float32); fine = np.asarray(Image.fromarray((fine * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.1)), np.float32) / 255; save(np.dstack([a, np.clip((fine - .5) * 2.4 + .5, 0, 1), a * 0]), "suede.png")
def stickers():
    """2048 atlas on 4x4 grid of 512 cells, RGBA"""
    S = Image.new("RGBA", (2048, 2048), (0, 0, 0, 0)); cell = lambda i, j: (i * 512, j * 512)
    def lab(i, j, w, h, bg, r=16): im = Image.new("RGBA", (512, 512), (0, 0, 0, 0)); d = ImageDraw.Draw(im); d.rounded_rectangle([0, 0, w - 1, h - 1], r, fill=bg); return im, d
    # 0,0 airbag style warning 512x250
    im, d = lab(0, 0, 512, 250, (236, 232, 222, 255)); d.rectangle([0, 0, 512, 62], fill=(243, 176, 0, 255)); d.polygon([(30, 52), (64, 8), (98, 52)], fill=(20, 20, 20, 255)); d.text((64, 36), "!", font=F("SairaCondensed-Bold.ttf", 38), fill=(243, 176, 0, 255), anchor="mm"); d.text((120, 32), "WARNING", font=F("SairaCondensed-Bold.ttf", 56), fill=(20, 20, 20, 255), anchor="lm")
    for k, t in enumerate(("Airbags removed. Race seats and", "six point harness fitted. Do not", "ride without helmet and HANS.", "Service: see log book.")): d.text((24, 92 + k * 40), t, font=F("SairaCondensed-Medium.ttf", 34), fill=(40, 40, 40, 255), anchor="lm")
    S.paste(im, cell(0, 0))
    im, d = lab(1, 0, 400, 400, (0, 0, 0, 0)); d.ellipse([0, 0, 399, 399], fill=(240, 240, 238, 255), outline=(200, 16, 16, 255), width=34); d.text((200, 212), "E", font=F("SairaCondensed-Bold.ttf", 300), fill=(200, 16, 16, 255), anchor="mm"); S.paste(im, cell(1, 0))
    im, d = lab(2, 0, 460, 400, (0, 0, 0, 0)); d.polygon([(230, 6), (454, 392), (6, 392)], fill=(24, 70, 170, 255), outline=(240, 240, 240, 255), width=14); d.polygon([(262, 110), (170, 262), (226, 262), (196, 360), (300, 214), (242, 214)], fill=(214, 28, 20, 255)); S.paste(im, cell(2, 0))
    im, d = lab(3, 0, 512, 300, (18, 20, 23, 255), 22); d.rectangle([0, 214, 512, 300], fill=(226, 74, 18, 255)); d.text((256, 66), "NORDSCHLEIFE", font=F("Michroma.ttf", 44), fill=(238, 238, 236, 255), anchor="mm"); d.text((256, 144), "SCRUTINEERED  01/27", font=F("SairaCondensed-Bold.ttf", 54), fill=(238, 238, 236, 255), anchor="mm"); d.text((256, 256), "NO. 27", font=F("SairaCondensed-Bold.ttf", 70), fill=(18, 20, 23, 255), anchor="mm"); S.paste(im, cell(3, 0))
    # hand-written tape: cold pressures
    r = np.random.default_rng(4); im, d = lab(0, 1, 512, 170, (232, 229, 218, 255), 3); f = F("SairaCondensed-Medium.ttf", 74)
    for t, x0, y0 in (("VA 1.9", 26, 48), ("HA 1.8", 270, 52), ("kalt 6°", 60, 122), ("P Zero", 296, 126)):
        L = Image.new("RGBA", (300, 110), (0, 0, 0, 0)); ImageDraw.Draw(L).text((10, 50), t, font=F("SairaCondensed-Medium.ttf", 66), fill=(24, 34, 92, 240), anchor="lm"); L = L.transform(L.size, Image.AFFINE, (1, .18, -8, r.normal(0, .03), 1, 0), Image.BICUBIC); im.alpha_composite(L, (x0 - 10, y0 - 50)) if y0 >= 50 else im.alpha_composite(L, (x0 - 10, 0))
    S.paste(im, cell(0, 1))
    im, d = lab(1, 1, 512, 220, (222, 224, 224, 255), 6); d.rectangle([10, 10, 501, 209], outline=(60, 60, 60, 255), width=4)
    for k, t in enumerate(("SEAT  No. 0418-27", "Not to be used after 2030", "Carbon composite shell")): d.text((28, 48 + 60 * k), t, font=F("SairaCondensed-SemiBold.ttf", 46), fill=(35, 35, 35, 255), anchor="lm")
    S.paste(im, cell(1, 1)); SCB, SCS, SCM = "SairaCondensed-Bold.ttf", "SairaCondensed-SemiBold.ttf", "SairaCondensed-Medium.ttf"; ink = (30, 32, 34, 255)
    im, d = lab(2, 1, 512, 420, (226, 226, 220, 255), 10); d.rectangle([0, 0, 512, 72], fill=(24, 26, 28, 255)); d.text((20, 37), "POWER BOX  12 V", font=F(SCB, 52), fill=(240, 240, 236, 255), anchor="lm")
    for k, t in enumerate(("1 ECU 20A", "2 FUEL 25A", "3 IGN 20A", "4 FAN 30A", "5 WIPER 15A", "6 LIGHT 25A", "7 RADIO 10A", "8 TIMER 5A")): d.text((22 + 250 * (k // 4), 120 + 80 * (k % 4)), t, font=F(SCS, 50), fill=ink, anchor="lm")
    d.line([(256, 88), (256, 404)], fill=(120, 120, 116, 255), width=3); S.paste(im, cell(2, 1))
    im, d = lab(3, 1, 420, 420, (0, 0, 0, 0)); d.ellipse([0, 0, 419, 419], fill=(236, 236, 230, 255), outline=(16, 104, 60, 255), width=36); d.text((210, 130), "NOISE TEST", font=F(SCB, 62), fill=(16, 104, 60, 255), anchor="mm"); d.text((210, 214), "98 dB(A)", font=F(SCB, 84), fill=ink, anchor="mm"); d.text((210, 298), "PASSED", font=F(SCB, 62), fill=(16, 104, 60, 255), anchor="mm"); S.paste(im, cell(3, 1))
    im, d = lab(0, 2, 512, 210, (186, 20, 16, 255), 10); d.text((30, 105), "FIRE SYSTEM", font=F(SCB, 78), fill=(244, 244, 240, 255), anchor="lm"); d.text((482, 105), "PULL", font=F(SCB, 78), fill=(244, 244, 240, 255), anchor="rm"); S.paste(im, cell(0, 2))
    im, d = lab(1, 2, 512, 250, (20, 21, 23, 255), 10)
    for k, t in enumerate(("1 BELTS   2 HANS", "3 RADIO   4 NET", "5 LIGHTS  6 GO")): d.text((26, 48 + 76 * k), t, font=F(SCB, 66), fill=(236, 236, 230, 255), anchor="lm")
    S.paste(im, cell(1, 2)); im, d = lab(2, 2, 512, 500, (0, 0, 0, 0))
    for k, t in enumerate(("TIMER 12V", "GPS ANT", "LOOM B2", "DASH 14")): d.rectangle([0, 128 * k, 511, 128 * k + 108], fill=(214, 168, 22, 255)); d.text((256, 128 * k + 55), t, font=F(SCB, 88), fill=(20, 20, 20, 255), anchor="mm")
    S.paste(im, cell(2, 2)); im, d = lab(3, 2, 512, 300, (176, 178, 180, 255), 14); d.rectangle([12, 12, 499, 287], outline=(50, 52, 54, 255), width=5)
    for k, t in enumerate(("CHASSIS  LP-0418-27", "WEIGHT  1285 kg", "TORQUE WHEEL  600 Nm")): d.text((36, 66 + 84 * k), t, font=F(SCS, 54), fill=ink, anchor="lm")
    S.paste(im, cell(3, 2)); S.save(f"{OUT}/stickers.png")
    # extinguisher wrap label 1024x768
    L0 = Image.new("RGB", (1024, 768), (126, 15, 11)); L = Image.new("RGB", (1024, 768), (126, 15, 11)); d = ImageDraw.Draw(L); d.rectangle([90, 60, 640, 700], fill=(232, 230, 224)); d.rectangle([90, 60, 640, 170], fill=(20, 20, 20)); d.text((365, 116), "FIRE EXTINGUISHER", font=F("SairaCondensed-Bold.ttf", 66), fill=(240, 240, 236), anchor="mm"); d.text((365, 226), "2 kg  ABC", font=F("SairaCondensed-Bold.ttf", 88), fill=(170, 16, 12), anchor="mm")
    for k in range(3): x = 140 + k * 160; d.rectangle([x, 290, x + 136, 426], outline=(30, 30, 30), width=5); d.text((x + 68, 360), "ABC"[k], font=F("SairaCondensed-Bold.ttf", 100), fill=(170, 16, 12), anchor="mm")
    for k in range(7): d.rectangle([140, 456 + k * 32, 140 + int(380 + 80 * math.sin(k * 2.1)), 468 + k * 32], fill=(110, 108, 104))
    q = L.crop((84, 54, 646, 706)).resize((300, 348), Image.LANCZOS); L0.paste(q, (120, 300)); L0.save(f"{OUT}/ext_label.png")
def logger():
    """status page of the data logger, 512x394"""
    im = Image.new("RGB", (512, 394), (7, 10, 13)); d = ImageDraw.Draw(im); d.rectangle([0, 0, 512, 54], fill=(20, 27, 32)); d.ellipse([18, 16, 40, 38], fill=(230, 40, 26)); d.text((54, 28), "LOGGING", font=F("SairaCondensed-Bold.ttf", 40), fill=(228, 232, 234), anchor="lm"); d.text((496, 28), "26 Hz", font=F("SairaCondensed-Medium.ttf", 34), fill=(140, 150, 156), anchor="rm")
    for k, (a, b) in enumerate((("GPS", "14 sat"), ("CAN", "OK"), ("SD", "71 %"), ("BATT", "13.8 V"))): d.text((28, 98 + k * 56), a, font=F("SairaCondensed-Medium.ttf", 44), fill=(134, 144, 150), anchor="lm"); d.text((484, 98 + k * 56), b, font=F("SairaCondensed-Bold.ttf", 48), fill=(110, 222, 130) if k < 2 else (228, 232, 234), anchor="rm")
    x = np.arange(0, 456); y = 356 - 22 * np.sin(x / 31) * np.exp(-((x - 250) / 190.) ** 2) - 9 * np.sin(x / 9.); d.line(list(zip((x + 28).tolist(), y.tolist())), fill=(84, 200, 210), width=4); im.save(f"{OUT}/logger.png")
if __name__ == "__main__":
    if what in ("fetch", "all"): fetch()
    if what in ("make", "all"): carbon(); webbing(); suede(); stickers(); logger(); screen_dirt(); print("made", sorted(f for f in os.listdir(OUT) if f.endswith(".png")))
