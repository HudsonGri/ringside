"""Turns the badge vector into geometry data. python cockpit_badgetrace.py LOGO.svg OUT.npz [preview.png]
source: en.wikipedia.org File:Lamborghini_Logo.svg (company crest, trade mark of Automobili Lamborghini, hosted there as fair use). Only shapes are taken: shield outline, bull, the LAMBORGHINI line.
Layout and proportions follow the badge on the car itself (photo of an Aventador nose, Wikimedia Commons 'Lamborghini Aventador (10133530676)', Digital-Designs, CC BY 2.0): one line of lettering close under a thin rim, bull 1.19 times larger than in the crest.
units: badge width = 1, x right, y up, origin at the centre of the outline's bounding box"""
import sys, io, json, numpy as np, resvg_py, contourpy
from PIL import Image
from scipy import ndimage as nd
W = 2400; im = Image.open(io.BytesIO(bytes(resvg_py.svg_to_bytes(svg_path=sys.argv[1], width=W)))).convert("RGBA"); A = np.asarray(im).astype(np.float32); H = A.shape[0]; R, G, B, al = [A[..., i] for i in range(4)]
solid = al > 128; LUM = .30 * R + .59 * G + .11 * B; gold = solid & (((R > 74) & (R > 1.32 * B + 14)) | (LUM > 118)); lab, n = nd.label(gold, np.ones((3, 3))); ar = nd.sum(gold, lab, range(1, n + 1)); box = nd.find_objects(lab); part = {}
for k in range(n):
    if ar[k] < 260: continue
    y0, y1, x0, x1 = box[k][0].start / H, box[k][0].stop / H, box[k][1].start / W, box[k][1].stop / W
    w = "rim" if x1 - x0 > .9 else "auto" if y1 < .225 else "text" if y0 < .30 and y1 < .385 else "bull"; part.setdefault(w, []).append(k + 1)
print({k: len(v) for k, v in part.items()}, "size", W, H)
def polys(mask, tol=.6, sm=1.1):
    """smooth outlines in pixels: outer loops counter-clockwise (y up), holes clockwise"""
    f = nd.gaussian_filter(mask.astype(np.float32), sm); out = []
    for l in contourpy.contour_generator(z=np.pad(f, 1), name="serial").lines(.5):
        l = l - 1
        if len(l) < 12 or np.hypot(*(l[0] - l[-1])) > 2: continue
        l = l[:-1]; a = .5 * np.sum(l[:, 0] * np.roll(l[:, 1], -1) - np.roll(l[:, 0], -1) * l[:, 1])
        if abs(a) < 420: continue
        out.append(simplify(l, tol)[::-1])      # reversed: after the flip to y up, outer loops run counter-clockwise
    return out
def simplify(P, tol):
    P = np.vstack([P, P[:1]]); k = np.zeros(len(P), bool); far = int(np.argmax(np.hypot(*(P - P[0]).T))); k[[0, far, -1]] = True; st = [(0, far), (far, len(P) - 1)]
    while st:
        a, b = st.pop()
        if b - a < 2: continue
        d = P[b] - P[a]; q = P[a + 1:b] - P[a]; e = np.abs(d[0] * q[:, 1] - d[1] * q[:, 0]) / max(np.hypot(*d), 1e-9) if np.hypot(*d) > 1e-6 else np.hypot(*q.T); i = int(np.argmax(e))
        if e[i] > tol: k[a + 1 + i] = True; st += [(a, a + 1 + i), (a + 1 + i, b)]
    return P[k][:-1]
norm = lambda P: np.stack([(P[:, 0] + .5 - W / 2) / W, (H / 2 - P[:, 1] - .5) / W], 1)
outline = max(polys(solid, .5), key=len); outline = norm(max(polys(nd.binary_fill_holes(solid), .5), key=lambda p: np.ptp(p[:, 0])))
bull = nd.binary_fill_holes(lab == max(part["bull"], key=lambda k: ar[k - 1])); text = np.isin(lab, part["text"])
# relief of the bull: rounded towards its edges, muscles from the drawing's own modelling (light = high, creases = low)
L = .30 * R + .59 * G + .11 * B; m_ = nd.gaussian_filter(bull.astype(np.float32), 5) + 1e-4; l1 = nd.gaussian_filter(L * bull, 5) / m_; l2 = nd.gaussian_filter(L * bull, 60) / (nd.gaussian_filter(bull.astype(np.float32), 60) + 1e-4); det = np.clip((l1 - l2) / 95, -1, 1); d = nd.distance_transform_edt(bull); e = np.clip(d / 62, 0, 1); pil = np.sqrt(1 - (1 - e) ** 2); e2 = np.clip(d / 14, 0, 1); hb = nd.gaussian_filter(np.where(bull, .68 * pil + .32 * (.5 + .5 * det) * np.sqrt(e2), 0), 2.0)
ys, xs = np.where(bull); by0, by1, bx0, bx1 = ys.min(), ys.max(), xs.min(), xs.max(); pad = 24; crop = hb[by0 - pad:by1 + pad, bx0 - pad:bx1 + pad][::2, ::2]
# layout as on the car
S = 1.19; cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2; HN = H / W; tx, ty = -.016, HN / 2 - (.205 + .725) / 2 * HN; place = lambda P: np.stack([(P[:, 0] - cx) / W * S + tx, (cy - P[:, 1]) / W * S + ty], 1); bp = [place(p) for p in polys(bull, .55)]
tp = []
for k in part["text"]:
    msk = lab == k
    ls = [norm(p) for p in polys(msk, .5)]; ym = (max(q[:, 1].max() for q in ls) + min(q[:, 1].min() for q in ls)) / 2
    for q in ls: q[:, 1] = ym + (q[:, 1] - ym) * .83 + .136 * HN; tp.append(q)      # letters on the car are lower than in the crest
ty0 = max(q[:, 1].max() for q in tp); out = dict(outline=outline, H=HN, hb=crop.astype(np.float32), hb_x0=(bx0 - pad - cx) / W * S + tx, hb_y0=(cy - (by0 - pad)) / W * S + ty, hb_d=2 / W * S, nb=len(bp), nt=len(tp)); out.update({f"b{i}": p for i, p in enumerate(bp)}); out.update({f"t{i}": p for i, p in enumerate(tp)}); np.savez_compressed(sys.argv[2], **out)
area = lambda p: .5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]); print("outline pts", len(outline), "aspect", round(1 / HN, 3), "| bull loops", [(len(p), round(float(area(p)), 5)) for p in bp], "| text loops", len(tp), [len(p) for p in tp][:16])
if len(sys.argv) > 3:
    from PIL import ImageDraw
    k = 900; v = Image.new("RGB", (k + 40, int(k * HN) + 40), (70, 70, 74)); dr = ImageDraw.Draw(v); T = lambda P: [(20 + (x + .5) * k, 20 + (HN / 2 - y) * k) for x, y in P]; dr.polygon(T(outline), fill=(205, 170, 95)); c = outline.mean(0); dr.polygon(T(c + (outline - c) * .945), fill=(10, 10, 12))
    for P, col in ((bp, None), (tp, None)):
        for p in sorted(P, key=lambda p: -abs(area(p))): dr.polygon(T(p), fill=(215, 185, 120) if area(p) > 0 else (10, 10, 12))
    h8 = Image.fromarray((np.clip(crop, 0, 1) * 255).astype(np.uint8)).resize((400, round(400 * crop.shape[0] / crop.shape[1]))); s = Image.new("RGB", (v.width + 410, v.height), (30, 30, 32)); s.paste(v, (0, 0)); s.paste(h8, (v.width + 5, 20)); s.save(sys.argv[3])
