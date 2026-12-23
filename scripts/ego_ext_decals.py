"""Lettering for our own race car, one PNG with alpha per decal: venv/bin/python ego_ext_decals.py num=59       -> reel_car/tex/*.png   (artwork functions from lead_r2_livery.py: same team, same hand)"""
import sys, os, json, numpy as np, cv2
sys.path[:0] = [os.path.expanduser("~/ring/lead_r2/scripts"), os.path.expanduser("~/ring/scripts")]
from lead_r2_livery import *
a = dict(q.split("=", 1) for q in sys.argv[1:] if "=" in q); N = a.get("num", "59"); O = os.path.expanduser("~/ring/reel_car/tex"); os.makedirs(O, exist_ok=True)
INK, PAPER, CANDY = ((.012, .012, .013), 1, 1, 1), ((.78, .78, .77), 1, 1, 1), ((.80, .055, .008), 1, 1, 1); PIN = ((.80, .055, .008), 1, 1, 1)
def new(w, h, ppm): v = View(w, h, -w/2, -h/2, ppm); v.fill(((0, 0, 0), 0, 0, 0)); return v
def save(v, n):
    al = v.Q[..., 0]; c = np.clip(v.C/np.maximum(al, 1e-3)[..., None], 0, 1); k = np.where(al > .02)
    if len(k[0]): pass
    im = np.dstack([c[..., ::-1]**(1/2.2), al]); cv2.imwrite(f"{O}/{n}.png", (np.clip(im, 0, 1)*255 + .5).astype(np.uint8)); print("DECAL", n, im.shape)
def outlined(v, path, o, s, ink, line, r, **k): v.put(path, o, s, line, stroke=r, **k); v.put(path, o, s, ink, **k)
# door plate: the same plate as on the sister car
v = new(.44, .44, 4000); number_box(v, (0, 0), .43, N, PAPER, INK, "SP9", INK, PAPER); save(v, "door"); v = new(.46, .46, 4000); number_box(v, (0, 0), .45, "84", PAPER, INK, "SP9", INK, PAPER); save(v, "p84")                    # the Porsche's bonnet
v = new(.74, .60, 3000); outlined(v, path_text(N, "c", .0, .10), (0, 0), .52, PAPER, INK, .012); save(v, "roof")                      # read from behind and above
v = new(.34, .27, 5000); outlined(v, path_text(N, "c", .0, .10), (0, 0), .215, INK, PAPER, .0001); save(v, "nose")
for n, c in (("prized_k", INK), ("prized_w", PAPER)): v = new(.80, .28, 4000); v.mark("prized", (0, 0), .235, c); save(v, n)
for n, c in (("hux_k", INK), ("hux_w", PAPER)): v = new(.72, .28, 4000); v.mark("hux", (0, 0), .25, c); save(v, n)
for n, c in (("ghost_w", PAPER), ("ghost_k", INK)): v = new(.30, .28, 5000); v.mark("hux_icon", (0, 0), .25, c); save(v, n)
for n, c in (("hudware_k", INK), ("hudware_w", PAPER)): v = new(1.60, .24, 3200); v.text("HUDWARE", (0, 0), .20, c, font="c", track=.10); save(v, n)
v = new(1.50, .09, 5000); v.text("HUDWARE RACING", (0, 0), .062, INK, font="c", track=.14); save(v, "racing_k")
def stack(n, order, cols=1):
    v = new(.30, .075*len(order), 6000)
    T = [("NORDLUFT", "c", INK, PAPER), ("KESSEL OIL", "xc", PAPER, INK), ("VOLTIQ", "o", INK, PAPER), ("RHEINTEK", "m", INK, PAPER), ("TALON", "c", CANDY, PAPER), ("GRIPWERK", "xc", INK, PAPER)]
    for i, j in enumerate(order):
        s, f, bg, fg = T[j]; p = path_text(s, f, .03); b = p.computeTightBounds(); h = .056; w = b.width()*h*.56 + h*.5; c = (0, .075*(len(order)/2 - .5 - i)); v.rect(c, w, h, bg, r=h*.12); v.put(p, c, h*.56, fg)
    save(v, n)
stack("tech1", (0, 5, 2)); stack("tech2", (3, 4)); stack("tech3", (1, 0))
v = new(.10, .12, 6000); v.poly([(.085*x, .085*z) for x, z in arrow], CANDY, ang=-90); save(v, "arrow")
v = View(.41, .146, -.205, -.073, 6000.); v.fill(((.012, .012, .013), 0, .28, 1)); std_panel(((.012, .012, .013), 0, .28, 1), ((.70, .70, .69), 0, .3, 1), ((.78, .05, .008), 0, .3, 1), ((.70, .70, .69), 0, .3, 1), N)(v); v.save(O + "/board.png"); print("DECAL board")
# ---------- rear wing: the whole word on the flat of the wing, on an arc parallel to its edges. The rib of the centre strut runs into the word from the front: the W stands exactly on it. Its middle peak lies on the end of the rib, 15 mm higher than the wing, and is drawn that much shorter, so that it looks level from behind and above
CAP, ARC = .112, 1.45; ft = skia.Font(FT["c"], 1000); hh = ft.getPath(ft.textToGlyphs("H")[0]).computeTightBounds().height(); TR = .10*1000/hh
W_LOW = [(.657, 0), (.554, .52), (.545, .52), (.443, 0), (.169, 0), (.025, 1), (.227, 1), (.313, .216), (.323, .216), (.424, .80), (.683, .80), (.786, .216), (.797, .216), (.878, 1), (1.076, 1), (.930, 0)]
def cell(ch):                                                      # -> glyph with cap height 1, centred on its cell, and the cell's width
    g = ft.textToGlyphs(ch); ad = ft.getWidths(g)[0]/hh; p = skia.Path()
    if ch == "W": p.addPoly([skia.Point(x - ad/2, y - .5) for x, y in W_LOW], True)
    else: m = skia.Matrix(); m.setAll(1/hh, 0, -ad/2, 0, -1/hh, -.5, 0, 0, 1); p.addPath(ft.getPath(g[0])); p.transform(m)
    return p, ad
v = new(.80, .20, 5000); C_ = [cell(ch) for ch in "HUDWARE"]; x_ = np.cumsum([0] + [ad + TR for _, ad in C_[:-1]]) + np.array([ad/2 for _, ad in C_]); x_ = (x_ - x_[3])*CAP
for (p, _), s_ in zip(C_, x_): f_ = s_/ARC; v.put(p, (ARC*np.sin(f_), -.018 + ARC*(1 - np.cos(f_))), CAP, PAPER, ang=float(np.degrees(f_)))
save(v, "hudware_wing"); print("WING WORD from %.3f to %.3f m" % (x_[0] - C_[0][1]*CAP/2, x_[-1] + C_[-1][1]*CAP/2))
# door shoulder: between crease and pinstripe, along the band
for n, an in (("prized_dl", 11.5), ("prized_dr", -11.5)): v = new(.19, .10, 8000); v.mark("prized", (0, 0), .160/3.104, INK, ang=an); save(v, n)
# the Porsche: tow arrow that points at the strap; wing with the word on top the right way round
v = new(.12, .10, 6000); v.poly([(.085*x, .085*z) for x, z in arrow], CANDY, ang=180); save(v, "arrow_side")
v = View(1.77, .60, -.885, 0, 3000.); v.fill(CARB); std_wing(WHITE)(v); v.save(O + "/p_wing.png"); print("DECAL p_wing")
