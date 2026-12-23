"""Paints the liveries. venv/bin/python lead_r2_livery.py ppm=3000 which=A,B,C,D,E       -> lead_r2/tex/<V>/{body,prop,wing,plate,panel,glass}.png
Stripes are slabs between two planes in the car's own space, so one stripe runs through rear, side and roof without a break; lettering is vector artwork laid on one flat view."""
import numpy as np, cv2, skia, json, sys, os
from scipy.ndimage import distance_transform_edt
a = dict(q.split("=", 1) for q in sys.argv[1:] if "=" in q); W = os.path.expanduser("~/ring/lead_r2"); PPM = float(a.get("ppm", 3000)); J = json.load(open(W + "/atlas.json")); Z0, Y0, Y1 = J["Z0"], J["Y0"], J["Y1"]
MK = json.load(open(W + "/art/marks.json")); FD = os.path.expanduser("~/ring/assets/fonts/"); FT = {k: skia.Typeface.MakeFromFile(FD + v) for k, v in dict(xc="SairaExtraCondensed-Bold.ttf", c="SairaCondensed-Bold.ttf", cs="SairaCondensed-SemiBold.ttf", m="Michroma.ttf", o="Oxanium.ttf").items()}
lin = lambda s: tuple((np.array([int(s[i:i+2], 16) for i in (1, 3, 5)])/255.)**2.2)
WHITE, BLACK, CARB = ((.70, .70, .69), 0, .30, 1), ((.012, .012, .013), 0, .28, 1), ((.016, .016, .0175), 0, .38, .6)
def P_(rgb, metal=0., rough=.32, coat=1.): return (tuple(rgb), metal, rough, coat)
def path_marks(n):
    p = skia.Path(); p.setFillType(skia.PathFillType.kEvenOdd)
    for q in MK[n]: p.addPoly([skia.Point(float(x), float(y)) for x, y in q], True)
    return p
def path_text(s, font="xc", track=0.0, skew=0.0):                 # capitals 1 high, centred, y up
    f = skia.Font(FT[font], 1000); f.setEdging(skia.Font.Edging.kAntiAlias); p = skia.Path(); x = 0.
    for ch in s:
        g = f.textToGlyphs(ch); w = f.getWidths(g)[0]; q = f.getPath(g[0]) if ch != " " else None
        if q: p.addPath(q, x, 0)
        x += w + track*1000
    b = p.computeTightBounds(); cap = f.getPath(f.textToGlyphs("H")[0]).computeTightBounds(); k = 1/cap.height(); m = skia.Matrix(); m.setAll(k, -k*skew*-1*0 + 0, 0, 0, -k, 0, 0, 0, 1); p.transform(m); cx, cy = (b.left() + b.right())/2*k, .5
    m = skia.Matrix(); m.setAll(1, skew, -cx - skew*.5, 0, 1, -cy, 0, 0, 1); p.transform(m); return p
class View:                                                        # a flat picture in metres: h to the right, v up
    def __init__(s, w, h, h0, v0, ppm):
        s.ppm, s.h0, s.v0 = ppm, h0, v0; s.w, s.h = int(round(w*ppm)), int(round(h*ppm)); s.C = np.zeros((s.h, s.w, 3), np.float32); s.Q = np.zeros((s.h, s.w, 3), np.float32); s.X = s.Y = s.Z = None
    def fill(s, p): s.C[:] = p[0]; s.Q[:] = (p[1], p[2], p[3])
    def lay(s, m, p, box=None):
        m = np.asarray(m, np.float32)[..., None]; q = (slice(None), slice(None)) if box is None else box; s.C[q] += (np.asarray(p[0], np.float32) - s.C[q])*m; s.Q[q] += (np.array(p[1:4], np.float32) - s.Q[q])*m
    def raster(s, path, o, size, ang=0., aspect=1., mirror=False, stroke=0.):                                                              # -> (mask, box)
        m = skia.Matrix(); k = size*s.ppm; t = np.radians(ang); c, n = np.cos(t), np.sin(t); sx = -aspect if mirror else aspect; px, py = (o[0] - s.h0)*s.ppm, s.h - (o[1] - s.v0)*s.ppm; m.setAll(k*c*sx, -k*n, px, -k*n*sx, -k*c, py, 0, 0, 1); q = skia.Path(path); q.transform(m)
        if stroke: pt = skia.Paint(Style=skia.Paint.kStroke_Style, StrokeWidth=stroke*s.ppm*2, StrokeJoin=skia.Paint.kRound_Join); g = skia.Path(); pt.getFillPath(q, g) if hasattr(pt, "getFillPath") else skia.FillPathWithPaint(q, pt, g); q = skia.Op(q, g, skia.PathOp.kUnion_PathOp) or g
        b = q.computeTightBounds(); x0, y0, x1, y1 = max(0, int(b.left()) - 2), max(0, int(b.top()) - 2), min(s.w, int(b.right()) + 3), min(s.h, int(b.bottom()) + 3)
        if x1 <= x0 or y1 <= y0: return None, None
        ar = np.zeros((y1 - y0, x1 - x0, 4), np.uint8); sf = skia.Surface(ar); cv = sf.getCanvas(); cv.translate(-x0, -y0); cv.drawPath(q, skia.Paint(AntiAlias=True, Color=skia.ColorWHITE)); sf.flushAndSubmit() if hasattr(sf, "flushAndSubmit") else None; m_ = ar[..., 3].astype(np.float32)/255; del cv, sf; return m_, (slice(y0, y1), slice(x0, x1))
    def put(s, path, o, size, p, ang=0., clip=None, **k):
        m, b = s.raster(path, o, size, ang, **k)
        if m is not None: s.lay(m if clip is None else m*clip[b], p, b)
    def mark(s, n, o, size, p, ang=0., **k): s.put(path_marks(n), o, size, p, ang, **k)
    def text(s, t, o, size, p, ang=0., font="xc", track=.02, skew=.0, **k): s.put(path_text(t, font, track, skew), o, size, p, ang, **k)
    def poly(s, pts, p, ang=0., o=(0, 0), r=0., clip=None):
        q = skia.Path(); q.addPoly([skia.Point(float(x), float(y)) for x, y in pts], True)
        if r: g = skia.Path(); pt = skia.Paint(PathEffect=skia.CornerPathEffect.Make(r)); q2 = skia.Path(); (pt.getFillPath(q, q2) if hasattr(pt, "getFillPath") else skia.FillPathWithPaint(q, pt, q2)); q = q2
        s.put(q, o, 1., p, ang, clip)
    def rect(s, o, w, h, p, ang=0., r=.0, clip=None): q = skia.Path(); q.addRoundRect(skia.Rect.MakeXYWH(-w/2, -h/2, w, h), r, r); s.put(q, o, 1., p, ang, clip)
    def half(s, f):                                                # anti-aliased half space f < 0, f in metres of any slope
        gy, gx = np.gradient(f); g = np.clip(np.hypot(gx, gy), 1e-7, 2.2/s.ppm); return np.clip(.5 - f/g, 0, 1)
    def slab(s, n, c, w, p, clip=None, lo=None): f = n[0]*s.X + n[1]*s.Y + n[2]*s.Z - c; m = s.half(np.abs(f) - w/2); s.lay(m if clip is None else m*clip, p)
    def save(s, f): im = np.clip(s.C, 0, 1)**(1/2.2); cv2.imwrite(f, (np.clip(im, 0, 1)[..., ::-1]*255 + .5).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 2])
def load_pos(t):
    import OpenEXR
    with OpenEXR.File(f"{W}/pos_{t}.exr", separate_channels=True) as e: ch = {k: np.asarray(c.pixels, np.float32) for p in e.parts for k, c in p.channels.items()}
    P = np.stack([next(v for k, v in ch.items() if k.endswith("Position." + c)) for c in "XYZ"], -1); z = next(v for k, v in ch.items() if k.endswith("Depth.Z") or k.endswith("Depth.V")); return P, (z < 30) & np.isfinite(z)
def body_views():
    V = {}
    for t, (ox, oy, tw, th) in J["tiles"].items():
        k = {"rear": 1.0}.get(t, tw/4.5); ppm = PPM*k; w, h, h0, v0 = {"rear": (2.0, 1.15, -1, Z0), "left": (4.5, 1.15, -Y1, Z0), "right": (4.5, 1.15, Y0, Z0), "top": (4.5, 2.0, Y0, -1)}[t]; v = View(w, h, h0, v0, ppm); P, ok = load_pos(t); n, m = ok.shape; hh = (np.arange(m) + .5)/m*w + h0; vv = v0 + h - (np.arange(n) + .5)/n*h
        if t == "rear": bz = (vv > .46) & (vv < .73); cm = np.nanmin(np.where(ok[bz], P[bz][..., 1], np.nan), 0); cm = np.where(np.isfinite(cm), cm, -1.5); ok = ok & ~((vv[:, None] < .60) & (P[..., 1] > cm[None] + .12))                      # what shows through the openings is not skin
        i = distance_transform_edt(~ok, return_distances=False, return_indices=True); P = P[tuple(i)]
        if t == "rear":                                             # between the lamps the stripes are laid over the bumper as if the plate recess were not there
            cm = cv2.GaussianBlur(cm.astype(np.float32)[None], (0, 0), 25)[0]; q = np.clip((np.abs(hh) - .50)/.09, 0, 1); q = q*q*(3 - 2*q); q = np.where(vv[:, None] < np.where(np.abs(hh) < .43, .790, .771)[None], q[None], 1); P = P.copy(); P[..., 1] = cm[None]*(1 - q) + P[..., 1]*q
        X, Y, Z = (cv2.resize(P[..., c_].copy(), (v.w, v.h), interpolation=cv2.INTER_LINEAR) for c_ in range(3)); H, U = np.meshgrid(((np.arange(v.w, dtype=np.float32) + .5)/ppm + h0), (v0 + h - (np.arange(v.h, dtype=np.float32) + .5)/ppm))
        v.X, v.Y, v.Z = {"rear": (H, Y, U), "left": (X, -H, U), "right": (X, H, U), "top": (-U, H, Z)}[t]; V[t] = v
    return V
def compose(V, out):
    AW, AH = J["AW"], J["AH"]; A = np.zeros((int(round(AH*PPM)), int(round(AW*PPM)), 3), np.float32); B = np.zeros_like(A)
    for t, (ox, oy, tw, th) in J["tiles"].items(): v = V[t]; x, y = int(round(ox*PPM)), int(round(oy*PPM)); h = min(v.h, A.shape[0] - y); w = min(v.w, A.shape[1] - x); A[y:y+h, x:x+w] = v.C[:h, :w]; B[y:y+h, x:x+w] = v.Q[:h, :w]
    np.clip(A, 0, 1, out=A); A **= 1/2.2; A *= 255; A += .5; cv2.imwrite(out + "/body.png", A.astype(np.uint8)[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 4]); del A
    q = cv2.resize(B, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA); cv2.imwrite(out + "/prop.png", (np.clip(q, 0, 1)[..., ::-1]*255 + .5).astype(np.uint8))
arrow = [(-.5, -.18), (.08, -.18), (.08, -.5), (.5, 0), (.08, .5), (.08, .18), (-.5, .18)]
def tech(v, o, h, dark, light, accent, order=(0, 1, 2), dx=0, dy=-1, gap=1.35, **k):                                                                    # invented suppliers, small print
    T = [("NORDLUFT", "c", dark, light), ("KESSEL OIL", "xc", accent, dark), ("VOLTIQ", "o", light, dark), ("RHEINTEK", "m", dark, light), ("TALON", "c", light, accent), ("GRIPWERK", "xc", dark, light)]
    for i, j in enumerate(order):
        s, f, bg, fg = T[j]; p = path_text(s, f, .03); b = p.computeTightBounds(); w = b.width()*h*.56 + h*.5; c = (o[0] + dx*i*h*gap + (dx and w*0), o[1] + dy*i*h*gap); v.rect(c, w, h, bg, r=h*.12); v.put(p, c, h*.56, fg)
def number_box(v, o, s, n, bg, fg, cls, bar, barfg):                                                                                                   # door plate: number, class strip, event strip
    v.rect(o, s, s, bg, r=.012); v.rect((o[0], o[1] + s*.40), s, s*.20, bar, r=.012); v.mark("prized", (o[0] - s*.14, o[1] + s*.40), s*.105, barfg); v.text(cls, (o[0] + s*.34, o[1] + s*.40), s*.10, barfg, font="c"); v.text(n, (o[0], o[1] - s*.105), s*.60, fg, skew=.12)
def make(name, D):
    out = f"{W}/tex/{name}"; os.makedirs(out, exist_ok=True); pw = 3000.
    if a.get("small") != "1": V = body_views(); D["body"](V); compose(V, out)
    v = View(1.77, .60, -.885, 0, pw); v.fill(CARB); D["wing"](v); v.save(out + "/wing.png")                                                             # lower half: underside, leading edge below; upper half: top side
    v = View(.42, .28, 0, 0, pw); v.fill(BLACK); D["plate"](v); v.save(out + "/plate.png")
    v = View(.41, .146, -.205, -.073, 6000.); v.fill(BLACK); D["panel"](v); v.save(out + "/panel.png")
    v = View(1.50, .42, -.75, .80, pw); v.fill(((0, 0, 0), 0, 0, 0)); D["glass"](v); al = v.Q[..., 2]; im = np.clip(v.C/np.maximum(al, 1e-3)[..., None], 0, 1)**(1/2.2); cv2.imwrite(out + "/glass.png", (np.dstack([im[..., ::-1], al])*255 + .5).astype(np.uint8)); v = View(.84, .057, -.42, 0, 4000.); v.fill(((0, 0, 0), 0, 0, 0)); v.text("HUDWARE RACING", (0, .0285), .0275, WHITE[:3] + (1,), font="c", track=.16); al = v.Q[..., 2]; cv2.imwrite(out + "/tail.png", (np.dstack([np.full(v.C.shape, .86, np.float32), al])*255 + .5).astype(np.uint8))
    v = View(1.90/3, .036, -.95/3, 0, 5000.); v.fill(((0, 0, 0), 0, 0, 0)); v.text("GRIPWERK", (-.12, .018), .026, WHITE[:3] + (1,), font="c", track=.06); v.text("WET", (.165, .018), .026, WHITE[:3] + (1,), font="c", track=.10); al = v.Q[..., 2]; cv2.imwrite(out + "/tyre.png", (np.dstack([np.full(v.C.shape, .80, np.float32), al])*255 + .5).astype(np.uint8)); print("PAINTED", name, flush=True)
def nrm(*n): n = np.array(n, float); return n/np.linalg.norm(n)
def std_panel(bg, fg, bar, barfg, n, cls="SP9"):
    def f(v):
        v.fill(bg); v.rect((.146, 0), .120, .150, bar); v.text(n, (-.060, 0), .124, fg, skew=.12, font="c", track=.0); v.text(cls, (.146, .022), .050, barfg, font="c"); v.mark("hux", (.146, -.036), .034, barfg)
        for x in (-.196, .196):
            for z in (-.064, .064): v.rect((x, z), .009, .009, P_((.3, .3, .3), .8, .35), r=.0045)
    return f
def std_wing(ink, low=CARB, top=CARB, words=("hux", "prized", "hux")):
    def f(v):
        v.rect((0, .15), 1.8, .30, low); v.rect((0, .45), 1.8, .30, top)
        for x, w, k in ((-.585, words[0], .9), (0, words[1], 1.), (.585, words[2], .9)): v.mark(w, (x, .192), .165*k, ink, aspect=.42)
        v.mark(words[1], (0, .44), .13, ink, ang=180, mirror=True)          # in the picture the upper half has its leading edge below: flipped here, it reads right from above and behind
    return f
def std_plate(bg, ink, stripe=None):                                # seen from outside, trailing edge to the right for the left plate
    def f(v):
        v.fill(bg)
        if stripe: v.poly([(0, 0), (.42, 0), (.42, .075), (0, .035)], stripe)
        v.mark("hux", (.205, .150), .100, ink)
    return f
def std_glass(bar, ink, n, num):                                    # sun strip across the top of the rear window, start number low on the right
    def f(v):
        v.rect((0, 1.150), 1.5, .145, bar[:3] + (1,)); v.text("HUDWARE", (0, 1.106), .042, ink[:3] + (1,), font="c", track=.22); v.rect((.292, 1.024), .172, .122, BLACK[:3] + (1,), r=.008); v.text(n, (.292, 1.024), .092, num[:3] + (1,), skew=.12, font="c", track=.0); v.rect((-.300, 1.012), .125, .054, BLACK[:3] + (1,), r=.006); v.text("SP9", (-.300, 1.012), .034, WHITE[:3] + (1,), font="c")
    return f
def tail_words(V, ink, sub, word="prized", h=.082): r = V["rear"]; r.mark(word, (0, .662), h, ink)
def lower_black(V, z=.300, p=CARB):
    for t in ("rear", "left", "right"): V[t].lay(V[t].half(V[t].Z - z), p)
def tow(V, bg, fg): r = V["rear"]; r.poly([(.62*x - .0, .62*z) for x, z in arrow], fg, ang=-90, o=(-.455, .455)) if 0 else r.poly([(.055*x, .055*z) for x, z in arrow], fg, ang=-90, o=(-.520, .372))
# ---------------------------------------------------------------- A  white, one bold slash in red and black
RED = P_((.62, .010, .012), 0, .30)
def A_body(V):
    n = nrm(.80, .34, -.58); c0 = float(n @ np.array([.42, -2.25, .60]))
    for t, v in V.items():
        v.fill(WHITE); v.slab(n, c0 + .000, .300, RED); v.slab(n, c0 + .2350, .120, BLACK); v.slab(n, c0 - .1900, .030, BLACK); v.slab(n, c0 + .3200, .016, RED)
    lower_black(V, .285); r = V["rear"]; r.mark("prized", (-.150, .686), .100, BLACK); tech(r, (-.560, .610), .046, BLACK, WHITE, RED, (0, 5), dy=-1); tech(r, (.600, .610), .046, BLACK, WHITE, WHITE, (1,)); tow(V, RED, RED)
    for t in ("left", "right"):
        v = V[t]; s = -1 if t == "left" else 1; number_box(v, (s*(-.10), .60), .40, "84", WHITE, BLACK, "SP9", BLACK, WHITE); v.mark("hux", (s*(-1.22), .800), .130, BLACK); tech(v, (s*1.03 , .40), .045, BLACK, WHITE, RED, (0, 4, 2))
A = dict(body=A_body, wing=std_wing(WHITE), plate=std_plate(RED, WHITE, BLACK), panel=std_panel(BLACK, WHITE, RED, WHITE, "84"), glass=std_glass(RED, WHITE, "84", WHITE))
# ---------------------------------------------------------------- B  deep metallic racing blue, acid yellow
BLUE, BLUE2, ACID = P_((.006, .072, .460), .45, .30), P_((.003, .018, .125), .45, .30), P_((.78, .80, .0), 0, .30)
def B_body(V):
    for t, v in V.items():
        v.fill(BLUE)
        if t in ("rear", "top"):                                   # twin stripes, set off to the left, running over tail, lid and roof
            for x0, x1 in ((-.415, -.205), (-.178, -.146)): v.lay(v.half(np.abs(v.X - (x0 + x1)/2) - (x1 - x0)/2), ACID)
        v.lay(((np.abs(v.X) > .815) & (v.Z > .835) & (v.Y > .12) & (v.Y < .42)).astype(np.float32), ACID)                                                    # mirror caps
        if t in ("left", "right"): v.lay(v.half(np.abs(v.Z - .325 - .030*(v.Y + .6)) - .022), ACID); v.lay(v.half(v.Z - .303 - .030*(v.Y + .6)), BLUE2)
    lower_black(V, .285); r = V["rear"]; r.mark("hux", (.130, .686), .108, WHITE); tech(r, (-.570, .610), .046, BLUE2, WHITE, ACID, (1,)); tech(r, (.570, .610), .046, WHITE, BLUE2, ACID, (5, 0)); tow(V, ACID, RED)
    for t in ("left", "right"):
        v = V[t]; s = -1 if t == "left" else 1; number_box(v, (s*(-.10), .60), .40, "71", ACID, BLACK, "SP9", BLACK, ACID); v.mark("prized", (s*(-1.22), .800), .118, WHITE); v.mark("hux", (s*(1.05), .52), .10, WHITE); tech(v, (s*1.03, .40), .045, WHITE, BLUE2, ACID, (0, 3))
B = dict(body=B_body, wing=std_wing(ACID, low=BLUE2, top=BLUE), plate=std_plate(ACID, BLUE2, BLUE2), panel=std_panel(ACID, BLACK, BLACK, ACID, "71"), glass=std_glass(ACID, BLUE2, "71", ACID))
# ---------------------------------------------------------------- C  acid yellow-green and black, own shards
LIME, GREY = P_((.58, .80, .0), 0, .30), P_((.30, .31, .32), 0, .35)
def C_body(V):
    n1, n2, n3 = nrm(.10, .52, .85), nrm(-.42, -.62, .66), nrm(.55, .70, .46)
    for t, v in V.items():
        v.fill(LIME); ax = np.abs(v.X); f = n1[0]*ax + n1[1]*v.Y + n1[2]*v.Z; c1 = n1[0]*.6 + n1[1]*(-2.25) + n1[2]*.545; m = v.half(f - c1); g = n2[0]*ax + n2[1]*v.Y + n2[2]*v.Z; c2 = n2[0]*.75 + n2[1]*(-1.55) + n2[2]*.62; m2 = v.half(g - c2)*v.half(-(g - c2) - .30)*v.half(v.Z - .98); h = n3[0]*ax + n3[1]*v.Y + n3[2]*v.Z; c3 = n3[0]*.9 + n3[1]*(-.70) + n3[2]*.55; m3 = v.half(np.abs(h - c3) - .10)*v.half(v.Z - .90); mm = np.maximum(np.maximum(m, m2), m3)
        kl = np.maximum(np.maximum(v.half(f - c1 - .016), v.half(g - c2 - .016)*v.half(-(g - c2) - .316)*v.half(v.Z - .98)), v.half(np.abs(h - c3) - .116)*v.half(v.Z - .90)); v.lay(kl, WHITE); v.lay(mm, BLACK)
    v = V["top"]; v.lay(v.half(-(v.Y + 1.62))*v.half(v.Y - .55)*v.half(np.abs(v.X) - .50), BLACK); lower_black(V, .285); r = V["rear"]; r.mark("prized", (0, .690), .098, BLACK); tech(r, (-.560, .630), .044, BLACK, LIME, WHITE, (0,)); tech(r, (.560, .630), .044, BLACK, LIME, WHITE, (5,)); tow(V, LIME, RED)
    for t in ("left", "right"):
        v = V[t]; s = -1 if t == "left" else 1; number_box(v, (s*(-.10), .60), .40, "64", WHITE, BLACK, "SP9", LIME, BLACK); v.mark("hux", (s*(-1.22), .800), .125, LIME); tech(v, (s*1.03, .40), .045, WHITE, BLACK, LIME, (0, 3, 2))
C = dict(body=C_body, wing=std_wing(LIME), plate=std_plate(LIME, BLACK, BLACK), panel=std_panel(WHITE, BLACK, LIME, BLACK, "64"), glass=std_glass(LIME, BLACK, "64", LIME))
# ---------------------------------------------------------------- D  bright glacier blue, navy, white, a red pin
ICE, NAVY = P_((.020, .400, .560), .12, .30), P_((.006, .016, .070), .25, .30)
def D_body(V):
    n = nrm(.66, .48, -.58); c0 = float(n @ np.array([-.02, -2.25, .60]))
    for t, v in V.items():
        v.fill(ICE); f = n[0]*np.abs(v.X) + n[1]*v.Y + n[2]*v.Z; c0 = n[0]*.62 + n[1]*(-2.25) + n[2]*.60
        for c, w, p in ((.300, .50, WHITE), (.028, .046, NAVY), (-.022, .020, RED)): v.lay(v.half(np.abs(f - c0 - c) - w/2), p)
    lower_black(V, .285); r = V["rear"]; r.mark("hux", (0, .686), .108, WHITE); tech(r, (-.655, .612), .042, NAVY, WHITE, RED, (0,)); tech(r, (.655, .612), .042, NAVY, WHITE, RED, (5,)); tow(V, RED, RED)
    for t in ("left", "right"):
        v = V[t]; s = -1 if t == "left" else 1; number_box(v, (s*(-.10), .60), .40, "17", WHITE, NAVY, "SP9", RED, WHITE); v.mark("prized", (s*(-1.32), .800), .118, NAVY); v.mark("hux", (s*(1.05), .54), .10, WHITE); tech(v, (s*1.03, .40), .045, WHITE, NAVY, RED, (0, 3))
E_ = dict(body=D_body, wing=std_wing(WHITE, low=NAVY, top=NAVY), plate=std_plate(ICE, WHITE, NAVY), panel=std_panel(WHITE, NAVY, RED, WHITE, "17"), glass=std_glass(NAVY, WHITE, "17", WHITE))
# ---------------------------------------------------------------- E  ultraviolet metallic with white and coral
VIO, VIO2, CORAL = P_((.140, .016, .500), .42, .30), P_((.030, .006, .105), .42, .30), P_((.90, .085, .055), 0, .30)
def E_body(V):
    n = nrm(.66, .48, -.58)
    for t, v in V.items():
        v.fill(VIO); f = n[0]*np.abs(v.X) + n[1]*v.Y + n[2]*v.Z; c0 = n[0]*.62 + n[1]*(-2.25) + n[2]*.60
        for c, w, p in ((.300, .50, WHITE), (.020, .040, CORAL)): v.lay(v.half(np.abs(f - c0 - c) - w/2), p)
    lower_black(V, .285); r = V["rear"]; r.mark("hux", (0, .686), .108, WHITE); tech(r, (-.655, .612), .042, VIO2, WHITE, CORAL, (0,)); tech(r, (.655, .612), .042, VIO2, WHITE, CORAL, (5,)); tow(V, RED, CORAL)
    for t in ("left", "right"):
        v = V[t]; s = -1 if t == "left" else 1; number_box(v, (s*(-.10), .60), .40, "58", WHITE, VIO2, "SP9", CORAL, WHITE); v.mark("prized", (s*(-1.32), .800), .118, VIO2); v.mark("hux", (s*(1.05), .54), .10, WHITE); tech(v, (s*1.03, .40), .045, WHITE, VIO2, CORAL, (0, 3))
D = dict(body=E_body, wing=std_wing(WHITE, low=VIO2, top=VIO), plate=std_plate(VIO, WHITE, CORAL), panel=std_panel(WHITE, VIO2, CORAL, WHITE, "58"), glass=std_glass(VIO, WHITE, "58", WHITE))
if __name__ == "__main__":
    for k in a.get("which", "A,B,C,D,E").split(","): make(k, dict(A=A, B=B, C=C, D=D, E=E_)[k])
