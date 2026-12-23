"""Collect every mark on the helmet as clean polygons (even-odd), height 1, centred. usage: helmet_marks.py LOGODIR BELL.png ALPINESTARS_DIR SCRIPT.ttf OUT.json [SHEET.png]
Prized / Hux: SVG files. Bell: traced from the label art in the kit. Alpinestars: worldvectorlogo.com. Small print: Inter (OFL). Signature: OFL script face."""
import sys, re, json, os, numpy as np
from defusedxml import ElementTree as ET
from svgpathtools import parse_path
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union
def flat(d, M, tol=.02):
    out = []
    for sub in parse_path(d).continuous_subpaths():
        p = []
        for sg in sub: k = 1 if type(sg).__name__ == "Line" else max(4, min(40, int(np.ceil(sg.length()*abs(M[0, 0])**.5/tol**.5/2)))); p += [sg.point(t) for t in np.linspace(0, 1, k + 1)[:-1]]
        p = np.array([(z.real, z.imag) for z in p]); 
        if len(p) > 2: out.append(p @ M[:2, :2].T + M[:2, 2])
    return out
def trans(s):
    M = np.eye(3)
    for k, v in re.findall(r"(\w+)\(([^)]*)\)", s or ""):
        v = [float(q) for q in re.split(r"[ ,]+", v.strip())]; T = np.eye(3)
        if k == "translate": T[0, 2], T[1, 2] = v[0], (v[1] if len(v) > 1 else 0)
        elif k == "scale": T[0, 0], T[1, 1] = v[0], (v[1] if len(v) > 1 else v[0])
        elif k == "matrix": T[:2] = np.array(v).reshape(3, 2).T
        M = M @ T
    return M
def svg(path):                                                    # -> [(fill, polygons)] in document order, y up
    res = []
    def walk(e, M, fill):
        M = M @ trans(e.get("transform")); fill = e.get("fill") or fill
        if e.tag.endswith("path"): res.append((fill, [np.c_[p[:, 0], -p[:, 1]] for p in flat(e.get("d"), M)]))
        for c in e: walk(c, M, fill)
    walk(ET.parse(path).getroot(), np.eye(3), "#000"); return res
def norm(polys, ref=None):
    a = np.concatenate(ref or polys); lo, hi = a.min(0), a.max(0); s = hi[1] - lo[1]; c = (lo + hi)/2; return [((p - c)/s) for p in polys]
def geo(polys):                                                   # even-odd region as shapely
    g = Polygon()
    for p in polys: g = g.symmetric_difference(Polygon(p).buffer(0))
    return g
def back(g):
    out = []
    for k in (g.geoms if hasattr(g, "geoms") else [g]):
        if k.geom_type == "Polygon" and k.area > 1e-6: out += [np.array(k.exterior.coords)[:-1]] + [np.array(h.coords)[:-1] for h in k.interiors]
    return out
def bold(polys, r): return back(geo(polys).buffer(r, quad_segs=4).simplify(.0015))
def text(ttf, s, track=0.0, wght=None):
    from fontTools.ttLib import TTFont
    from fontTools.pens.svgPathPen import SVGPathPen
    f = TTFont(ttf, fontNumber=0)
    if wght and "fvar" in f:
        from fontTools.varLib.instancer import instantiateVariableFont; f = instantiateVariableFont(f, {"wght": wght})
    gs, cm, x, out = f.getGlyphSet(), f.getBestCmap(), 0.0, []; em = f["head"].unitsPerEm
    for ch in s:
        g = cm.get(ord(ch)); 
        if g is None: x += em*.3; continue
        pen = SVGPathPen(gs); gs[g].draw(pen); d = pen.getCommands()
        if d: out += [p*[1, 1] for p in flat(d, np.array([[1/em, 0, x/em], [0, 1/em, 0], [0, 0, 1]]), .0004)]
        x += gs[g].width + track*em
    return out
L, BELL, AST, SCRIPT, OUT = sys.argv[1:6]; INTER = os.path.expanduser("~/.local/share/fonts/inter/"); mk = {}
pw = svg(L + "/prized-wordmark.svg"); mk["prized"] = norm(sum([p for _, p in pw], [])); mk["prized_icon"] = norm(svg(L + "/prized.svg")[0][1])
hx = svg(L + "/hux-wordmark.svg"); blob = [p for f, p in hx if (f or "").upper() == "#B150F5"][0]; eyes = [p for f, p in hx if (f or "").upper() == "#040726"][:2]; word = [p for f, p in hx if f == "#0a0a0a"]
print("hux fills", [(f, len(p)) for f, p in hx]); word = [back(unary_union([Polygon(q).buffer(0) for q in w])) if len(w) > 1 else w for w in word]; full = blob + sum(eyes, []) + sum(word, []); mk["hux"] = norm(full); hi = svg(L + "/hux.svg"); mk["hux_icon"] = norm(hi[0][1] + hi[1][1] + hi[2][1])
# ---- Bell oval: trace at sub-pixel accuracy
from PIL import Image
from skimage.measure import find_contours, approximate_polygon
im = np.asarray(Image.open(BELL).convert("RGBA")).astype(float)/255; al = im[..., 3]; rgb = im[..., :3]*al[..., None] + (1 - al[..., None]); red = np.clip((rgb[..., 0] - rgb[..., 1])/.85, 0, 1)*al; blk = np.clip(1 - rgb.max(2), 0, 1)*al
tr = lambda f, lo=12: [approximate_polygon(c, .22)[:-1][:, ::-1]*[1, -1] for c in find_contours(np.pad(f, 2), .5) if len(c) > lo]
outer, r_, b_ = tr(al), tr(red), tr(blk, 26); ref = outer; mk["bell_field"] = norm(outer, ref); mk["bell_red"] = norm(r_, ref); mk["bell_black"] = norm(b_, ref)
print("bell parts", len(outer), len(r_), len(b_))
# ---- Alpinestars
s = svg(f"{AST}/a1.svg"); w_ = s[0][1]; ref = w_; outer_ = [np.array(k.exterior.coords)[:-1] for g_ in [unary_union([Polygon(p).buffer(0) for p in w_])] for k in (g_.geoms if hasattr(g_, "geoms") else [g_])]; mk["ast_line"], mk["ast_field"] = norm(w_, ref), norm(outer_, ref)      # outline art and its solid silhouette, without the URL
s2 = svg(f"{AST}/a2.svg"); print("ast2 groups", [(len(p), [round(float(v), 1) for v in (*np.concatenate(p).min(0), *np.concatenate(p).max(0))]) for f, p in s2])
star = max((p for f, p in s2 if 2 <= len(p) <= 6 or len(p) in (13, 14, 27, 28)), key=lambda p: max(np.ptp(q[:, 1]) for q in p)); big = max(star, key=lambda q: np.ptp(q[:, 1])); bb = (big.min(0) - .5, big.max(0) + .5); st = [q for q in star if (q.min(0) >= bb[0]).all() and (q.max(0) <= bb[1]).all() and Polygon(big).buffer(.1).contains(Polygon(q).representative_point())]; mk["ast_star"] = norm(st, [big]); mk["ast_star_field"] = norm([big], [big])
# ---- small print
B, S_ = INTER + "InterDisplay-Black.ttf", INTER + "InterDisplay-SemiBold.ttf"
for k, t, f, tr_ in (("fia1", "FIA Standard 8860-2018", S_, .01), ("fia2", "BELL RACING HELMETS  HP77", S_, .01), ("snell1", "SNELL", B, .04), ("snell2", "SA2020", B, .02), ("snell3", "SPECIAL APPLICATIONS", S_, .02), ("hp77", "HP77", INTER + "InterDisplay-BlackItalic.ttf", .02), ("pull", "PULL", B, .06), ("ring", "NÜRBURGRING NORDSCHLEIFE 20.832 KM", INTER + "InterDisplay-SemiBold.ttf", .12)):
    mk[k] = norm(text(f, t, tr_))
mk["sign"] = norm(bold(text(SCRIPT, "Claude", 0.0), .006))
for k in mk: mk[k] = [np.asarray(p).round(5).tolist() for p in mk[k]]
json.dump(mk, open(OUT, "w")); print({k: (len(v), sum(map(len, v)), round(float(np.ptp(np.concatenate([np.array(p) for p in v])[:, 0])), 2)) for k, v in mk.items()})
if len(sys.argv) > 6:
    import cv2; W = 1800; im = np.full((1500, W, 3), 235, np.uint8); x, y = 20, 20
    for k, v in mk.items():
        h = 60 if k in ("ring", "fia1", "fia2", "snell3") else 150; a = np.concatenate([np.array(p) for p in v]); w = np.ptp(a[:, 0])*h
        if x + w > W - 20: x, y = 20, y + 185
        cv2.fillPoly(im, [np.round(np.c_[x + w/2 + np.array(p)[:, 0]*h, y + 10 + h/2 - np.array(p)[:, 1]*h]*16).astype(np.int32) for p in v], (20, 20, 20), cv2.LINE_AA, 4); cv2.putText(im, k, (int(x), int(y) + 4), 0, .5, (0, 0, 255), 1, cv2.LINE_AA); x += w + 40
    cv2.imwrite(sys.argv[6], im)
