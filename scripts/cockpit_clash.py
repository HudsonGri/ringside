"""Which separate parts run into each other, and how deep. blender -b FILE.blend -P cockpit_clash.py -- [min_mm=0.3] [parts=prefix,prefix: only pairs that touch these] [frames=1-425:1  adds the moving parts, frame by frame, steps of 5 for everything but the lead]
A pair counts when triangles really cross. Depth = how far the deepest vertex of one part lies inside the other (inside: two of three axis rays hit the closed surface an odd number of times).
Open skins (the base car's cabin and doors) have no inside: there the depth is how far the part passes behind the face the camera sees, and the pair counts only where the crossing itself is in view.
Seated by design and therefore listed apart: fasteners, printed text, decals, light rings and seams in the part that carries them."""
import bpy, sys, numpy as np, re, collections
from mathutils import Vector as V
from mathutils.bvhtree import BVHTree
a = dict(q.split("=", 1) for q in (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []) if "=" in q); MIN = float(a.get("min_mm", .3)) / 1000; pre = tuple(q for q in a.get("parts", "").split(",") if q)
SKIP = re.compile(r"^(DIRT|GLASS|BUG|CHIP|HIT|DUST|CRUMBS|LINT|STK|SCREEN_|NOTE|Body|Door_|Engine|Wheel|Tire|Brake|Light)"); FIX = re.compile(r"(bolt|screw|nut|washer|_w$|pin|text|txt|led|label|decal|stitch|seam|joint|rule|mark|legend|logo|rivet|grommet|_line|_gap|_gem|hole|slot|bezel|post|weld)", re.I)
O = [o for o in bpy.data.objects if o.type == "MESH" and len(o.data.polygons) and not SKIP.match(o.name) and not o.hide_render]; T, B = {}, {}
for o in O:
    m = np.array(o.matrix_world); v = np.empty(len(o.data.vertices) * 3, np.float32); o.data.vertices.foreach_get("co", v); v = v.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]; B[o.name] = (v.min(0), v.max(0), v)
def tree(n):
    if n not in T: T[n] = BVHTree.FromPolygons([V(q) for q in B[n][2].tolist()], [list(p.vertices) for p in bpy.data.objects[n].data.polygons])
    return T[n]
AX = [V((.0123, .0071, 1)).normalized(), V((1, .0119, .0083)).normalized(), V((.0091, 1, .0127)).normalized()]
def inside(t, p):
    k = 0
    for d in AX:
        n, q = 0, p
        while n < 40:
            h = t.ray_cast(q, d)
            if h[0] is None: break
            n += 1; q = h[0] + d * 1e-6
        k += n % 2
    return k >= 2
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import cockpit_cam as CAM
OPEN = {}
def is_open(n):
    if n not in OPEN:
        e = {}
        for p in bpy.data.objects[n].data.polygons:
            for k in p.edge_keys: e[k] = e.get(k, 0) + 1
        OPEN[n] = sum(1 for q in e.values() if q == 1) > .02 * len(e) and n.startswith(("Interior", "Inner", "Window"))
    return OPEN[n]
R0 = bpy.data.objects["EGO_ROOT"].matrix_world; EYE = R0 @ V(CAM.POS); ALL = None
def seen(p, own):
    """does the hero lens see the spot? the first thing on the way there must be one of the two parts, within 4 mm"""
    global ALL
    if ALL is None:
        vs, ps, ow = [], [], []
        for n in names: k = len(vs); vs += [V(q) for q in B[n][2].tolist()]; f = [[k + i for i in p_.vertices] for p_ in bpy.data.objects[n].data.polygons]; ps += f; ow += [n] * len(f)
        ALL = (BVHTree.FromPolygons(vs, ps), ow)
    d = V(p) - EYE; h = ALL[0].ray_cast(EYE, d.normalized()); x, y = np.ravel(CAM.proj(tuple(R0.inverted() @ V(p))))[:2]; return h[0] is not None and h[3] > d.length - .004 and 0 <= x < 1920 and 0 <= y < 818, (int(x), int(y))
def where(n, m, ov):
    q = []
    for i, j in ov[:: max(1, len(ov) // 60)]: a_, b_ = bpy.data.objects[n].data.polygons[i], bpy.data.objects[m].data.polygons[j]; s = a_ if a_.area < b_.area else b_; o = n if a_.area < b_.area else m; q.append(np.mean([B[o][2][k] for k in s.vertices], 0))
    return q
def depth(A, C):
    if is_open(C):
        t = tree(C); va = B[A][2]; va = va if len(va) < 1500 else va[np.random.default_rng(1).choice(len(va), 1500, False)]; best, at = 0.0, None
        for p in va.tolist():
            l, n, i, d = t.find_nearest(V(p), .03)
            if l is None: continue
            n = n if n.dot(EYE - l) > 0 else -n
            if (V(p) - l).dot(n) < 0 and d > best: best, at = d, p
        return best, at
    if is_open(A): return 0.0, None
    va = B[A][2]; lo, hi = B[C][0], B[C][1]; m = ((va > lo) & (va < hi)).all(1); q = va[m]; t = tree(C); best = 0.0; at = None
    if len(q) > 1500: q = q[np.random.default_rng(1).choice(len(q), 1500, False)]
    d = [(t.find_nearest(V(p.tolist()))[3], p) for p in q]
    for dd, p in sorted(d, key=lambda e: -e[0]):
        if dd <= max(best, MIN): break
        if inside(t, V(p.tolist())): best, at = dd, p; break
    return best, at
names = [o.name for o in O]; lo, hi = np.array([B[n][0] for n in names]), np.array([B[n][1] for n in names]); R = []
for i, n in enumerate(names):
    j = np.where((lo[i] <= hi).all(1) & (lo <= hi[i]).all(1))[0]
    for k in j[j > i]:
        m = names[k]
        if pre and not (n.startswith(pre) or m.startswith(pre)): continue
        if re.sub(r"\.\d+$", "", n) == re.sub(r"\.\d+$", "", m): continue
        ov = tree(n).overlap(tree(m))
        if not ov: continue
        d1, p1 = depth(n, m); d2, p2 = depth(m, n); d, p = (d1, p1) if d1 >= d2 else (d2, p2)
        if d <= MIN: continue
        vis = [q for q in (seen(w, (n, m)) for w in where(n, m, ov)) if q[0]]
        if (is_open(n) or is_open(m)) and not vis: continue
        R.append((d, re.sub(r"\.\d+$", "", n), re.sub(r"\.\d+$", "", m), p, vis[len(vis) // 2][1] if vis else None))
G = collections.defaultdict(list)
for d, n, m, p, v in R: G[tuple(sorted((n, m)))].append((d, p, v))
free = sorted(((max(q)[0] if False else max(e[0] for e in q), k, len(q), max(q, key=lambda e: e[0])[1], next((e[2] for e in q if e[2]), None)) for k, q in G.items()), key=lambda e: -e[0]); bad = [q for q in free if not FIX.search(q[1][0]) and not FIX.search(q[1][1])]; ok = [q for q in free if q not in bad]
print("CL objects", len(O), "| crossing pairs deeper than %.1f mm:" % (MIN * 1000), len(free), "| between parts:", len(bad), "| seated fasteners and prints:", len(ok))
bad.sort(key=lambda e: (e[4] is None, -e[0]))
for d, k, c, p, v in bad[:int(a.get("top", 70))]: print("CL  %6.1f mm  %s  x  %s  (%d)  %s" % (d * 1000, k[0], k[1], c, "IN VIEW at px %d,%d" % v if v else "hidden"))
if "all" in a:
    for d, k, c, p, v in ok[:60]: print("CLf %6.1f mm  %s  x  %s  (%d)" % (d * 1000, k[0], k[1], c))
if "frames" in a:      # ---------- MOVING parts: mounts that shake, paddles, steering wheel, the hanging lead
    import cockpit_anim; r_ = os.path.expanduser("~/ring/out/telemetry.csv"); cockpit_anim.animate(r_, steer=True); sc = bpy.context.scene; q, st = (a["frames"].split(":") + ["1"])[:2]; f0, f1 = map(int, q.split("-")); st = int(st); PV = ("MIRROR_PIVOT", "GP_PIVOT", "BOX_PIVOT", "PADDLE_R_PIVOT", "PADDLE_L_PIVOT", "STEER_PIVOT")
    def group(o):
        p = o.parent
        while p: 
            if p.name in PV: return p.name
            p = p.parent
        return "CABLE" if o.name.startswith("CABLE") else None
    O2 = [o for o in O if o.name in bpy.data.objects and not o.name.startswith("HIT")]; GR = {o.name: group(o) for o in O2}; mov = [o for o in O2 if GR[o.name]]; LT, LV = {}, {}
    def ltree(n):
        if n not in LT: o = bpy.data.objects[n]; LT[n] = BVHTree.FromPolygons([v.co for v in o.data.vertices], [list(p.vertices) for p in o.data.polygons])
        return LT[n]
    for o in O2: v = np.empty(len(o.data.vertices) * 3, np.float32); o.data.vertices.foreach_get("co", v); v = v.reshape(-1, 3); LV[o.name] = v if len(v) < 900 else v[np.random.default_rng(2).choice(len(v), 900, False)]
    REST, MAX = {}, {}
    for f in range(f0, f1 + 1, st):
        sc.frame_set(f); dg = bpy.context.evaluated_depsgraph_get(); MW = {o.name: np.array(o.evaluated_get(dg).matrix_world) for o in mov}; W = {}
        for o in O2:
            n = o.name
            if GR[n] == "CABLE": e = o.evaluated_get(dg).data; v = np.empty(len(e.vertices) * 3, np.float32); e.vertices.foreach_get("co", v); v = v.reshape(-1, 3); m = MW[n]
            else: v = LV[n]; m = MW[n] if GR[n] else None
            if m is None:
                if n not in W: W[n] = B[n][2] if len(B[n][2]) < 900 else B[n][2][np.random.default_rng(2).choice(len(B[n][2]), 900, False)]
            else: W[n] = v @ m[:3, :3].T + m[:3, 3]
        bb = {n: (w.min(0) - .002, w.max(0) + .002) for n, w in W.items()}
        for o in mov:
            n = o.name; g = GR[n]
            if g != "CABLE" and (f - f0) % (5 * st): continue
            for o_ in O2:
                m = o_.name
                if m == n or GR[m] == g or (GR[m] == "CABLE" and g != "CABLE"): continue
                if (bb[n][0] > bb[m][1]).any() or (bb[m][0] > bb[n][1]).any() or is_open(m): continue
                w = W[n]; k = ((w > bb[m][0]) & (w < bb[m][1])).all(1)
                if not k.any(): continue
                if GR[m]: mi = np.linalg.inv(MW[m]); p = w[k] @ mi[:3, :3].T + mi[:3, 3]; t = ltree(m)
                else: p = w[k]; t = tree(m)
                d = 0.0
                for x in p.tolist():
                    dd = t.find_nearest(V(x))[3]
                    if dd is not None and dd > max(d, 2e-4) and inside(t, V(x)): d = dd
                key = (re.sub(r"\.\d+$", "", n), re.sub(r"\.\d+$", "", m))
                if key not in REST or f == f0: REST[key] = max(d, REST.get(key, 0) if f == f0 else 0)
                if d > MAX.get(key, (0, 0))[0]: MAX[key] = (d, f)
    out = sorted(((d, f, k, REST.get(k, 0)) for k, (d, f) in MAX.items() if d > MIN), reverse=True, key=lambda e: e[0]); lead = [e for e in out if e[2][0].startswith("CABLE")]; grew = [e for e in out if e[0] - e[3] > MIN and not FIX.search(e[2][0]) and not FIX.search(e[2][1])]
    print("CLM frames", f0, "to", f1, "| moving parts", len(mov), "| lead touches deeper than %.1f mm:" % (MIN * 1000), len(lead), "| pairs that get deeper in motion:", len(grew))
    for d, f, k, r0 in (lead + [e for e in grew if e not in lead])[:25]: print("CLM  %5.2f mm at frame %d  %s x %s  (at rest %.2f)" % (d * 1000, f, k[0], k[1], r0 * 1000))
