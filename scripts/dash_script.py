"""The chrome lettering on the dashboard, remade by us from the public domain outline of the word mark (Wikimedia Commons, "Lamborghini - logo wordmark (italy, 1963-).svg", PD-textlogo; still a trade mark).
Reads the outline, gives it thickness and a rounded edge, and lays it on the curved dash. apply(svg) in a finished scene; seat_own.py calls it."""
import bpy, re, os, numpy as np
from mathutils import Vector as V
from mathutils.bvhtree import BVHTree
MID, AX, UP, NO, WIDTH = V((.28800, .70290, .63890)), V((.9998, -.0213, .0048)), V((.0076, .5466, .8374)), V((-.0204, -.8371, .5466)), .124      # where it sits on the dash (car frame, metres)
def outline(svg):
    """closed Bezier loops: [(point, handle before, handle after)]"""
    d = re.search(r'\sd="([^"]+)"', open(svg).read())[1]; tok = re.findall(r"[MLCz]|-?\d+\.?\d*(?:e-?\d+)?", d); L, i, cmd = [], 0, ""; nx = lambda: (float(tok[i]), float(tok[i + 1]))
    while i < len(tok):
        if tok[i] in "MLCz": cmd = tok[i]; i += 1
        if cmd == "z":
            q = L[-1]
            if len(q) > 1 and np.hypot(q[0][0][0] - q[-1][0][0], q[0][0][1] - q[-1][0][1]) < 1e-3: q[0][1] = q[-1][1]; q.pop()
            cmd = ""; continue
        if cmd == "M": p = nx(); i += 2; L.append([[p, p, p]]); cmd = "L"
        elif cmd == "L": p = nx(); i += 2; a = L[-1][-1]; f = lambda k: (a[0][0] + (p[0] - a[0][0])*k, a[0][1] + (p[1] - a[0][1])*k); a[2] = f(1/3); L[-1].append([p, f(2/3), p])
        elif cmd == "C": a = nx(); i += 2; b = nx(); i += 2; p = nx(); i += 2; L[-1][-1][2] = a; L[-1].append([p, b, p])
        else: i += 1
    return L
def apply(svg, thick=.0021, edge=.00032, log=print):
    D = bpy.data; old = D.objects.get("DASH_script"); cols = list(old.users_collection) + [c for c in D.collections if "DASH_script" in c.objects] if old else [D.collections["CK_DASH"]]; root = D.objects["EGO_ROOT"]; mat = D.materials["ck_chrome"]
    if old: me = old.data; D.objects.remove(old); D.meshes.remove(me) if me.users == 0 else None
    L = outline(svg); A = np.array([p[0] for q in L for p in q]); lo, hi = A.min(0), A.max(0); k = WIDTH/(hi[0] - lo[0]); c = (lo + hi)/2; T = lambda p: ((p[0] - c[0])*k, -(p[1] - c[1])*k, 0); cu = D.curves.new("DASH_script", "CURVE"); cu.dimensions = "2D"; cu.fill_mode = "BOTH"; cu.extrude = thick/2 - edge; cu.bevel_depth = edge; cu.bevel_resolution = 3; cu.offset = -edge*.8; cu.resolution_u = 10
    for q in L:
        s = cu.splines.new("BEZIER"); s.bezier_points.add(len(q) - 1); s.use_cyclic_u = True
        for b, (p, h0, h1) in zip(s.bezier_points, q): b.handle_left_type = b.handle_right_type = "FREE"; b.co, b.handle_left, b.handle_right = T(p), T(h0), T(h1)
    o = D.objects.new("DASH_script", cu); bpy.context.scene.collection.objects.link(o); bpy.context.view_layer.update(); me = D.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get())); D.objects.remove(o); D.curves.remove(cu); s = D.objects["Interior_Interior_0"]; M = root.matrix_world.inverted() @ s.matrix_world; t = BVHTree.FromPolygons([M @ v.co for v in s.data.vertices], [tuple(p.vertices) for p in s.data.polygons]); miss = 0; lift = []
    for v in me.vertices:      # the word lies on the dash and follows its curve
        b = MID + AX*v.co.x + UP*v.co.y; h = t.ray_cast(b + NO*.03, -NO, .06)
        if h[0]: v.co = h[0] + NO*(v.co.z + thick/2 + .0001); lift.append((h[0] - b).dot(NO))
        else: miss += 1; v.co = b + NO*(v.co.z + thick/2)
    me.materials.clear(); me.materials.append(mat); me.name = "DASH_script"; me.polygons.foreach_set("use_smooth", [True]*len(me.polygons)); me.set_sharp_from_angle(angle=.7); me.update(); o = D.objects.new("DASH_script", me); o.parent = root
    for q in dict.fromkeys(cols): q.objects.link(o)
    log("LETTERING", len(L), "outlines,", len(me.polygons), "faces, missed", miss, "dash is off the plane by mm", (np.array([min(lift), max(lift)])*1000).round(2).tolist() if lift else "-"); return o
