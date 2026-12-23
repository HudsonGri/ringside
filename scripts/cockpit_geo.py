"""Geometry helpers for the cockpit (bpy). All coordinates are car-frame metres."""
import bpy, bmesh, math, os, random
import numpy as np
from mathutils import Vector, Matrix, Euler, Quaternion
def link(o, col, parent=None):
    col.objects.link(o)
    if parent: o.parent = parent
    return o
def obj(name, bm_or_me, col, mat=None, parent=None, smooth=True, angle=35):
    if isinstance(bm_or_me, bmesh.types.BMesh):
        me = bpy.data.meshes.new(name); bm_or_me.to_mesh(me); bm_or_me.free()
    else: me = bm_or_me
    o = bpy.data.objects.new(name, me)
    for m in (mat if isinstance(mat, (list, tuple)) else [mat]):
        if m: me.materials.append(m)
    if smooth: shade(me, angle)
    return link(o, col, parent)
def shade(me, angle=35):
    n = len(me.polygons)
    if not n: return
    me.polygons.foreach_set("use_smooth", [True] * n)
    if angle < 180: me.set_sharp_from_angle(angle=math.radians(angle))
def frames(P, up=Vector((0, 0, 1)), closed=False):
    """parallel-transport frames along a polyline -> list of (T, N, B)"""
    P = [Vector(p) for p in P]; n = len(P); T = []
    for i in range(n):
        a, b = (P[i - 1], P[(i + 1) % n]) if closed else (P[max(i - 1, 0)], P[min(i + 1, n - 1)]); T.append((b - a).normalized())
    N = up - T[0] * up.dot(T[0])
    if N.length < 1e-3: N = Vector((1, 0, 0)) - T[0] * T[0].x
    N.normalize(); out = []
    for i in range(n):
        if i:
            q = T[i - 1].rotation_difference(T[i]); N = q @ N; N = (N - T[i] * N.dot(T[i])).normalized()
        out.append((T[i], N, T[i].cross(N)))
    return out
def smooth_path(P, step=0.01, radius=None, corner=None):
    """polyline with circular fillets at interior points, resampled at ~step. radius: float or per-point list"""
    P = [Vector(p) for p in P]; pts = [P[0]]
    for i in range(1, len(P) - 1):
        r = radius[i] if isinstance(radius, (list, tuple)) else radius
        a, b, c = P[i - 1], P[i], P[i + 1]; u, v = (a - b).normalized(), (c - b).normalized(); ang = u.angle(v)
        if not r or ang > math.pi - 0.03: pts.append(b); continue
        t = min(r / math.tan(ang / 2), (a - b).length * .49, (c - b).length * .49); rr = t * math.tan(ang / 2); cen = b + (u + v).normalized() * (rr / math.sin(ang / 2))
        p0, p1 = b + u * t, b + v * t; e0, e1 = (p0 - cen), (p1 - cen); sw = e0.angle(e1); k = max(3, int(sw * rr / step) + 1); ax = e0.cross(e1).normalized()
        for j in range(k + 1): pts.append(cen + Quaternion(ax, sw * j / k) @ e0)
    pts.append(P[-1]); return resample(pts, step)
def resample(P, step):
    P = [Vector(p) for p in P]; s = [0.0]
    for a, b in zip(P, P[1:]): s.append(s[-1] + (b - a).length)
    n = max(2, int(s[-1] / step) + 1); out = []; j = 0
    for i in range(n):
        q = s[-1] * i / (n - 1)
        while j < len(s) - 2 and s[j + 1] < q: j += 1
        d = s[j + 1] - s[j]; out.append(P[j].lerp(P[j + 1], (q - s[j]) / d if d > 1e-9 else 0))
    return out
def spline(P, step=0.01, closed=False):
    """Catmull-Rom through points, resampled"""
    P = [Vector(p) for p in P]; n = len(P); out = []
    for i in range(n if closed else n - 1):
        p0, p1, p2, p3 = (P[(i + k) % n] for k in (-1, 0, 1, 2)) if closed else (P[max(i - 1, 0)], P[i], P[i + 1], P[min(i + 2, n - 1)])
        for k in range(16):
            t = k / 16; out.append(0.5 * ((2 * p1) + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
    if not closed: out.append(P[-1])
    return resample(out, step)
def sweep(P, prof, name, col, mat=None, parent=None, cap=True, closed=False, uvscale=1.0, up=Vector((0, 0, 1)), twist=0.0, smooth=True, angle=50, prof_closed=True):
    """sweep a 2D profile (list of (n,b) or callable(s_norm, i)->list) along P. uv: u = around (m), v = along (m)"""
    P = [Vector(p) for p in P]; F = frames(P, up, closed); bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap"); rings = []; s = 0; S = []
    for i, p in enumerate(P):
        if i: s += (P[i] - P[i - 1]).length
        S.append(s); q = prof(i / (len(P) - 1), i) if callable(prof) else prof; T, N, B = F[i]
        if twist: a = twist * s; N, B = N * math.cos(a) + B * math.sin(a), B * math.cos(a) - N * math.sin(a)
        rings.append(([bm.verts.new(p + N * a + B * b) for a, b in q], q))
    m = len(rings[0][0]); per = [0]
    for k in range(m): a, b = rings[0][1][k], rings[0][1][(k + 1) % m]; per.append(per[-1] + math.dist(a, b))
    for i in range(len(P) if closed else len(P) - 1):
        a, b = rings[i][0], rings[(i + 1) % len(P)][0]; v0, v1 = S[i], S[i + 1] if i + 1 < len(P) else S[i] + (P[0] - P[-1]).length
        for k in range(m if prof_closed else m - 1):
            f = bm.faces.new((a[k], a[(k + 1) % m], b[(k + 1) % m], b[k]))
            for l, (u, v) in zip(f.loops, ((per[k], v0), (per[k + 1], v0), (per[k + 1], v1), (per[k], v1))): l[uvl].uv = (u * uvscale, v * uvscale)
    if cap and not closed and prof_closed:
        for r, rev in ((rings[0][0], True), (rings[-1][0], False)):
            f = bm.faces.new(list(reversed(r)) if rev else r)
            for l in f.loops: l[uvl].uv = (0, 0)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return obj(name, bm, col, mat, parent, smooth, angle)
def circle(r, n=32, sx=1.0, sy=1.0): return [(r * sx * math.cos(2 * math.pi * k / n), r * sy * math.sin(2 * math.pi * k / n)) for k in range(n)]
def rrect(w, h, r, n=5):
    r = min(r, w / 2 - 1e-6, h / 2 - 1e-6); out = []
    for cx, cy, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        for k in range(n + 1): a = math.radians(a0 + 90 * k / n); out.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return out
def tube(P, r, name, col, mat, parent=None, n=40, **k): return sweep(P, circle(r, n), name, col, mat, parent, angle=60, **k)
def basis(o, x, y, z=None):
    """matrix from origin and (approx) x,y axes"""
    x = Vector(x).normalized(); z = x.cross(Vector(y)).normalized() if z is None else Vector(z).normalized(); y = z.cross(x).normalized()
    return Matrix(((x.x, y.x, z.x, o[0]), (x.y, y.y, z.y, o[1]), (x.z, y.z, z.z, o[2]), (0, 0, 0, 1)))
def poly_area(P): return sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(P, P[1:] + P[:1])) / 2
def inset_poly(P, d):
    """inset a CCW polygon by d (mitred)"""
    n = len(P); out = []
    for i in range(n):
        a, b, c = P[i - 1], P[i], P[(i + 1) % n]; e1 = (b[0] - a[0], b[1] - a[1]); e2 = (c[0] - b[0], c[1] - b[1]); l1, l2 = math.hypot(*e1) or 1e-9, math.hypot(*e2) or 1e-9
        n1, n2 = (-e1[1] / l1, e1[0] / l1), (-e2[1] / l2, e2[0] / l2); m = (n1[0] + n2[0], n1[1] + n2[1]); q = 1 + n1[0] * n2[0] + n1[1] * n2[1]; q = max(q, .35); out.append((b[0] + m[0] * d / q, b[1] + m[1] * d / q))
    return out
def round_poly(P, r, n=4):
    """fillet every corner of a polygon"""
    m = len(P); out = []
    for i in range(m):
        a, b, c = (Vector(P[(i + k) % m]).to_2d() for k in (-1, 0, 1)); u, v = (a - b), (c - b); lu, lv = u.length, v.length; u.normalize(); v.normalize(); ang = u.angle(v)
        if ang > math.pi - .02: out.append(tuple(b)); continue
        t = min(r / math.tan(ang / 2), lu * .48, lv * .48); p0, p2 = b + u * t, b + v * t
        for k in range(n + 1): s = k / n; out.append(tuple((1 - s) ** 2 * p0 + 2 * s * (1 - s) * b + s * s * p2))
    return out
def pillow(poly, h, name, col, mat, M=None, parent=None, bevel=0.0012, steps=4, crown=0.0, base=-0.004, dish=0.0, uv=True):
    """extruded 2D polygon with rolled edge: buttons, bezels, plates. poly in local xy (m), top at z=h. crown>0 domes the top"""
    if poly_area(poly) < 0: poly = list(reversed(poly))
    M = M or Matrix.Identity(4); bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap"); rings = []
    prof = [(0.0, base), (0.0, h - bevel)] + [(bevel * (1 - math.cos(math.pi / 2 * k / steps)), h - bevel + bevel * math.sin(math.pi / 2 * k / steps)) for k in range(1, steps + 1)]
    for ins, z in prof: q = inset_poly(poly, ins) if ins else poly; rings.append([bm.verts.new((x, y, z)) for x, y in q])
    n = len(poly)
    for a, b in zip(rings, rings[1:]):
        for k in range(n): bm.faces.new((a[k], a[(k + 1) % n], b[(k + 1) % n], b[k]))
    top = rings[-1]
    if crown or dish:
        cx = sum(v.co.x for v in top) / n; cy = sum(v.co.y for v in top) / n; prev = top
        for j in range(1, 5):
            t = j / 5; z = h + (crown - dish) * (1 - (1 - t) ** 2); cur = [bm.verts.new((v.co.x + (cx - v.co.x) * t, v.co.y + (cy - v.co.y) * t, z)) for v in top]
            for k in range(n): bm.faces.new((prev[k], prev[(k + 1) % n], cur[(k + 1) % n], cur[k]))
            prev = cur
        c = bm.verts.new((cx, cy, h + crown - dish))
        for k in range(n): bm.faces.new((prev[k], prev[(k + 1) % n], c))
    else: bm.faces.new(top)
    for f in bm.faces:
        for l in f.loops: l[uvl].uv = (l.vert.co.x, l.vert.co.y)
    bm.transform(M); return obj(name, bm, col, mat, parent, True, 40)
def lathe(prof, name, col, mat, M=None, parent=None, n=64, angle=40, knurl=None, caps=True):
    """revolve (r,z) profile about local z. knurl=(count, depth, z0, z1)"""
    M = M or Matrix.Identity(4); bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap"); R = []
    for r, z in prof:
        ring = []
        for k in range(n):
            a = 2 * math.pi * k / n; rr = r
            if knurl and knurl[2] <= z <= knurl[3]: rr = r - knurl[1] * (0.5 + 0.5 * math.cos(a * knurl[0]))
            ring.append(bm.verts.new((rr * math.cos(a), rr * math.sin(a), z)))
        R.append(ring)
    for a, b in zip(R, R[1:]):
        for k in range(n): bm.faces.new((a[k], a[(k + 1) % n], b[(k + 1) % n], b[k]))
    if caps and prof[0][0] > 1e-5: bm.faces.new(list(reversed(R[0])))
    if caps and prof[-1][0] > 1e-5: bm.faces.new(R[-1])
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7); bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in bm.faces:
        for l in f.loops: l[uvl].uv = (l.vert.co.x, l.vert.co.y)
    bm.transform(M); return obj(name, bm, col, mat, parent, True, angle)
def box(size, name, col, mat, M=None, parent=None, bevel=0.002, seg=3):
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1.0); bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    if bevel: bmesh.ops.bevel(bm, geom=list(bm.edges) + list(bm.verts), offset=bevel, segments=seg, profile=.5, affect="EDGES")
    uvl = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        a = max(range(3), key=lambda i: abs(f.normal[i])); i, j = [(1, 2), (0, 2), (0, 1)][a]
        for l in f.loops: l[uvl].uv = (l.vert.co[i], l.vert.co[j])
    bm.transform(M or Matrix.Identity(4)); return obj(name, bm, col, mat, parent, True, 40)
def join(objs, name):
    objs = [o for o in objs if o]; bpy.ops.object.select_all(action="DESELECT")
    for o in objs: o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]; bpy.ops.object.join(); objs[0].name = name; objs[0].data.name = name; return objs[0]
def islands(me):
    n = len(me.vertices); co = np.empty(n * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    _, inv = np.unique(np.round(co * 20000).astype(np.int64), axis=0, return_inverse=True); inv = inv.ravel(); par = np.arange(inv.max() + 1)
    def find(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for e in me.edges:
        a, b = find(inv[e.vertices[0]]), find(inv[e.vertices[1]])
        if a != b: par[b] = a
    lab = np.array([find(i) for i in range(len(par))])[inv]; fl = np.array([lab[p.vertices[0]] for p in me.polygons]) if len(me.polygons) else np.zeros(0, int)
    return lab, fl, co
def split_faces(o, mask, name, col=None):
    """move faces where mask is True to a new object"""
    bm = bmesh.new(); bm.from_mesh(o.data); bm.faces.ensure_lookup_table(); b2 = bm.copy(); b2.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.faces[i] for i in np.nonzero(mask)[0]], context="FACES"); bmesh.ops.delete(b2, geom=[b2.faces[i] for i in np.nonzero(~mask)[0]], context="FACES")
    bm.to_mesh(o.data); bm.free(); me = bpy.data.meshes.new(name); b2.to_mesh(me); b2.free()
    for m in o.data.materials: me.materials.append(m)
    n = bpy.data.objects.new(name, me); (col or o.users_collection[0]).objects.link(n); n.parent = o.parent; n.matrix_world = o.matrix_world.copy(); return n
def weld(o, d=2e-5, angle=35):
    bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=d); bm.to_mesh(o.data); bm.free()
    if o.data.has_custom_normals:
        with bpy.context.temp_override(object=o, active_object=o, selected_objects=[o]): bpy.ops.mesh.customdata_custom_splitnormals_clear()
    shade(o.data, angle)
