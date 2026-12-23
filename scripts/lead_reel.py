"""The Porsche for close-ups (reel shot S7): out/lead_r2_A.blend -> out/lead_reel.blend. Same names and hierarchy, the film's own file stays as it is.
New: crisp rain tyres that flatten on the road, race nuts, slotted ventilated discs and six-piston calipers that stay with the wheel, edge trim on wheel arches and rear corner openings, real mirror glass.
blender -b --factory-startup -P lead_reel.py -- [in=out/lead_r2_A.blend] [out=out/lead_reel.blend]"""
import bpy, bmesh, sys, os, math, numpy as np
sys.path[:0] = [os.path.expanduser("~/ring/scripts"), os.path.expanduser("~/ring/lead_r2/scripts"), os.path.expanduser("~/ring/reel_car/scripts")]; import lib_ring as L, reel_parts as RP
from lead_r2_dress import G, film, DIRT
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
a = dict(q.split("=", 1) for q in (sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else []) if "=" in q); R = L.R; bpy.ops.wm.open_mainfile(filepath=R + "/" + a.get("in", "out/lead_r2_A.blend")); D = bpy.data; sc = bpy.context.scene; col = D.collections["LEAD"]; body, root = D.objects["LEAD_BODY"], D.objects["LEAD_ROOT"]
def mat(n): m = D.materials.get(n) or D.materials.new(n); m.use_nodes = True; return m
def mname(o): return o.material_slots[0].material.name if o.material_slots and o.material_slots[0].material else ""
def verts(o): v = np.empty(len(o.data.vertices)*3, np.float32); o.data.vertices.foreach_get("co", v); return v.reshape(-1, 3)
def add(name, bm, mats, parent, sharp=32, recalc=True):
    me = D.meshes.new(name)
    if recalc: bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me); bm.free(); me.shade_smooth(); me.set_sharp_from_angle(angle=math.radians(sharp)); [me.materials.append(mat(m)) for m in mats]; o = D.objects.new(name, me); col.objects.link(o); o.parent = parent; return o
# ---------- materials
RP.tyre_material(G, mat("RL_TYRE"), R + "/lead_r2/tex/A/tyre.png")
g = G(mat("RL_DISC")); p, x, y, z = g.obj(); rr = g.math("SQRT", g.math("ADD", g.math("MULTIPLY", y, y), g.math("MULTIPLY", z, z))); th = g.math("ARCTAN2", z, y); sl = g.math("ABSOLUTE", g.math("SUBTRACT", g.math("FRACT", g.math("ADD", g.math("MULTIPLY", th, 10/(2*math.pi)), g.math("ADD", g.math("MULTIPLY", rr, 3.4), 10.))), .5)); on = g.math("MULTIPLY", g.rng(sl, .5 - .0125, .5 - .0085), g.math("MULTIPLY", g.rng(rr, .124, .126), g.rng(rr, .181, .179))); hz = g.rng(g.noise(p, 9, 4), .3, .7); c = g.mix(hz, (.30, .295, .29), (.245, .225, .215)); c = g.mix(on, c, (.020, .018, .017)); bp = g.n("ShaderNodeBump"); bp.inputs["Strength"].default_value = 1.; bp.inputs["Distance"].default_value = .0012; bp.invert = True; g.k(on, bp.inputs["Height"]); b = g.bsdf(Base_Color=c, Metallic=g.math("SUBTRACT", 1., on), Roughness=g.math("MULTIPLY_ADD", g.math("SINE", g.math("MULTIPLY", rr, 5200)), .05, .27)); g.k(bp.outputs[0], b.inputs["Normal"])
g = G(mat("RL_BELL")); f_ = g.noise(g.obj()[0], 40, 3); g.bsdf(Base_Color=g.mix(f_, (.045, .045, .047), (.085, .08, .075)), Metallic=.8, Roughness=.42); g = G(mat("RL_VENT")); g.bsdf(Base_Color=(.05, .038, .030), Metallic=.4, Roughness=.75)
g = G(mat("RL_CALIPER")); p, x, y, z = g.obj(); du = g.math("MULTIPLY", g.rng(g.noise(p, 16, 6, .62), .38, .72), .62); g.bsdf(Base_Color=g.mix(du, (.55, .012, .012), (.055, .044, .036)), Roughness=g.math("MULTIPLY_ADD", du, .5, .26), Coat_Weight=g.math("SUBTRACT", 1., du), Coat_Roughness=.06, Specular_IOR_Level=.4)
g = G(mat("RL_TRIM")); f, _ = film(g, .55); g.bsdf(Base_Color=g.mix(f, (.0085, .0085, .009), DIRT), Roughness=.52, Coat_Weight=.35, Coat_IOR=1.33, Coat_Roughness=.14)
for m in [m for m in D.materials if m.name.startswith("MIRROR")]: g = G(m); p = g.obj()[0]; g.bsdf(Base_Color=(.80, .82, .83), Metallic=1., Roughness=g.rng(g.noise(p, 130, 3), .52, .66, .015, .22))
q = next(n for n in D.materials["R2_WING"].node_tree.nodes if n.type == "TEX_IMAGE"); old = q.image; nm, cs = old.name, old.colorspace_settings.name; q.image = D.images.load(R + "/reel_car/tex/p_wing.png"); D.images.remove(old); q.image.name = nm; q.image.colorspace_settings.name = cs; print("WING PICTURE", nm, cs, tuple(q.image.size))          # flower and "Prized" on top of the wing stood mirrored
# ---------- wheels
for k in ("FL", "FR", "RL", "RR"):
    e = D.objects["LEAD_WHEEL_" + k]; s = -1 if k[1] == "L" else 1; rear = k[0] == "R"; c = e.location.copy(); Rt = c.z; ri, hw = (.2425, .165) if rear else (.2320, .142); cam = e.rotation_euler[1]
    old = D.objects["R2_TYRE_" + k]; cx = float((verts(old)[:, 0].min() + verts(old)[:, 0].max())/2); me = RP.race_tyre("R2_TYRE_" + k, Rt, ri, hw); me.transform(Matrix.Translation((cx, 0, 0))); me.materials.append(mat("RL_TYRE")); old.data = me; ax = Matrix.Rotation(cam, 3, "Y") @ Vector((s, 0, 0)); RP.squash(old, root, tuple(c), (0, 0, 1), 0., tuple(ax), Rt, ri, .010)
    n = D.objects["R2_NUT_" + k]; v = verts(n); hx = float(np.abs(v[:, 0]).max()) - .041; m0 = n.data.materials[0].name; D.objects.remove(n); bm = bmesh.new(); RP.nut(bm, s, s*(hx + .010)); add("R2_NUT_" + k, bm, [m0, "R2_ALU"], e, 28)
    dk = [o for o in col.objects if o.parent == e and mname(o).startswith("EXT_Disc")]; dx = float(np.mean([(verts(o)[:, 0].min() + verts(o)[:, 0].max())/2 for o in dk])) if dk else 0.; print("WHEEL", k, "disc x", round(dx, 3), "R", [round(float(np.hypot(*verts(o)[:, 1:].T).max()), 3) for o in dk], "nut hub", round(hx, 3), "camber", round(math.degrees(cam), 2))
    for o in dk: D.objects.remove(o)
    ca = [o for o in col.objects if o.parent == body and mname(o).startswith(("Brake_Caliper", "EXT_caliper")) and (verts(o)[:, 0].mean() > 0) == (s > 0) and (verts(o)[:, 1].mean() > 0) == (not rear)]; q = np.concatenate([verts(o) for o in ca]) - np.array(c); ang = math.degrees(math.atan2(q[:, 2].mean(), q[:, 1].mean())); print("   caliper x", q[:, 0].min().round(3), q[:, 0].max().round(3), "r", np.hypot(q[:, 1], q[:, 2]).min().round(3), np.hypot(q[:, 1], q[:, 2]).max().round(3), "angle", round(ang, 1))
    for o in ca: D.objects.remove(o)
    Rd = .186 if rear else .180; xd = s*float(a.get("discx", .010)); bm = bmesh.new(); RP.disc(bm, xd, Rd, Rd - .066); add("RL_DISC_" + k, bm, ["RL_DISC", "RL_BELL", "RL_VENT"], e, 30)
    bm = bmesh.new(); RP.caliper(bm, xd, ang, Rd, .122, 70); o = add("RL_CALIPER_" + k, bm, ["RL_CALIPER", "R2_ALU", "RL_VENT"], root, 30); md = o.modifiers.new("b", "BEVEL"); md.width = .0022; md.segments = 2; md.limit_method = "ANGLE"; md.angle_limit = math.radians(38); o.location = c; o.rotation_euler = (0, cam, 0)
    if not rear: q = o.constraints.new("COPY_ROTATION"); q.target = e; q.use_x = q.use_y = False; q.use_z = True; q.owner_space = q.target_space = "LOCAL"                       # the front ones steer with the wheel
# ---------- edge trim
def tree(ns):
    P, F, k = [], [], 0
    for n in ns: o = D.objects[n]; P += verts(o).tolist(); F += [[i + k for i in p.vertices] for p in o.data.polygons]; k += len(o.data.vertices)
    return BVHTree.FromPolygons(P, F)
T = tree(["Object_372", "Object_396", "R2_CORNER_L", "R2_CORNER_R"])
def bead(name, P, r=.0046, seg=14):
    P = [Vector(p) for p in P]; bm = bmesh.new(); V = []; up = None
    for i, p in enumerate(P):
        t = (P[min(i+1, len(P)-1)] - P[max(i-1, 0)]).normalized(); u = (Vector((1, 0, 0)) - t*t.x); u = u.normalized() if u.length > .2 else t.orthogonal().normalized(); w = t.cross(u); k = min(1, .25 + min(i, len(P) - 1 - i)*.25); V.append([bm.verts.new(p + (u*math.cos(q) + w*math.sin(q))*r*k) for q in np.linspace(0, 2*math.pi, seg, endpoint=False)])
    for i in range(len(V) - 1): [bm.faces.new((V[i][k], V[i][(k+1) % seg], V[i+1][(k+1) % seg], V[i+1][k])) for k in range(seg)]
    return add(name, bm, ["RL_TRIM"], body, 60)
def smooth(t, v, deg, it=4):
    w = np.ones(len(t), bool)
    for _ in range(it): c = np.polynomial.Polynomial.fit(t[w], v[w], deg); d = np.abs(c(t) - v); w = d < max(.0022, 2.2*np.median(d[w]))
    return c, w
for k in ("FL", "FR", "RL", "RR"):
    s = -1 if k[1] == "L" else 1; c = D.objects["LEAD_WHEEL_" + k].location; A, Rr, X = [], [], []
    for an in np.arange(-14, 196, 1.5):
        ca_, sa_ = math.cos(math.radians(an)), math.sin(math.radians(an))
        for rad in np.arange(.345, .470, .0008):
            h = T.ray_cast(Vector((s*1.25, c.y + rad*ca_, c.z + rad*sa_)), Vector((-s, 0, 0)), .46)[0]
            if h: A.append(an); Rr.append(rad); X.append(h.x); break
    A, Rr, X = map(np.array, (A, Rr, X)); lo, hi = (float(q) for q in a.get("arc" + k[0], "-8,150" if k[0] == "R" else "4,186").split(",")); m = (A >= lo) & (A <= hi); fr, w = smooth(A[m], Rr[m], 11); fx, w2 = smooth(A[m], X[m], 9); tt = np.linspace(max(lo, A[m].min()), min(hi, A[m].max()), 150); print("ARCH", k, "edge radius", round(float(Rr[m].min()), 3), round(float(Rr[m].max()), 3), "corners left the curve by mm", round(1000*float(np.abs(fr(A[m]) - Rr[m])[w].max()), 2), "kept", int(w.sum()), "of", int(m.sum()))
    bead("RL_ARCH_" + k, [(fx(t) - s*.0010, c.y + (fr(t) + .0004)*math.cos(math.radians(t)), c.z + (fr(t) + .0004)*math.sin(math.radians(t))) for t in tt])
def rounded(pts, r, n=9):
    out = []; N = len(pts)
    for i, p in enumerate(pts):
        p, q, s = Vector(p), Vector(pts[i-1]), Vector(pts[(i+1) % N]); u, v = (q - p).normalized(), (s - p).normalized(); ri = r[i]
        if ri <= 0: out.append(p.copy()); continue
        h = math.acos(max(-1, min(1, u.dot(v))))/2; t = min(ri/math.tan(h), .45*(q-p).length, .45*(s-p).length); ri = t*math.tan(h); c = p + (u+v).normalized()*(ri/math.sin(h)); a0 = p + u*t - c; a1 = p + v*t - c; w = math.atan2(a0.x*a1.y - a0.y*a1.x, a0.dot(a1)); out += [Vector((c.x + a0.x*math.cos(w*k/n) - a0.y*math.sin(w*k/n), c.y + a0.x*math.sin(w*k/n) + a0.y*math.cos(w*k/n))) for k in range(n+1)]
    return out
Q = rounded([(.8985, .06), (.890, .560), (.720, .553), (.586, .512), (.528, .06)], [0, .045, .10, .070, 0])
for s in (-1, 1):
    P = [Q[0]]
    for q in Q[1:]: d = (q - P[-1]).length; P += [P[-1].lerp(q, t) for t in np.linspace(0, 1, max(2, int(d/.006)))[1:]]
    cen = Vector((.72, .40)); K = []; pl = np.array([(q.x, q.y - .015) for q in P]); al = np.r_[0, np.cumsum(np.hypot(*np.diff(pl, axis=0).T))]
    for t in np.arange(0, al[-1], .002):                           # rays from behind onto the skin just outside the cut, extended to the cut itself; hardly any smoothing, the skin turns quickly round the corner
        q = Vector((np.interp(t, al, pl[:, 0]), np.interp(t, al, pl[:, 1])))
        if q.y < .338 or (q.x > .8 and q.y < .300): continue
        o_ = (q - Vector((cen.x, cen.y - .015))).normalized(); h, h2 = (T.ray_cast(Vector((s*(q.x + o_.x*e_), -4, q.y + o_.y*e_)), Vector((0, 1, 0)), 2.6)[0] for e_ in (.0012, .0034))
        if h: K.append((s*(q.x + o_.x*.0004), h.y + (max(-.012, min(.012, (h.y - h2.y)*.36)) if h2 else 0), q.y + o_.y*.0004))
    K = np.array(K); y = K[:, 1].copy(); med = np.array([np.median(y[max(0, i-6):i+7]) for i in range(len(y))]); y = np.where(np.abs(y - med) > .020, med, y); w_ = np.hanning(15)[1:-1]; K[:, 1] = np.convolve(np.r_[[y[0]]*6, y, [y[-1]]*6], w_/w_.sum(), "valid"); K = K[::2]; print("CORNER", s, len(K), "y", K[::16, 1].round(3).tolist(), "largest step mm", round(1000*float(np.abs(np.diff(K[:, 1])).max()), 1)); bead("RL_CORNER_TRIM_" + ("L" if s < 0 else "R"), K, .0050)
    bead("RL_CORNER_LOW_" + ("L" if s < 0 else "R"), [(s*.5686, y_, .3392) for y_ in np.linspace(-2.050, -2.300, 44)], .0040)
# the shelf left by the cut under the corner: gone
for n in ("Object_396", "R2_CORNER_L", "R2_CORNER_R"):
    o = D.objects[n]; bm = bmesh.new(); bm.from_mesh(o.data); g_ = [f for f in bm.faces if abs(f.normal.z) > .75 and abs(f.calc_center_median().z - .3385) < .006 and abs(f.calc_center_median().x) > .535 and f.calc_center_median().y < -1.75]; print("shelf", n, len(g_)); bmesh.ops.delete(bm, geom=g_, context="FACES"); bm.to_mesh(o.data); bm.free()
# ---------- the nose in race livery: the skin's slashes go on over the bumper, right-hand corner red, number on the bonnet, lamps on, splitter, dive planes, tow strap
import ego_ext_dress as ED
WHITE, RED, BLACK = (.70, .70, .69), (.62, .010, .012), (.012, .012, .013); nv = np.array([.80, .34, -.58]); nv /= np.linalg.norm(nv); c0 = float(nv @ np.array([.42, -2.25, .60]))
# (the Hux mark on the flanks is laid on once more, from the side and on the same spot: in the painted picture the top of the ghost's head was cut off where the skin turns into the roof view)
def race_paint(m, nose):
    g = ED.H(m); p, x, y, z = g.obj(); nx, ny, nz = ED.geo(g); nt = m.node_tree; tx = {q.image.name.lower()[:4]: q for q in nt.nodes if q.type == "TEX_IMAGE" and q.image}; body_, prop_ = tx["body"], tx["prop"]; dst, dpr = [l.to_socket for l in body_.outputs[0].links], [l.to_socket for l in prop_.outputs[0].links]
    f = g.math("ADD", g.math("ADD", g.math("MULTIPLY", x, float(nv[0])), g.math("MULTIPLY", y, float(nv[1]))), g.math("MULTIPLY", z, float(nv[2]))); front = g.rng(y, 1.2496, 1.2504)
    def stripe(c, cen, w, col, where=None): k = g.rng(g.math("ABSOLUTE", g.math("SUBTRACT", f, cen)), w/2 + .0004, w/2 - .0004); return g.mix(g.math("MULTIPLY", k, where) if where is not None else k, c, col)
    c = body_.outputs[0]
    if nose:
        c = g.mix(0., WHITE, WHITE)
        for cen, w, col in ((c0, .300, RED), (c0 + .2350, .120, BLACK), (c0 - .19, .030, BLACK), (c0 + .32, .016, RED)): c = stripe(c, cen, w, col)
    c = g.mix(g.math("MULTIPLY", g.rng(f, .8096, .8104), front), c, RED); c = stripe(c, .7750, .036, BLACK, front); c = stripe(c, .7360, .010, RED, front)
    if nose: c = g.mix(g.rng(z, .2354, .2346), c, BLACK)
    q, al = ED.decals(g, x, y, z, nx, ny, nz, [("hudware_k", "front", (0, .505), (.60, .09)), ("arrow_side", "front", (.325, .499), (.0776, .0647)), ("tech1", "left", (1.756, .4665), (.164, .123)), ("tech1", "right", (1.756, .4665), (.164, .123))] if nose else [("p84", "topfront", (-.03, 1.44), (.46, .46)), ("hux_k", "left", (-1.22, .800), (.3744, .1456)), ("hux_k", "right", (-1.22, .800), (.3744, .1456))]); c = g.mix(al, c, q); [nt.links.new(c, s_) for s_ in dst]
    if nose: k = g.n("ShaderNodeRGB"); k.outputs[0].default_value = (0, .30, 1, 1); [nt.links.new(k.outputs[0], s_) for s_ in dpr]; [nt.nodes.remove(q_) for q_ in (body_, prop_)]
nose = D.materials["R2_PAINT"].copy(); nose.name = "RL_NOSE"; race_paint(nose, True); race_paint(D.materials["R2_PAINT"], False)
def give(n, m, front=False):                                       # other material, for the whole object or only for its faces in front
    o = D.objects.get(n)
    if not o: print("missing", n); return
    if not front: o.data.materials.clear(); o.data.materials.append(m); return
    o.data.materials.append(m); k = len(o.data.materials) - 1; v = verts(o); [setattr(p, "material_index", k) for p in o.data.polygons if v[p.vertices[0], 1] > 0]
give("Object_322", nose)
g = G(mat("RL_LAMPGLASS")); t = g.n("ShaderNodeBsdfTransparent"); t.inputs[0].default_value = (.93, .94, .95, 1); gl = g.n("ShaderNodeBsdfGlossy"); gl.inputs["Roughness"].default_value = .02; fr = g.n("ShaderNodeFresnel"); fr.inputs[0].default_value = 1.45; q = g.n("ShaderNodeMixShader"); g.k(fr.outputs[0], q.inputs[0]); g.k(t.outputs[0], q.inputs[1]); g.k(gl.outputs[0], q.inputs[2]); g.k(q.outputs[0], g.out.inputs[0])
g = G(mat("RL_PROJECTOR")); lw = g.n("ShaderNodeLayerWeight"); lw.inputs[0].default_value = .5; g.bsdf(Base_Color=(.05, .05, .055), Roughness=.05, Coat_Weight=1., Emission_Color=(.92, .96, 1.), Emission_Strength=g.rng(lw.outputs["Facing"], .60, .05, .3, 11.)); g = G(mat("RL_DRL")); p, x, y, z = g.obj(); ln = g.math("ABSOLUTE", g.math("SUBTRACT", g.math("FRACT", g.math("DIVIDE", g.math("SUBTRACT", z, .425), .0165)), .5)); dt = g.math("ABSOLUTE", g.math("SUBTRACT", g.math("FRACT", g.math("MULTIPLY", g.math("ABSOLUTE", x), 1/.030)), .5)); e_ = g.math("MULTIPLY", g.rng(ln, .24, .12), g.rng(dt, .50, .36, .35, 1.)); g.bsdf(Base_Color=(.30, .31, .33), Metallic=.8, Roughness=.16, Emission_Color=(.88, .94, 1.), Emission_Strength=g.math("MULTIPLY", e_, 14.))                     # rows of LEDs, not a white plate
g = G(mat("RL_DRLPLAIN")); g.bsdf(Base_Color=(.8, .8, .8), Roughness=.3, Emission_Color=(.88, .94, 1.), Emission_Strength=7.); g = G(mat("RL_CHROME")); g.bsdf(Base_Color=(.72, .73, .75), Metallic=1., Roughness=.09); g = G(mat("RL_MARKER")); g.bsdf(Base_Color=(.62, .19, .02), Roughness=.18, Coat_Weight=1.)
for n, k in (("Object_428", "RL_LAMPGLASS"), ("Object_316", "RL_LAMPGLASS"), ("Object_366", "RL_PROJECTOR"), ("Object_368", "RL_DRLPLAIN"), ("Object_314", "RL_DRL"), ("Object_318", "RL_DRL"), ("Object_326", "RL_MARKER"), ("Object_338", "RL_CHROME"), ("Object_420", "RL_CHROME")): give(n, mat(k))
give("Object_382", mat("RL_CHROME"), True); o = D.objects.get("Object_404"); (D.objects.remove(o) if o else None)                               # (the maker's badge goes)
T2 = tree(["Object_320", "Object_322"]); C2 = Vector((0, 1.25))
def skin(ph, z): s_, c_ = math.sin(math.radians(ph)), math.cos(math.radians(ph)); h = T2.ray_cast(Vector((3.2*s_, 1.25 + 3.2*c_, z)), Vector((-s_, -c_, 0)), 3.1)[0]; return h
def outline(phs, zs, it=2):                                        # points on the bumper seen from above, evened out, with outward normals
    rr = [skin(p_, z_) for p_, z_ in zip(phs, zs)]; r = np.array([(Vector(h.xy) - C2).length if h else np.nan for h in rr]); g_ = ~np.isnan(r); r = np.interp(phs, np.array(phs)[g_], r[g_]); r = np.array([np.median(r[max(0, i-3):i+4]) for i in range(len(r))])
    for _ in range(it): r = np.convolve(np.r_[[r[0]]*2, r, [r[-1]]*2], np.array([1, 2, 3, 2, 1])/9, "valid")
    P = np.stack([r*np.sin(np.radians(phs)), 1.25 + r*np.cos(np.radians(phs))], 1); d = np.gradient(P, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]; n_ = np.stack([-d[:, 1], d[:, 0]], 1); n_ *= np.sign((n_*(P - np.array(C2))).sum(1))[:, None]; return P, n_
def strip(bm, rows, mi, close=False):                               # rows of points -> quads, one material per band
    V = [[bm.verts.new(p) for p in r] for r in rows]; m = len(V[0])
    for i in range(len(V) - 1):
        for k in range(m if close else m - 1): bm.faces.new((V[i][k], V[i][(k+1) % m], V[i+1][(k+1) % m], V[i+1][k])).material_index = mi[k]
    if close: bm.faces.new(V[0]).material_index = 0; bm.faces.new(V[-1][::-1]).material_index = 0
phs = np.linspace(-69, 69, 185); P, n_ = outline(phs, [.150]*len(phs)); of = .006 + .050*np.clip((69 - np.abs(phs))/9, 0, 1)**.5; zt, zb = .1290, .1190; bm = bmesh.new()
strip(bm, [[(*(P[i] - n_[i]*.07), zt), (*(P[i] + n_[i]*(of[i] - .009)), zt), (*(P[i] + n_[i]*(of[i] - .0012)), zt), (*(P[i] + n_[i]*of[i]), zt - .0012), (*(P[i] + n_[i]*of[i]), zb), (*(P[i] - n_[i]*.07), zb)] for i in range(len(phs))], [0, 1, 1, 1, 0, 0], True); add("RL_SPLITTER", bm, ["R2_CARBON", "R2_ACCENT"], body, 30); print("SPLITTER y", P[len(P)//2].round(3).tolist(), "ends", P[0].round(3).tolist(), P[-1].round(3).tolist())
bm = bmesh.new(); nr_ = 0
for ph in (-43, -14, 14, 43):
    i = int(np.abs(phs - ph).argmin()); a_ = Vector((*(P[i] + n_[i]*.030), zt - .002)); h = skin(ph, .235)
    if not h or (Vector(h.xy) - C2).length < np.linalg.norm(P[i] - np.array(C2)) - .11: continue
    b_ = h - Vector((*n_[i], 0))*.006; d = b_ - a_; M = Matrix.Translation((a_ + b_)/2) @ d.to_track_quat("Z", "Y").to_matrix().to_4x4(); bmesh.ops.create_cone(bm, cap_ends=True, segments=20, radius1=.0034, radius2=.0034, depth=d.length, matrix=M); bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=.0085, radius2=.0075, depth=.007, matrix=Matrix.Translation(a_ + Vector((0, 0, .003)))); nr_ += 1
print("RODS", nr_); add("RL_SPLITTER_RODS", bm, ["R2_ALU"], body, 30); bm = bmesh.new()
for s in (-1, 1):
    for z0, rise, w0 in ((.325, .066, .064), (.545, .050, .050)):
        t = np.linspace(0, 1, 30); ph = s*(54.5 + 15.5*t); zz = z0 + rise*t; Q_, m_ = outline(ph, zz, 1); w = w0*np.clip(t/.30, .02, 1)**.55*(1 - .12*t); up = .010*np.clip(t/.5, 0, 1); rows = [[(*(Q_[i] - m_[i]*.010), zz[i]), (*(Q_[i] + m_[i]*w[i]), zz[i] + up[i]), (*(Q_[i] + m_[i]*w[i]), zz[i] + up[i] - .0034), (*(Q_[i] - m_[i]*.010), zz[i] - .0034)] for i in range(30)]; strip(bm, rows, [0]*4, True)
add("RL_CANARDS", bm, ["R2_CARBON"], body, 30)
def bend(P, r=.10, n=8):
    P = [Vector(p) for p in P]; out = [P[0]]
    for i in range(1, len(P) - 1): p, u, v = P[i], P[i-1] - P[i], P[i+1] - P[i]; t = min(r, .45*u.length, .45*v.length); a_, b_ = p + u.normalized()*t, p + v.normalized()*t; out += [(1-k)**2*a_ + 2*k*(1-k)*p + k*k*b_ for k in [j/n for j in range(n+1)]]
    return out + [P[-1]]
h = T2.ray_cast(Vector((.41, 4, .505)), Vector((0, -1, 0)))[0]; b_ = bend([h + Vector((0, y_, z_)) for y_, z_ in ((-.05, .014), (.012, .012), (.062, -.004), (.068, -.072), (.045, -.100), (.022, -.072), (.012, -.006), (-.05, -.004))], .035, 6); bm = bmesh.new(); rows = []
for i, p in enumerate(b_): d = (b_[min(i+1, len(b_)-1)] - b_[max(i-1, 0)]).normalized(); q = d.cross(Vector((1, 0, 0))).normalized(); rows.append([tuple(p + Vector((sx*.0235, 0, 0)) + q*sz*.0016) for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
strip(bm, rows, [0]*4, True); add("RL_TOW_F", bm, ["R2_TOW"], body, 50); print("TOW", [round(q, 3) for q in h])
for _ in range(3): D.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
bpy.ops.file.pack_all(); f = R + "/" + a.get("out", "out/lead_reel.blend"); bpy.ops.wm.save_as_mainfile(filepath=f, compress=True); print("SAVED", f, round(os.path.getsize(f)/1e6, 1), "MB", len(col.objects), "objects")
