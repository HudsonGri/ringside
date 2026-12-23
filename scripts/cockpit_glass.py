"""Insects, mud and grass on the outside of the windscreen. The build places the old, dried ones (dried); animate(csv) (called by cockpit_anim) adds the new ones at run time from the files beside the csv:
events.json bug_hits [t, ...] and glass_hits.json hits [[t, x, y, size, kind], ...] (car frame, plan view; kind 0 clod, 1 grit, 2 grass, 3 tuft). Re-running replaces them.
Textures come from cockpit_glasstex.py, looked for in ~/ring/out/glass, then ~/ring/cockpit_wip/tex. A cockpit file built with an older version is brought up to date by animate() (see refresh).
dirt(): what the Porsche leaves on the pane from frame 284 on and what then stays (cockpit_dirttex.py paints it). It is a skin of its own just outside the pane (DIRT_glass_wind, material ck_dirt), switched by ONE value node, DIRT_NOW = film frame: every speck, streak and puff carries its own arrival frame in the maps. Any camera that looks through the pane at film frame n sees the same dirt.
Material gl_splat, value node SPLAT_GLOW: how brightly the marks light up from inside when daylight or sun is on them. Object properties: age (frames since impact), streak (frames the tail takes), opac, dry."""
import bpy, json, math, os, random
import numpy as np
from mathutils import Vector as V, Matrix
from mathutils.bvhtree import BVHTree
VERSION, COLS, ROWS = 8, 8, 5
TEX = [os.path.expanduser(p) for p in ("~/ring/out/glass", "~/ring/cockpit_wip/tex")]
ROW = {"bug": 0, 0: 1, 2: 2, "old": 3}; TILE_MM = {"bug": (32, 48), 0: (48, 72), 2: (48, 72), "old": (32, 48), 1: (16, 24), 3: (48, 72), "chip": (16, 24)}
BUG_PX = [(1036, 160, 1.60, 3), (1640, 150, 1.25, 6), (902, 186, 1.45, 1), (1108, 222, 1.30, 0), (1776, 192, 1.35, 4)]      # where new insects land: hero pixels, size, tile. Clear of the Porsche (x 1300-1560) and of the driver's sight line
OLD_PX = [(884, 218, 1.60, 5), (1716, 126, 1.35, 0), (842, 142, 1.0, 2), (962, 118, 1.05, 7), (1002, 236, 1.0, 4), (1142, 246, .95, 3), (1602, 232, 1.0, 1), (1806, 222, 1.0, 6), (1372, 104, .70, 4)]      # two larger, seven medium; the many small ones are strewn by dried()
def tile_uv(kind, var): j, i = (ROW[kind], var % 8) if kind in ROW else (4, var % 5) if kind == 1 else (4, 5 + var % 2) if kind == 3 else (4, 7); return i / COLS, 1 - (j + 1) / ROWS, (i + 1) / COLS, 1 - j / ROWS
def image(name, data=True):
    f = next((d + "/" + name for d in TEX if os.path.exists(d + "/" + name)), None)
    if not f: raise FileNotFoundError(name + " not in " + ", ".join(TEX))
    for i in [i for i in bpy.data.images if i.get("glass_src") == name and i.get("glass_time") != os.path.getmtime(f)]: bpy.data.images.remove(i)
    i = next((i for i in bpy.data.images if i.get("glass_src") == name), None)
    if not i: i = bpy.data.images.load(f, check_existing=False); i.name = "gl_" + name; i["glass_src"] = name; i["glass_time"] = os.path.getmtime(f); i.pack()
    i.colorspace_settings.name = "Non-Color" if data else "sRGB"; return i
LOOK = dict(op=4.0, vary=.6, soft=(.0010, .0022), glow=.25, core=.70, tint=(.62, .56, .40), rim=.15)      # strength of the marks, tuned in the graded shot
def material(name="gl_splat", **k):
    """thin film that scatters light forward: against an even bright sky it is almost invisible, against dark trees it glows a little, raking sun lights its dried rim. The tail runs up the glass as age grows and thins out behind"""
    K = {**LOOK, **k}; m = bpy.data.materials.get(name)
    if m and m.get("glass_version") == VERSION: return m
    if m: bpy.data.materials.remove(m)
    m = bpy.data.materials.new(name); m["glass_version"] = VERSION; m.use_nodes = True; t = m.node_tree; t.nodes.clear(); L = t.links.new
    def n(k, ins={}, **a):
        q = t.nodes.new("ShaderNode" + k)
        for i, v in a.items(): setattr(q, i, v)
        for i, v in ins.items():
            if hasattr(v, "links"): L(v, q.inputs[i])
            else: q.inputs[i].default_value = (*v, 1.0) if isinstance(v, tuple) and q.inputs[i].type == "RGBA" and len(v) == 3 else v
        return q
    def mt(op, a, b=0.0, clamp=False): return n("Math", {0: a, 1: b}, operation=op, use_clamp=clamp).outputs[0]
    at = lambda k: n("Attribute", attribute_type="OBJECT", attribute_name=k).outputs["Fac"]; age, stk, op, dry = at("age"), at("streak"), at("opac"), at("dry"); uv = n("TexCoord").outputs["UV"]; val = n("Value"); val.name = val.label = "SPLAT_GLOW"; val.outputs[0].default_value = K["glow"]
    c = n("TexImage", {0: uv}, image=image("splat_col.png", False), extension="CLIP", interpolation="Linear"); soft = mt("MULTIPLY", c.outputs[1], .16)      # edges melt over about 1.5 mm: the mark is out of focus for a lens that looks at the road
    for r_, w_ in ((K["soft"][0], .10), (K["soft"][1], .11)):
        for k_ in range(4): a_ = math.pi / 2 * k_ + (.4 if r_ == K["soft"][1] else 0); soft = mt("ADD", soft, mt("MULTIPLY", n("TexImage", {0: n("VectorMath", {0: uv, 1: (r_ * math.cos(a_), r_ * math.sin(a_), 0)}, operation="ADD").outputs[0]}, image=image("splat_col.png", False), extension="CLIP", interpolation="Linear").outputs[1], w_))
    d = n("SeparateColor", {0: n("TexImage", {0: uv}, image=image("splat_dat.png"), extension="CLIP", interpolation="Linear").outputs[0]}).outputs; T, H, rim = d[0], d[1], d[2]
    p = mt("DIVIDE", age, mt("MAXIMUM", stk, .5), True); ease = mt("SUBTRACT", 1.0, mt("POWER", mt("SUBTRACT", 1.0, p), 2.3)); grow = mt("DIVIDE", mt("SUBTRACT", mt("ADD", mt("MULTIPLY", ease, 1.08), .035), T), .055, True); live = mt("GREATER_THAN", age, -.02)
    after = mt("DIVIDE", mt("SUBTRACT", age, stk), mt("MULTIPLY", mt("MAXIMUM", stk, .5), 3.0), True); thin = mt("SUBTRACT", 1.0, mt("MULTIPLY", mt("MULTIPLY", T, after), .40)); rn = n("ObjectInfo").outputs["Random"]; a = mt("MULTIPLY", mt("MULTIPLY", mt("MULTIPLY", mt("MULTIPLY", soft, mt("ADD", K["op"], mt("MULTIPLY", rn, K["vary"]))), grow), mt("MULTIPLY", live, op)), thin, True); core = mt("MULTIPLY", mt("DIVIDE", mt("SUBTRACT", H, .30), .45, True), K["core"]); tint = n("VectorMath", {0: n("VectorMath", {0: c.outputs[0], 1: K["tint"]}, operation="MULTIPLY").outputs[0], "Scale": mt("ADD", .55, mt("MULTIPLY", rn, .45))}, operation="SCALE").outputs[0]; mx = n("VectorMath", {0: tint, "Scale": mt("SUBTRACT", 1.0, core)}, operation="SCALE").outputs[0]
    wet = mt("MULTIPLY", mt("SUBTRACT", 1.0, dry), mt("SUBTRACT", 1.0, mt("MULTIPLY", mt("DIVIDE", age, 90.0, True), .7))); nr = n("Bump", {"Height": mt("MULTIPLY", H, grow), "Distance": .00035, "Strength": .8}).outputs[0]
    lit = n("VectorMath", {0: mx, "Scale": mt("MULTIPLY", val.outputs[0], mt("ADD", 1.0, mt("MULTIPLY", rim, K["rim"])))}, operation="SCALE").outputs[0]; body = n("MixShader", {0: .82, 1: n("BsdfDiffuse", {"Color": mx, "Normal": nr}).outputs[0], 2: n("BsdfTranslucent", {"Color": lit, "Normal": nr}).outputs[0]}).outputs[0]
    gl = n("BsdfAnisotropic" if "ShaderNodeBsdfAnisotropic" in dir(bpy.types) and "ShaderNodeBsdfGlossy" not in dir(bpy.types) else "BsdfGlossy", {"Color": (1, 1, 1), "Roughness": .16, "Normal": nr}).outputs[0]; s = n("MixShader", {0: mt("ADD", .004, mt("MULTIPLY", wet, .014)), 1: body, 2: gl}).outputs[0]
    L(n("MixShader", {0: a, 1: n("BsdfTransparent").outputs[0], 2: s}).outputs[0], n("OutputMaterial").inputs[0]); return m
class Glass:
    """the pane, answering in the space of EGO_ROOT's children"""
    def __init__(s, o): m = o.matrix_local; s.o = o; s.vs = [m @ v.co for v in o.data.vertices]; s.t = BVHTree.FromPolygons(s.vs, [list(p.vertices) for p in o.data.polygons])
    def plan(s, x, y):
        l, n, i, d = s.t.ray_cast(V((x, y, 3)), V((0, 0, -1))); return (l, n if n.z > 0 else -n) if l else (None, None)
    def px(s, x, y):
        import cockpit_cam as C; l = s.t.ray_cast(V(C.POS), V(C.ray(x, y)).normalized())[0]; return s.plan(l.x, l.y) if l else (None, None)
def flow(l, rnd, j=.07): return .5 * l.x + rnd.gauss(0, j)          # the air runs up the glass and fans outwards
def decal(gl, l, n, kind, var, scale, name, mat, col, rot=0.0, flip=False, res=(4, 6), lift=.0006):
    """a patch of the atlas laid on the outer face, impact point at l, tile's up direction pointing up the glass (towards the roof)"""
    w, h = (q * scale / 1000 for q in TILE_MM[kind]); up = V((0, -1, 0)); up = (up - n * n.dot(up)).normalized(); up = Matrix.Rotation(rot, 3, n) @ up; right = up.cross(n); right = -right if right.x < 0 else right; u0, v0, u1, v1 = tile_uv(kind, var); vs, uv = [], []
    for j in range(res[1] + 1):
        for i in range(res[0] + 1): a, b = i / res[0], j / res[1]; p = l + right * (a - .5) * w + up * (b - .30) * h; q, m = gl.plan(p.x, p.y); vs.append((q + m * lift) if q else p + n * lift); uv.append((u0 + (u1 - u0) * ((1 - a) if flip else a), v0 + (v1 - v0) * b))
    k = res[0] + 1; fs = [(j * k + i, j * k + i + 1, (j + 1) * k + i + 1, (j + 1) * k + i) for j in range(res[1]) for i in range(res[0])]; me = bpy.data.meshes.new(name); me.from_pydata([v - l for v in vs], [], fs); L = me.uv_layers.new(name="UVMap")
    for f in me.polygons:
        for q, vi in zip(f.loop_indices, f.vertices): L.data[q].uv = uv[vi]
        f.use_smooth = True
    me.materials.append(mat); o = bpy.data.objects.new(name, me); col.objects.link(o); o.parent = gl.o.parent; o.matrix_parent_inverse = Matrix.Identity(4); o.matrix_local = Matrix.Translation(l); o.visible_shadow = False
    for a, b in (("age", 1e4), ("streak", 8.0), ("opac", 1.0), ("dry", 0.0)): o[a] = b
    return o
def dried(gl, mat, col):
    """what was on the glass before the shot: two larger marks, a few medium ones, many small dashes, most of them faded; hundreds of still smaller specks are painted into wind_film.png. mat is kept for the caller's sake, gl_splat is used"""
    rnd = random.Random(11); out = []; mat = material()
    def one(l, n, kind, var, sc, name, dry, op):
        if l: o = decal(gl, l, n, kind, var, sc, name, mat, col, flow(l, rnd), rnd.random() < .5); o["dry"] = dry; o["opac"] = op; out.append(o)
    for k, (x, y, sc, var) in enumerate(OLD_PX): one(*gl.px(x, y), "old", var, sc, f"BUG_old{k:02d}", rnd.uniform(.75, 1), rnd.uniform(.60, .85) if k > 1 else .85)
    k = 0
    for i in range(400):
        if k >= 74: break
        l, n = gl.px(rnd.uniform(790, 1890), rnd.uniform(88, 268)) if k < 58 else gl.plan(rnd.uniform(-.7, .7), rnd.uniform(.35, 1.5))
        if l and all((l - o.location).length > .022 for o in out): one(l, n, "old" if rnd.random() < .7 else 1, rnd.randrange(8), .30 + .45 * rnd.random() ** 1.8, f"BUG_small{k:02d}", 1.0, rnd.uniform(.35, .85)); k += 1
    one(*gl.px(1176, 246), "chip", 0, .9, "CHIP", 1.0, .8); gl.o["glass_version"] = VERSION; return out
def refresh(gl, col):
    """bring a cockpit file from an older build up to date"""
    for o in [o for o in bpy.data.objects if o.name.startswith(("BUG_", "CHIP"))]: bpy.data.objects.remove(o)
    print("glass: refreshed to version", VERSION, "|", len(dried(gl, None, col)), "old marks")
def film():
    """make sure ck_glass_wind shows the film that belongs to these marks, whatever the build loaded"""
    g = bpy.data.materials.get("ck_glass_wind"); f = [q for q in g.node_tree.nodes if q.type == "TEX_IMAGE" and q.image and "wind_film" in q.image.name] if g else []
    for q in f: q.image = image("wind_film.png")
    if not f: print("glass: WARNING, no wind_film node in ck_glass_wind")
DIRT_T, DIRT_F0, DIRT_STEP, DIRT_VMAX = (284.1, 286.6, 289.6, 291.9, 295.4, 298.4, 301.9, 306.1), 278.0, .6, .90      # frames in which the eight puffs land (dirt_hits of events.json); code of the maps, see cockpit_dirttex.py
DIRT_LOOK = dict(amount=.88, glow=.64, dust=(.300, .214, .132), floor=.13, thin=.92, phase=(.62, 1.15, .5), cap=.86, sun=.48); DIRT_MAPS = ("dirt_dat.png", "dirt_col.png", "dirt_veil0.png", "dirt_veil1.png", "dirt_veil2.png")      # dirt_lane.png (revision 3) is used when it is there
def _dirt_skin():
    """the outer face of the pane once more, .4 mm further out. UVMap = plan of the pane, as the maps are painted"""
    o = bpy.data.objects.get("DIRT_glass_wind"); pane = bpy.data.objects.get("GLASS_WINDSCREEN")
    if o or not pane: return o
    from mathutils.bvhtree import BVHTree
    src = pane.data; T = BVHTree.FromPolygons([v.co for v in src.vertices], [p.vertices[:] for p in src.polygons]); up = [p for p in src.polygons if T.ray_cast(p.center + V((0, 0, .5)), V((0, 0, -1)))[2] == p.index]; ids = sorted({i for p in up for i in p.vertices}); new = {i: k for k, i in enumerate(ids)}; nv = {i: V((0, 0, 0)) for i in ids}
    for p in up:
        for i in p.vertices: nv[i] += p.normal * p.area * (1 if p.normal.z > 0 else -1)
    me = bpy.data.meshes.new("DIRT_glass_wind"); me.from_pydata([src.vertices[i].co + nv[i].normalized() * .0004 for i in ids], [], [([new[i] for i in p.vertices] if p.normal.z > 0 else [new[i] for i in reversed(p.vertices)]) for p in up]); u = me.uv_layers.new(name="UVMap").data; lo = [min(v.co[k] for v in src.vertices) for k in (0, 1)]; hi = [max(v.co[k] for v in src.vertices) for k in (0, 1)]
    for l in me.loops: c = src.vertices[ids[l.vertex_index]].co; u[l.index].uv = [(c[k] - lo[k]) / (hi[k] - lo[k]) for k in (0, 1)]
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons)); o = bpy.data.objects.new("DIRT_glass_wind", me); (pane.users_collection or [bpy.context.scene.collection])[0].objects.link(o); o.parent = pane.parent; o.matrix_parent_inverse = pane.matrix_parent_inverse.copy(); o.matrix_basis = pane.matrix_basis.copy()
    for k in ("visible_diffuse", "visible_shadow", "visible_volume_scatter"): setattr(o, k, False)      # the light in the cabin does not change
    return o
def dirt(**k):
    """what the Porsche leaves on the pane. Every speck, streak and puff carries its own arrival frame in the maps; ONE value node, DIRT_NOW = film frame, switches them all, for any camera"""
    K = {**DIRT_LOOK, **k}; o = _dirt_skin()
    if not o or not all(any(os.path.exists(d + "/" + f) for d in TEX) or any(i.get("glass_src") == f for i in bpy.data.images) for f in DIRT_MAPS): return None
    m = bpy.data.materials.get("ck_dirt") or bpy.data.materials.new("ck_dirt"); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); L = t.links.new; o.data.materials.clear(); o.data.materials.append(m)
    def n(kind, ins={}, nm="", **a):
        q = t.nodes.new("ShaderNode" + kind); q.name = "DIRT_" + (nm or kind); q.label = nm
        for i, v in a.items(): setattr(q, i, v)
        for i, v in ins.items():
            if hasattr(v, "links"): L(v, q.inputs[i])
            else: q.inputs[i].default_value = (*v, 1.0) if isinstance(v, tuple) and q.inputs[i].type == "RGBA" and len(v) == 3 else v
        return q
    def mt(op, a, b=0.0, clamp=False): return n("Math", {0: a, 1: b}, operation=op, use_clamp=clamp).outputs[0]
    def pic(f, data=True, near=False):
        kept = next((i for i in bpy.data.images if i.get("glass_src") == f), None) if o.get("reel") else None; i = kept or image(f, data) if any(os.path.exists(d + "/" + f) for d in TEX) else next(i for i in bpy.data.images if i.get("glass_src") == f); i.alpha_mode = "CHANNEL_PACKED" if data else "NONE"; return n("TexImage", {0: uv}, image=i, extension="EXTEND", interpolation="Closest" if near else "Linear")
    def val(nm, v): q = n("Value", nm=nm); q.outputs[0].default_value = v; return q.outputs[0]
    sc = lambda c, k_: n("VectorMath", {0: c, "Scale": k_}, operation="SCALE").outputs[0]; clear = n("BsdfTransparent").outputs[0]
    uv = n("UVMap", uv_map="UVMap").outputs[0]; now, amount, glow = val("NOW", 0.0), val("AMOUNT", K["amount"]), val("GLOW", K["glow"])
    P = [c for f in range(3) for c in n("SeparateColor", {0: pic(f"dirt_veil{f}.png").outputs[0]}).outputs[:3]]; late = mt("MULTIPLY", P[8], 2.6); tau = None
    for i, T in enumerate(DIRT_T): g = n("MapRange", {0: mt("SUBTRACT", mt("SUBTRACT", now, T), late), 1: 0.0, 2: 1.3, 3: 0.0, 4: 1.0}, interpolation_type="SMOOTHSTEP").outputs[0]; q = mt("MULTIPLY", P[i], g); tau = q if tau is None else mt("ADD", tau, q)
    if any(os.path.exists(d + "/dirt_lane.png") for d in TEX) or any(i.get("glass_src") == "dirt_lane.png" for i in bpy.data.images): ln_ = pic("dirt_lane.png").outputs[0]; lq = n("SeparateColor", {0: ln_}).outputs; lt_ = n("SeparateColor", {0: pic("dirt_lane.png", near=True).outputs[0]}).outputs[1]; ran = mt("GREATER_THAN", now, mt("ADD", mt("MULTIPLY", lt_, 255 * DIRT_STEP), DIRT_F0)); tau = mt("ADD", mt("MULTIPLY", tau, mt("SUBTRACT", 1.0, mt("MULTIPLY", lq[0], ran))), mt("MULTIPLY", mt("MULTIPLY", lq[2], ran), .02))      # a drop has run through the mud here
    ge = n("NewGeometry").outputs; cs = mt("ABSOLUTE", n("VectorMath", {0: ge["Incoming"], 1: ge["Normal"]}, operation="DOT_PRODUCT").outputs[1]); f = mt("MINIMUM", mt("SUBTRACT", 1.0, mt("EXPONENT", mt("MULTIPLY", mt("MULTIPLY", mt("MULTIPLY", tau, -DIRT_VMAX), amount), mt("DIVIDE", 1.0, mt("MAXIMUM", cs, .24))))), K["cap"])      # seen at a flat angle the same dust is denser
    # dust scatters light forwards: it glows where one looks towards the sun and is dull beside it, so the glow walks over the pane when the car turns (Henyey-Greenstein, 1 in the sun's own direction)
    S = n("CombineXYZ", {i: val("SUN_" + "XYZ"[i], v) for i, v in enumerate((.62, .66, .42))}).outputs[0]; I = n("VectorTransform", {0: ge["Incoming"]}, vector_type="VECTOR", convert_from="WORLD", convert_to="OBJECT").outputs[0]; ct = mt("MULTIPLY", n("VectorMath", {0: I, 1: S}, operation="DOT_PRODUCT").outputs[1], -1.0); a_, b_, g_ = K["phase"]; ph = mt("ADD", a_, mt("MULTIPLY", b_, mt("POWER", mt("DIVIDE", (1 - g_) ** 2, mt("SUBTRACT", 1 + g_ * g_, mt("MULTIPLY", 2 * g_, ct))), 1.5)))
    dust = n("RGB", nm="DUST"); dust.outputs[0].default_value = (*K["dust"], 1); veil = n("MixShader", {0: .82, 1: n("BsdfDiffuse", {"Color": dust.outputs[0]}).outputs[0], 2: n("BsdfTranslucent", {"Color": sc(dust.outputs[0], mt("MULTIPLY", glow, ph))}).outputs[0]}).outputs[0]
    d_ = pic("dirt_dat.png"); c_ = n("SeparateColor", {0: d_.outputs[0]}).outputs; e_ = pic("dirt_dat.png", near=True); w_ = n("SeparateColor", {0: e_.outputs[0]}).outputs; code = lambda s: mt("ADD", mt("MULTIPLY", s, 255 * DIRT_STEP), DIRT_F0); gone = mt("MULTIPLY", mt("GREATER_THAN", now, code(e_.outputs[1])), mt("LESS_THAN", e_.outputs[1], .998)); a = mt("MULTIPLY", c_[0], mt("MULTIPLY", mt("GREATER_THAN", now, code(w_[1])), mt("SUBTRACT", 1.0, gone)))
    col = pic("dirt_col.png", False).outputs[0]; thin = mt("POWER", mt("SUBTRACT", 1.0, c_[2], True), 2.0); clod = n("MixShader", {0: .55, 1: n("BsdfDiffuse", {"Color": col}).outputs[0], 2: n("BsdfTranslucent", {"Color": sc(col, mt("ADD", mt("MULTIPLY", thin, K["thin"]), K["floor"]))}).outputs[0]}).outputs[0]
    if o.get("reel"):      # behind-the-scenes reel: from outside the mud is a wet, thick body with relief; while it lands its front is a raised rim that runs outwards. From inside it looks as in the film
        since = mt("SUBTRACT", now, code(w_[1])); fresh = mt("SUBTRACT", 1.0, mt("DIVIDE", since, 1.9), True); grit = n("TexNoise", {"Vector": n("TexCoord").outputs["Object"], "Scale": 700.0, "Detail": 3.0}).outputs[0]; hg = mt("MULTIPLY", mt("MULTIPLY", a, mt("ADD", .30, c_[2])), mt("ADD", mt("ADD", .80, mt("MULTIPLY", grit, .40)), mt("MULTIPLY", fresh, .9))); bp = n("Bump", {"Strength": 1.0, "Distance": .0036, "Height": hg}).outputs[0]
        wet = n("BsdfPrincipled", {"Base Color": sc(col, mt("ADD", .085, mt("MULTIPLY", grit, .19))), "Roughness": .60, "Specular IOR Level": .04, "Coat Weight": .08, "Coat Roughness": .05, "Normal": bp, "Coat Normal": bp}).outputs[0]; clod = n("MixShader", {0: ge["Backfacing"], 1: wet, 2: clod}).outputs[0]
    L(n("MixShader", {0: a, 1: n("MixShader", {0: f, 1: clear, 2: veil}).outputs[0], 2: clod}).outputs[0], n("OutputMaterial").inputs[0]); m["dirt_version"] = VERSION; return o
def _sun_copy(co, name, o, strength):
    """a copy of the cabin's moving sun with its forest shadows, for one receiver only"""
    old = bpy.data.objects.get(name); old and bpy.data.objects.remove(old); s = co.copy(); s.name = name; s.data = co.data.copy(); mm = co.data.materials[0].copy(); mm.name = name; s.data.materials[0] = mm; bpy.context.scene.collection.objects.link(s); s.visible_diffuse = True
    for k in ("visible_camera", "visible_glossy", "visible_transmission", "visible_volume_scatter", "visible_shadow"): setattr(s, k, False)
    em = next(n for n in mm.node_tree.nodes if n.type == "EMISSION"); q = em.inputs[1].links[0].from_node if em.inputs[1].is_linked else None
    if q: i = next(i for i in q.inputs if not i.is_linked); i.default_value *= strength
    c = bpy.data.collections.get("LL_" + name) or bpy.data.collections.new("LL_" + name); c.objects.get(o.name) or c.objects.link(o); s.light_linking.receiver_collection = c
def dirt_sun(strength=DIRT_LOOK["sun"], start=1, frames=425):
    """to be called when the shot is assembled. The cabin's moving sun (CABINSUN) is kept from diffuse surfaces, so the dust would only know the even sky. Dirt and haze get a copy of that sun each: same path, same forest shadows, seen by nothing else. The shaders learn where it stands"""
    import cockpit_anim; o, co, m = bpy.data.objects.get("DIRT_glass_wind"), bpy.data.objects.get("CABINSUN"), bpy.data.materials.get("ck_dirt")
    if not o or not co or not m: return False
    _sun_copy(co, "CABINSUN_DIRT", o, strength); act = co.animation_data.action if co.animation_data else None; F = [act.fcurve_ensure_for_datablock(co, "location", index=i) if hasattr(act, "fcurve_ensure_for_datablock") else act.fcurves.find("location", index=i) for i in range(3)] if act else None; f = np.arange(start, start + frames, 4.0); P = np.array([[c_.evaluate(q) for c_ in F] for q in f]) if F else np.repeat([co.location[:]], len(f), 0); D = P - (.25, .95, 1.0); D /= np.linalg.norm(D, axis=1)[:, None]; mats = [m]
    h = haze(o)
    if h: _sun_copy(co, "CABINSUN_HAZE", h, HAZE["sun"]); mats.append(h.data.materials[0])
    for m_ in mats:
        for i in range(3): cockpit_anim._curve(m_.node_tree, 'nodes["DIRT_SUN_%s"].outputs[0].default_value' % "XYZ"[i], 0, f, D[:, i])
    return True
HAZE = dict(sun=3.6, film=.0013, color=(1.0, .95, .86))
def haze(skin):
    """the thin film every windscreen carries: next to nothing in the shade, a pale veil when a patch of sun crosses it, strongest towards the sun, with the arcs of the wipers in it. Own object HAZE_glass_wind, from the first frame on; no shadow, not seen by mirrors or by the light in the cabin"""
    img = next((i for i in bpy.data.images if "wind_film" in i.name), None); old = bpy.data.objects.get("HAZE_glass_wind"); old and bpy.data.objects.remove(old)
    if not img: return None
    me = skin.data.copy(); me.name = "HAZE_glass_wind"; o = bpy.data.objects.new("HAZE_glass_wind", me); (skin.users_collection or [bpy.context.scene.collection])[0].objects.link(o); o.parent = skin.parent; o.matrix_parent_inverse = skin.matrix_parent_inverse.copy(); o.matrix_basis = skin.matrix_basis.copy()
    for v in me.vertices: v.co.z -= .0002
    for k in ("visible_diffuse", "visible_glossy", "visible_shadow", "visible_volume_scatter"): setattr(o, k, False)
    m = bpy.data.materials.get("ck_haze") or bpy.data.materials.new("ck_haze"); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); L = t.links.new; me.materials.clear(); me.materials.append(m)
    def n(kind, ins={}, nm="", **a):
        q = t.nodes.new("ShaderNode" + kind)
        if nm: q.name = q.label = nm
        for i, v in a.items(): setattr(q, i, v)
        for i, v in ins.items():
            if hasattr(v, "links"): L(v, q.inputs[i])
            else: q.inputs[i].default_value = (*v, 1.0) if isinstance(v, tuple) and q.inputs[i].type == "RGBA" and len(v) == 3 else v
        return q
    mt = lambda op, a, b=0.0: n("Math", {0: a, 1: b}, operation=op).outputs[0]
    def val(nm, v): q = n("Value", nm=nm); q.outputs[0].default_value = v; return q.outputs[0]
    ge = n("NewGeometry").outputs; cs = mt("ABSOLUTE", n("VectorMath", {0: ge["Incoming"], 1: ge["Normal"]}, operation="DOT_PRODUCT").outputs[1]); film = n("SeparateColor", {0: n("TexImage", {0: n("UVMap", uv_map="UVMap").outputs[0]}, image=img, extension="EXTEND").outputs[0]}).outputs[0]; S = n("CombineXYZ", {i: val("DIRT_SUN_" + "XYZ"[i], v) for i, v in enumerate((.62, .66, .42))}).outputs[0]; I = n("VectorTransform", {0: ge["Incoming"]}, vector_type="VECTOR", convert_from="WORLD", convert_to="OBJECT").outputs[0]; ct = mt("MULTIPLY", n("VectorMath", {0: I, 1: S}, operation="DOT_PRODUCT").outputs[1], -1.0); g_ = .45; ph = mt("ADD", .55, mt("MULTIPLY", 1.35, mt("POWER", mt("DIVIDE", (1 - g_) ** 2, mt("SUBTRACT", 1 + g_ * g_, mt("MULTIPLY", 2 * g_, ct))), 1.5)))
    f = mt("MINIMUM", mt("MULTIPLY", mt("MULTIPLY", mt("ADD", .45, mt("MULTIPLY", film, 1.3)), val("HAZE_FILM", HAZE["film"])), mt("DIVIDE", 1.0, mt("MAXIMUM", cs, .26))), .2); c = n("VectorMath", {0: HAZE["color"], "Scale": ph}, operation="SCALE").outputs[0]
    L(n("MixShader", {0: f, 1: n("BsdfTransparent").outputs[0], 2: n("BsdfTranslucent", {"Color": c}).outputs[0]}).outputs[0], n("OutputMaterial").inputs[0]); return o
def dirt_time(fps=25.0, start=1, frames=425):
    """DIRT_NOW runs with the film: value = film frame. Before the first hit the skin is not rendered at all, so frames 1-283 are as they were"""
    import cockpit_anim; o = bpy.data.objects.get("DIRT_glass_wind"); m = bpy.data.materials.get("ck_dirt"); q = m.node_tree.nodes.get("DIRT_NOW") if m and m.use_nodes else None
    if not o or not q: return False
    at = lambda f: start + (f - 1) * fps / 25.0; cockpit_anim._curve(m.node_tree, 'nodes["DIRT_NOW"].outputs[0].default_value', 0, np.array([at(1), at(frames)]), np.array([1.0, float(frames)])); first = min(DIRT_T[0], 279.0); cockpit_anim._curve(o, "hide_render", 0, np.array([at(1), math.floor(at(first))]), np.array([1.0, 0.0]), "CONSTANT"); return True
def frit(skin, width=(.052, .078, .085)):
    """black ceramic edge print with a fringe of dots: sides, top, bottom (metres). One-sided: a ray from inside does not see it, so the film's camera sees no change"""
    import bmesh; old = bpy.data.objects.get("FRIT_glass_wind"); old and bpy.data.objects.remove(old); bm = bmesh.new(); bm.from_mesh(skin.data); bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=5, use_grid_fill=True); rim = [(e.verts[0].co.copy(), e.verts[1].co.copy()) for e in bm.edges if e.is_boundary]; me = bpy.data.meshes.new("FRIT_glass_wind"); bm.to_mesh(me); bm.free(); A, B = (np.array([r[k][:2] for r in rim]) for k in (0, 1)); P = np.array([v.co[:2] for v in me.vertices]); D = np.full(len(P), 9.0); lo, hi = P[:, 1].min(), P[:, 1].max()
    for a, b in zip(A, B):
        ab = b - a; t = np.clip(((P - a) @ ab) / (ab @ ab + 1e-12), 0, 1); d = np.hypot(*(P - a - t[:, None] * ab).T); nx = abs(ab[1]) / (math.hypot(*ab) + 1e-9); mid = (a[1] + b[1]) / 2; w = width[0] * nx + (1 - nx) * (width[1] if mid < (lo + hi) / 2 else width[2]); D = np.minimum(D, d / w)
    at = me.attributes.new("rim", "FLOAT", "POINT"); at.data.foreach_set("value", D.astype(np.float32)); o = bpy.data.objects.new("FRIT_glass_wind", me); (skin.users_collection or [bpy.context.scene.collection])[0].objects.link(o); o.parent = skin.parent; o.matrix_parent_inverse = skin.matrix_parent_inverse.copy(); o.matrix_basis = skin.matrix_basis.copy()
    for v in me.vertices: v.co.z -= .00015
    for k in ("visible_diffuse", "visible_shadow", "visible_volume_scatter", "visible_transmission"): setattr(o, k, False)
    m = bpy.data.materials.get("ck_frit_print") or bpy.data.materials.new("ck_frit_print"); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); L = t.links.new; me.materials.clear(); me.materials.append(m)
    def n(kind, ins={}, **a):
        q = t.nodes.new("ShaderNode" + kind); [setattr(q, k, v) for k, v in a.items()]
        for k, v in ins.items(): L(v, q.inputs[k]) if hasattr(v, "links") else setattr(q.inputs[k], "default_value", v)
        return q
    mt = lambda op, a, b=0.0: n("Math", {0: a, 1: b}, operation=op).outputs[0]; r = n("Attribute", attribute_name="rim").outputs["Fac"]; xy = n("SeparateXYZ", {0: n("TexCoord").outputs["Object"]}).outputs; c = lambda s: mt("SUBTRACT", mt("FRACT", mt("DIVIDE", s, .0042)), .5); dd = mt("SQRT", mt("ADD", mt("POWER", mt("ABSOLUTE", c(xy[0])), 2.0), mt("POWER", mt("ABSOLUTE", c(xy[1])), 2.0))); size = n("MapRange", {"Value": r, "From Min": .70, "From Max": 1.0, "To Min": .72, "To Max": .0}).outputs[0]; dots = mt("MULTIPLY", mt("LESS_THAN", dd, size), mt("LESS_THAN", r, 1.0)); f = mt("MULTIPLY", dots, mt("SUBTRACT", 1.0, n("NewGeometry").outputs["Backfacing"]))
    L(n("MixShader", {0: f, 1: n("BsdfTransparent").outputs[0], 2: n("BsdfDiffuse", {"Color": (.004, .004, .0045, 1)}).outputs[0]}).outputs[0], n("OutputMaterial").inputs[0]); return len(me.vertices)
def water(amount=1.0):
    """spray on the outside of the windscreen, from the first frame: own object WATER_glass_wind, own cache. amount 0 = none, 1 = as tuned (cockpit_water.py)"""
    import cockpit_water; return cockpit_water.make(float(amount))
def _porsche(A, C, t):
    """hero-pixel box of the car in front at time t"""
    T = A["t"]; i = min(len(T) - 1, int(np.searchsorted(T, t))); y = A["ego_yaw"][i]; d = np.array([A["lead_x"][i] - A["ego_x"][i], A["lead_y"][i] - A["ego_y"][i]]); f, r = np.array([-math.sin(y), math.cos(y)]), np.array([math.cos(y), math.sin(y)]); Y = d @ f - 2.2; dz = A["lead_z"][i] - A["ego_z"][i] - math.tan(A["ego_grade"][i]) * Y; P = np.array([np.ravel(C.proj((d @ r + a, Y, b + dz)))[:2] for a in (-.95, .95) for b in (0, 1.29)]); return (*P.min(0), *P.max(0))
def animate(path, fps=25.0, start=1):
    import cockpit_cam as C, cockpit_anim
    g = bpy.data.objects.get("GLASS_WINDSCREEN")
    if not g: return
    for o in [o for o in bpy.data.objects if o.name.startswith("HIT_")]: bpy.data.objects.remove(o)
    d = os.path.dirname(os.path.abspath(path)); jl = lambda f: json.load(open(f"{d}/{f}")) if os.path.exists(f"{d}/{f}") else {}; ev, gh = jl("events.json"), jl("glass_hits.json"); hits = gh.get("hits", gh if isinstance(gh, list) else []); gl = Glass(g); col = g.users_collection[0]; rnd = random.Random(8); A = np.load(d + "/anim.npz") if os.path.exists(d + "/anim.npz") else None; n_ = dict(bug=0, dirt=0, off=0, thinned=0)
    if g.get("glass_version") != VERSION: refresh(gl, col)
    film(); mat = material(); stays = bool(dirt()) and dirt_time(fps, start)      # with the lasting dirt in the pane, clods, grit and grass are part of its maps
    def key(o, t, streak): f0 = start + t * fps; o["streak"] = float(streak); cockpit_anim._curve(o, '["age"]', 0, np.array([f0 - 1, f0, f0 + 600.0]), np.array([-1.0, 0.0, 600.0])); cockpit_anim._curve(o, "hide_render", 0, np.array([start - 1.0, math.ceil(f0) - 1.0]), np.array([1.0, 0.0]), "CONSTANT")
    for k, t in enumerate(ev.get("bug_hits", [])):
        x, y, sc, var = BUG_PX[k % len(BUG_PX)]; l, n = gl.px(x, y)
        if l: o = decal(gl, l, n, "bug", var, sc, f"HIT_bug{k:02d}", mat, col, flow(l, rnd), rnd.random() < .5, (5, 8)); key(o, t, rnd.uniform(6, 12)); o["opac"] = .95; n_["bug"] += 1
    for k, h in enumerate([] if stays else hits):
        t, x, y, size, kind = h[0], h[1], h[2], h[3], int(h[4]); l, n = gl.plan(x, y)
        if not l: n_["off"] += 1; continue
        var = rnd.randrange(8); lim = lambda v, a, b: min(max(v, a), b); sc = {0: lim(.80 + size / .034 * .95, .9, 1.75), 1: lim(size / .0034 * 1.05, .7, 1.7), 2: lim(size / .029 * 1.15, .85, 1.55), 3: 1.35}.get(kind, 1.0); op = {0: .95, 1: .95, 2: .90, 3: .95}.get(kind, .9)
        if A is not None:      # keep the car ahead readable: strikes in front of it are smaller and thinner
            b = _porsche(A, C, t); p = np.ravel(C.proj(tuple(l)))[:2]
            if b[0] - 12 < p[0] < b[2] + 12 and b[1] - 12 < p[1] < b[3] + 12 and kind != 1: sc *= .7; op *= .7; n_["thinned"] += 1
        o = decal(gl, l, n, kind if kind in (0, 1, 2, 3) else 1, var, sc, f"HIT_d{k:03d}", mat, col, flow(l, rnd, .12), rnd.random() < .5); key(o, t, {0: rnd.uniform(4, 8), 1: rnd.uniform(2, 5), 2: rnd.uniform(4, 8), 3: rnd.uniform(6, 9)}.get(kind, 5)); o["opac"] = op; n_["dirt"] += 1
    print("glass strikes:", n_, "| dirt that stays, from frame 284:", stays)
