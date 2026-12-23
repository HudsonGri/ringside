"""The scene light enough to turn around in on a normal graphics card. The film's plants are 13 billion strand points and its flying clods a billion faces (one redraw took 7 s on an RTX 4070 SUPER).
Every scattered plant becomes a light stand-in at the same place, size and colour (few elements, each enlarged so that they cover about as much), finer near the track, merged into plain meshes; clods and tufts are decimated. Cars, cabin, driver, road, rails stay as they are.
blender -b --factory-startup ringside.blend -P scripts/light_file.py -- out=X.blend [budget=2.4e6]"""
import bpy, sys, os, time, math, numpy as np
from collections import defaultdict
a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--") + 1:]); OUT = a["out"]; BUDGET = float(a.get("budget", 2.4e6)); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import vp_colors
sc = bpy.context.scene; rng = np.random.default_rng(7); T0 = time.time(); say = lambda *x: print("LF %5.1f" % (time.time() - T0), *x, flush=True)
# ---- where the car drives, where everything stands
ego = bpy.data.objects["EGO"]; path = []
for f in range(1, 426, 4): sc.frame_set(f); path.append(ego.matrix_world.translation[:2])
path = np.array(path); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]; q = np.arange(0, s[-1], 3.0); path = np.c_[np.interp(q, s, path[:, 0]), np.interp(q, s, path[:, 1])].astype(np.float32); sc.frame_set(290)
M = defaultdict(list)
for i in bpy.context.evaluated_depsgraph_get().object_instances:
    if i.is_instance and i.parent and i.parent.original.name.startswith("S_"): M[i.object.original.name].append([c for r in i.matrix_world for c in r])
M = {k: np.array(v, np.float32).reshape(-1, 4, 4) for k, v in M.items()}; say("plants and parts", sum(len(v) for v in M.values()), "of", len(M), "kinds, path", round(s[-1]), "m")
BAND = np.array([16., 34., 80., 190.]); CH = 7
def near(P):
    d, k = np.empty(len(P), np.float32), np.empty(len(P), np.int32)
    for j in range(0, len(P), 20000): e = ((P[j:j+20000, None] - path[None])**2).sum(-1); k[j:j+20000] = e.argmin(1); d[j:j+20000] = np.sqrt(e.min(1))
    return np.searchsorted(BAND, d), np.minimum(k*CH//len(path), CH - 1)
def kind(o):
    m = next((q.material.name for q in o.material_slots if q.material), "-")
    if o.type == "MESH" and m.startswith(("W_trunk", "W_bolt", "W_railpost", "W_stump", "W_galv", "W_concrete", "W_ledpanel", "W_reflector", "W_reflback", "W_signpost")): return "solid", m
    if o.type == "MESH": return "leaf", m
    return ("needle" if m in ("W_spruce", "W_larch") else "grass" if m in ("W_grassblade", "W_turfblade", "W_drygrass") else "twig"), m
def table(k, n, m=""):                                              # elements per plant in the five distance bands
    if m.startswith("W_litter") and n >= 200: return [9, 6, 4, 2, 1]
    if m == "W_bracken": return [8, 5, 3, 2, 1] if k == "leaf" else [3, 2, 0, 0, 0]
    if k == "needle": return [260, 110, 30, 0, 0]
    if k == "twig": return [300, 130, 46, 8, 5] if n >= 8000 else [90, 44, 20, 9, 5] if n >= 1200 else [min(n, 9), min(n, 5), 2, 0, 0]
    if k == "grass": return [10, 7, 4, 2, 1] if n >= 1000 else [6, 4, 3, 2, 1]
    if k == "leaf": return [340, 150, 56, 16, 6] if n >= 10000 else [120, 60, 26, 10, 4] if n >= 1000 else [12, 8, 5, 3, 1] if n >= 300 else [9, 6, 4, 2, 1]
    if m.startswith("W_bolt"): return [n, n, 0, 0, 0]
    return [150, 80, 36, 14, 8] if n > 400 else [n]*3 + [max(8, n//3)]*2
# ---- light stand-ins
def perp(u, r): v = np.cross(u, r); return v/np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
def pts(o):
    d = o.data; n = len(d.points); p = np.empty(n*3, np.float32); d.attributes["position"].data.foreach_get("vector", p); return p.reshape(-1, 3)[::7]
def conifer(o, lv):                                                 # tiers of drooping, jagged skirts, as wide as the real crown at that height
    T, S = [(13, 16), (10, 14), (8, 10), (5, 8), (4, 6)][lv]; p = pts(o); z0, z1 = np.quantile(p[:, 2], .01), p[:, 2].max(); V, F = [], []; ax = [np.interp(z0 + (z1 - z0)*q_, *np.array(sorted((z_, m_) for z_, m_ in ((z0 + (z1 - z0)*(j + .5)/6, np.median(p[np.abs(p[:, 2] - z0 - (z1 - z0)*(j + .5)/6) < (z1 - z0)/12 + .01][:, i] if (np.abs(p[:, 2] - z0 - (z1 - z0)*(j + .5)/6) < (z1 - z0)/12 + .01).any() else [0])) for j in range(6)))).T) for i in (0, 1) for q_ in np.linspace(0, 1, T)]; ax = np.array(ax).reshape(2, T)
    for t in range(T):
        lo, hi = z0 + (z1 - z0)*t/T, z0 + (z1 - z0)*(t + 1)/T; m = (p[:, 2] >= lo - .3*(hi - lo)) & (p[:, 2] < hi); r = np.hypot(p[m, 0] - ax[0, t], p[m, 1] - ax[1, t]) if m.any() else np.array([.3]); R = float(np.quantile(r, .90)); an = (np.arange(S) + rng.uniform(0, 1))*2*math.pi/S; j = np.where(np.arange(S) % 2, .70, 1.06)*rng.uniform(.88, 1.10, S); o_ = len(V)*0 + sum(len(q_) for q_ in V); top = min(z1 + .1, hi + .9*(hi - lo)); V.append(np.r_[[[ax[0, t], ax[1, t], top]], np.c_[ax[0, t] + R*j*np.cos(an), ax[1, t] + R*j*np.sin(an), lo - .16*R*np.where(np.arange(S) % 2, .2, 1.)]]); F.append(np.c_[np.full(S, o_), o_ + 1 + np.arange(S), o_ + 1 + (np.arange(S) + 1) % S])
    return np.concatenate(V).astype(np.float32), np.concatenate(F).astype(np.int32)
_g = (1 + 5**.5)/2; ICO_V = np.array([(-1, _g, 0), (1, _g, 0), (-1, -_g, 0), (1, -_g, 0), (0, -1, _g), (0, 1, _g), (0, -1, -_g), (0, 1, -_g), (_g, 0, -1), (_g, 0, 1), (-_g, 0, -1), (-_g, 0, 1)], np.float32)/math.sqrt(1 + _g*_g); ICO_F = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)], np.int32)
def crown(o, lv):                                                   # clumps of foliage where the real twigs are densest
    p = pts(o); k = 9 if lv == 3 else 5; c0 = np.median(p, 0); d = np.linalg.norm((p - c0)/(p.std(0) + .01), axis=1); q_ = p[d < np.quantile(d, .94)]; q_ = q_[rng.choice(len(q_), min(len(q_), 900), False)]; C = [q_[rng.integers(len(q_))]]
    for _ in range(k - 1): C.append(q_[np.argmax(np.min([((q_ - c_)**2).sum(1) for c_ in C], 0))])
    for _ in range(4): l = np.argmin([((q_ - c_)**2).sum(1) for c_ in C], 0); C = [q_[l == j].mean(0) if (l == j).any() else C[j] for j in range(k)]
    V = [C[j] + ICO_V*np.clip((q_[l == j].std(0) if (l == j).sum() > 4 else np.full(3, .8))*1.7, .6, 4.5)*rng.uniform(.74, 1.20, (12, 1)) for j in range(k)]; return np.concatenate(V).astype(np.float32), np.concatenate([ICO_F + 12*j for j in range(k)])
def strands(o, K, k, lv=0):
    d = o.data; n = len(d.points); p = np.empty(n*3, np.float32); d.attributes["position"].data.foreach_get("vector", p); p = p.reshape(-1, 3); of = np.empty(len(d.curves) + 1, np.int32); d.curve_offset_data.foreach_get("value", of); r = np.empty(n, np.float32); d.attributes["radius"].data.foreach_get("value", r)
    A, B = p[of[:-1]], p[of[1:] - 1]; L = np.linalg.norm(B - A, axis=1) + 1e-5; C = float((L*2*np.add.reduceat(r, of[:-1])/np.diff(of)).sum()); K = min(K, len(L)); w = np.where(L > 1.1, 0, L) if k == "needle" and (L <= 1.1).sum() > K else L.copy(); w = w/w.sum()      # stems and boughs are not needles
    if k == "twig" and K > 12: i1 = np.argsort(-L)[:int(.42*K)]; w2 = w.copy(); w2[i1] = 0; i = np.r_[i1, rng.choice(len(L), K - len(i1), False, w2/w2.sum())]
    else: i = rng.choice(len(L), K, False, w)
    A, B, L = A[i], B[i], L[i]; u = (B - A)/L[:, None]; r = rng.normal(size=(K, 3))
    if k == "twig": W = np.minimum(np.minimum(1.5*C/L.sum(), [.035, .05, .08, .12, .14][lv]*L), [.05, .09, .16, .3, .4][lv]); v = perp(u, r)*W[:, None]/2; c = A + (B - A)*.4
    elif k == "needle": sf = np.clip(math.sqrt(.60*C/float((.5*.50*L**2).sum())), 1, [1.9, 2.4, 3, 3, 3][lv]); c = (A + B)/2; A, B = c - u*L[:, None]*sf/2, c + u*L[:, None]*sf/2; v = perp(u, r)*(.50*L*sf)[:, None]/2
    else: sf = float(np.clip(math.sqrt(.55*C/float((.5*.45*L**2).sum())), 1, [2.6, 3.2, 4.5, 7, 9][lv])); g = (B - A)*np.array([sf, sf, min(sf, 1.5)], np.float32); B = A + g; c = A + g*.5; v = perp(g, np.array([[0, 0, 1.]]) + .5*r)*(.45*L*sf)[:, None]/2
    return np.stack([A, c + v, B, c - v], 1).reshape(-1, 3).astype(np.float32)
def leaves(o, K, lv=0):
    d = o.data; n = len(d.polygons); c, m, e = np.empty(n*3, np.float32), np.empty(n*3, np.float32), np.empty(n, np.float32); d.polygons.foreach_get("center", c); d.polygons.foreach_get("normal", m); d.polygons.foreach_get("area", e); c, m = c.reshape(-1, 3), m.reshape(-1, 3); K = min(K, n); i = rng.choice(n, K, False, e/e.sum()); h = np.sqrt(.70*e.sum()/K/1.3)*rng.uniform(.75, 1.25, K); h = np.minimum(h, ([.11, .15, .24, .45, .7] if o.dimensions[2] < 3 else [.16, .24, .40, .8, 1.2])[lv])[:, None]; c, m = c[i], m[i]; t = perp(m, rng.normal(size=(K, 3))); b = np.cross(m, t); return np.stack([c - t*h, c + b*h*.65, c + t*h, c - b*h*.65], 1).reshape(-1, 3).astype(np.float32)
TS = bpy.data.scenes.new("TMP")
def decimate(me, K):
    o = bpy.data.objects.new("tmp", me); TS.collection.objects.link(o); m = o.modifiers.new("d", "DECIMATE"); me.calc_loop_triangles(); m.ratio = min(1.0, K/max(1, len(me.loop_triangles)))
    with bpy.context.temp_override(scene=TS, view_layer=TS.view_layers[0]): dg = bpy.context.evaluated_depsgraph_get(); dg.update()
    r = bpy.data.meshes.new_from_object(o.evaluated_get(dg), depsgraph=dg); TS.collection.objects.unlink(o); bpy.data.objects.remove(o); return r
def tris(me): me.calc_loop_triangles(); v = np.empty(len(me.vertices)*3, np.float32); me.vertices.foreach_get("co", v); f = np.empty(len(me.loop_triangles)*3, np.int32); me.loop_triangles.foreach_get("vertices", f); return v.reshape(-1, 3), f.reshape(-1, 3)
# ---- how many, scaled to the budget (the nearest band is spared)
J = {}; tot = np.zeros(5)
for n, m in M.items():
    o = bpy.data.objects[n]; k, mt = kind(o); cnt = len(o.data.curves) if o.type == "CURVES" else len(o.data.polygons); b, ch = near(m[:, :2, 3]); t = table(k, cnt, mt); J[n] = (o, k, mt, cnt, b, ch, t); tot += np.bincount(b, minlength=5)*np.array(t)*(.5 if k == "solid" else 1)
say("elements wanted per band", (tot/1e3).round().tolist(), "thousand")
BK = defaultdict(list); tally = defaultdict(lambda: np.zeros(5))
for n, (o, k, mt, cnt, b, ch, t) in J.items(): tally[(k, mt)] += np.bincount(b, minlength=5)*np.array(t)
for q, v in sorted(tally.items(), key=lambda q: -q[1].sum())[:8]: say("  ", q, (v/1e3).round().tolist())
for n, (o, k, mt, cnt, b, ch, t) in J.items():
    for lv in range(5):
        sel = b == lv; K = t[lv]; parts = []
        if not sel.any(): continue
        if K:
            if k == "solid": parts.append((*tris(decimate(o.data, K) if cnt > K else o.data), "smooth"))
            else: parts.append((leaves(o, K, lv) if k == "leaf" else strands(o, K, k, lv), None, "quad"))
        if k == "needle": parts.append((*conifer(o, lv), "flat"))
        if k == "twig" and cnt >= 8000 and lv >= 3: parts.append((*crown(o, lv), "flat"))
        nb = n.rsplit("_", 1); leafy = f"{nb[0]}_leaves_{nb[-1]}" in M
        mm = M[n][sel]; cc = ch[sel]; base = {c: rng.uniform(.74, 1.26, (int((cc == c).sum()), 1)) for c in np.unique(cc)}
        for v, f, how in parts:
            for c in base:
                x = mm[cc == c]; p = (np.einsum("nij,vj->nvi", x[:, :3, :3], v) + x[:, None, :3, 3]).astype(np.float32); e = (np.repeat(rng.uniform(.80, 1.22, (len(x), len(v)//4)), 4, 1) if f is None else rng.uniform(.84, 1.16, (len(x), len(v))) if how == "flat" else np.ones((len(x), len(v))))*base[c]
                mi = None if how == "smooth" else rng.integers(0, 3, (len(x), len(v)//4), np.int32).ravel() if f is None else np.repeat(rng.integers(0, 3, len(x), np.int32), len(f))
                BK[("W_copperleaf" if how == "flat" and k == "twig" and leafy else mt, how, int(c))].append((p.reshape(-1, 3), None if f is None else (f[None] + (np.arange(len(x))*len(v))[:, None, None]).reshape(-1, 3), np.clip(e*80, 1, 127).astype(np.int8).ravel(), mi))
say("stand-ins placed")
# ---- plain, quick materials in the plants' own colours
SHADES = {"cool": ((1, 1, 1), (1.20, 1.10, .80), (.74, .82, .95)), "warm": ((1, 1, 1), (1.26, 1.24, 1.0), (.66, .58, .64))}; bpy.data.materials["W_beech"].diffuse_color = (.335, .230, .135, 1)
def material(nm, k=0):
    m = bpy.data.materials[nm]; col = None; sh = SHADES["cool" if nm.startswith(("W_spruce", "W_ivy", "W_grass", "W_turf", "W_bramble", "W_broom")) else "warm"][k]
    for q in m.node_tree.nodes:
        s_ = (q.inputs.get("Base Color") or q.inputs.get("Color")) if q.type in ("BSDF_PRINCIPLED", "BSDF_DIFFUSE", "BSDF_TRANSLUCENT") else None; col = col or (vp_colors.find(s_) if s_ else None)
    r = bpy.data.materials.new(f"LIGHT_{nm[2:]}_{k + 1}"); r.diffuse_color = [min(1, m.diffuse_color[j]*sh[j]) for j in range(3)] + [1]; r.roughness = .8; t = r.node_tree; t.nodes.clear(); N, L = t.nodes.new, t.links.new; at = N("ShaderNodeAttribute"); at.attribute_name = "var"; sc_ = N("ShaderNodeVectorMath"); sc_.operation = "SCALE"; sc_.inputs[0].default_value = [float(x)*sh[j] for j, x in enumerate((col or m.diffuse_color)[:3])]; mu = N("ShaderNodeMath"); mu.operation = "DIVIDE"; mu.inputs[1].default_value = 80; L(at.outputs["Fac"], mu.inputs[0]); L(mu.outputs[0], sc_.inputs["Scale"]); p = N("ShaderNodeBsdfPrincipled"); L(sc_.outputs[0], p.inputs["Base Color"]); p.inputs["Roughness"].default_value = .72; p.inputs["Specular IOR Level"].default_value = .25; o = N("ShaderNodeOutputMaterial")
    if nm.startswith(("W_trunk", "W_bolt", "W_rail", "W_stump", "W_galv", "W_beech", "W_slope", "W_open", "W_pale", "W_shrub", "W_cane")): L(p.outputs[0], o.inputs[0])
    else: tr = N("ShaderNodeBsdfTranslucent"); L(sc_.outputs[0], tr.inputs[0]); mx = N("ShaderNodeMixShader"); mx.inputs[0].default_value = .30; L(p.outputs[0], mx.inputs[1]); L(tr.outputs[0], mx.inputs[2]); L(mx.outputs[0], o.inputs[0])
    return r
MT = {}
def mats(mt, how):
    for k in range(1 if how == "smooth" else 3): MT.setdefault((mt, k), None) or MT.__setitem__((mt, k), material(mt, k))
    return [MT[(mt, k)] for k in range(1 if how == "smooth" else 3)]
PL = bpy.data.collections.new("PLANTS light"); bpy.data.collections["WORLD"].children.link(PL); nf = nv = 0
for (mt, how, c), L in sorted(BK.items()):
    tri = how != "quad"
    of = np.r_[0, np.cumsum([len(q[0]) for q in L])]; V = np.concatenate([q[0] for q in L]); F = np.concatenate([q[1] + o_ for q, o_ in zip(L, of)]) if tri else np.arange(len(V), dtype=np.int32).reshape(-1, 4); me = bpy.data.meshes.new(f"plants {mt[2:]} {how} {c + 1}"); me.vertices.add(len(V)); me.vertices.foreach_set("co", V.ravel()); me.loops.add(F.size); me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel()); me.polygons.add(len(F)); me.polygons.foreach_set("loop_start", np.arange(0, F.size, F.shape[1], dtype=np.int32)); me.update(calc_edges=True); at = me.attributes.new("var", "INT8", "POINT"); at.data.foreach_set("value", np.concatenate([q[2] for q in L])); [me.materials.append(q) for q in mats(mt, how)]
    if how != "smooth": me.polygons.foreach_set("material_index", np.concatenate([q[3] for q in L]).astype(np.int32))
    if how != "smooth": me.shade_flat()
    ob = bpy.data.objects.new(me.name, me); PL.objects.link(ob); ob.hide_select = True; nf += len(F); nv += len(V)
say("plants:", len(BK), "meshes", round(nf/1e6, 2), "M faces", round(nv/1e6, 2), "M vertices")
# ---- the flying earth
for cn, K in (("FX_LIB_0", 170), ("FX_LIB_1", 14), ("FX_LIB_3", 520)):
    for o in bpy.data.collections[cn].objects: o.data = decimate(o.data, K)
import bmesh
o = bpy.data.objects["FX_1"]; z = np.empty(len(o.data.vertices), np.float32); o.data.attributes["size"].data.foreach_get("value", z); lim = np.quantile(z, .62); bm = bmesh.new(); bm.from_mesh(o.data); ly = bm.verts.layers.float["size"]; bmesh.ops.delete(bm, geom=[v for v in bm.verts if v[ly] < lim], context="VERTS"); bm.to_mesh(o.data); bm.free(); say("crumbs", len(z), "->", len(o.data.vertices))
# ---- the heavy originals go
bpy.data.scenes.remove(TS); W = bpy.data.collections["WORLD"]
for o in [o for o in bpy.data.objects if o.name.startswith("S_")]: bpy.data.objects.remove(o)
def drop(c):
    for q in list(c.children): drop(q)
    for o in list(c.objects): c.objects.unlink(o)
lib = bpy.data.collections.get("W_LIB")
if lib:
    um = bpy.data.user_map(subset=list(lib.children)); used = {c.name for c, u in um.items() if any(isinstance(x, (bpy.types.Object, bpy.types.NodeTree)) for x in u)}; print("LF still used from the library:", sorted(used), {c.name: [x.name for x in u if isinstance(x, (bpy.types.Object, bpy.types.NodeTree))][:3] for c, u in um.items() if c.name in used})
    for q in list(lib.children):
        if q.name not in used: drop(q); bpy.data.collections.remove(q)
for _ in range(4): bpy.data.orphans_purge(do_recursive=True)
# ---- Solid view shows the real paint: one picture per material is the active one, everything else keeps its plain colour
LV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "light_view"); UV = np.load(LV + "/uv.npz"); IM = {}
for n in ("ego", "lead", "nose"): IM[n] = bpy.data.images.load(f"{LV}/view_{n}.jpg"); IM[n].pack()
r_ = bpy.data.images.load(LV + "/road_view.1001.jpg"); r_.source = "TILED"; [r_.tiles.new(t_) for t_ in range(1002, 1011) if not any(q.number == t_ for q in r_.tiles)]; r_.filepath = LV + "/road_view.<UDIM>.jpg"; r_.reload(); r_.pack(); IM["road"] = r_; say("road picture", r_.source, len(r_.tiles), "packed", len(r_.packed_files))
for o in bpy.data.objects:
    if o.type == "MESH" and o.name in UV.files and len(UV[o.name]) == 2*len(o.data.loops): l_ = o.data.uv_layers.get("VIEW") or o.data.uv_layers.new(name="VIEW"); l_.data.foreach_set("uv", UV[o.name]); o.data.uv_layers.active = l_
own = {}
for o in bpy.data.objects:
    if o.type == "MESH" and o.name in UV.files:
        for s_ in o.material_slots:
            if s_.material: own[s_.material.name] = "nose" if any(q.material and q.material.name == "RL_NOSE" for q in o.material_slots) else "ego"
own.update({"R2_PAINT": "lead", "RL_NOSE": "nose", "W_asphalt": "road"}); PIC = {"DRV_Suit": "suit_r5_color", "DRV_Glove": "_color", "DRV_Epaulette": "_color", "HP77_PAINT": "hp77_base", "ck_scr_": "seq_", "ck_ext_red": "ck_ext_label", "W_sign_": "signs_"}; sp_ = {}
for m in bpy.data.materials:
    if not m.node_tree or m.name.startswith("LIGHT_"): continue
    T = [n for n in m.node_tree.nodes if n.type == "TEX_IMAGE"]; w_ = next((v for k_, v in PIC.items() if m.name.startswith(k_)), None); h_ = next((n for n in T if w_ and n.image and w_ in n.image.name and n.image.name != "seq_gopro_feed" or w_ == "seq_" and n.image and n.image.name == "seq_gopro_feed"), None) if w_ else None
    if m.name in own: h_ = m.node_tree.nodes.new("ShaderNodeTexImage"); h_.image = IM[own[m.name]]; h_.name = h_.label = "Picture for the Solid view"
    elif not h_ and T: h_ = m.node_tree.nodes.new("ShaderNodeTexImage"); h_.name = h_.label = "Solid view: plain colour"
    if h_: m.node_tree.nodes.active = h_; sp_[m.name] = h_.image.name if h_.image else "-"
say("pictures in Solid view", {k_: v for k_, v in sp_.items() if v != "-" and not k_.startswith("W_sign")})
# ---- settings for moving around
sc.render.use_simplify = True; sc.render.simplify_subdivision = 6; sc.cycles.texture_limit = "2048"; sc.cycles.texture_limit_render = "4096"; sc.cycles.preview_samples = 64; sc.render.preview_pixel_size = "AUTO"; sc.cycles.use_preview_denoising = True; sc.frame_set(290)
for s_ in bpy.data.screens:
    for ar in s_.areas:
        if ar.type == "VIEW_3D": ar.spaces.active.overlay.show_stats = False; ar.spaces.active.shading.color_type = "TEXTURE"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import release_note; release_note.apply("light")
bpy.ops.wm.save_as_mainfile(filepath=OUT, compress=True, relative_remap=False); say("SAVED", OUT, os.path.getsize(OUT)//10**6, "MB")
