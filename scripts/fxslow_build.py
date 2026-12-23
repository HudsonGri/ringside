"""Slow-motion dirt behind the Porsche's right rear wheel as one collection, FXSLOW. blender -b --factory-startup -P fxslow_build.py -- [vol=1] -> out/fx_slow.blend, out/fxs_cache/*.pc2, out/fxs_dust/*.vdb
Time: one step = 1/8 film frame. Step 0 = film frame 279.0, step 104 = 292.0. Everything reads the scene time with its sub-frame, so scene.frame_set(int(f), subframe=f-int(f)) is all that is needed.
Every solid piece is three points in a PC2 cache (centre, centre + x axis, centre + y axis), linear between the steps; geometry nodes make the instance from them."""
import json
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix

R = os.path.expanduser("~/ring")
a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--") + 1:] if "=" in q) if "--" in sys.argv else {}
F0, PER = 279, 8
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
Z, M, P = np.load(R + "/tmp/fxs_flight.npz"), np.load(R + "/tmp/fxs_models.npz"), np.load(R + "/tmp/fxs_pose.npz")
col, lib = bpy.data.collections.new("FXSLOW"), bpy.data.collections.new("FXSLOW_LIB")
sc.collection.children.link(col)                                # the library is used by the node group only and stands in no scene


class NT:
    def __init__(s, name):
        s.m = bpy.data.materials.new(name)
        s.m.use_nodes = True
        s.t = s.m.node_tree
        s.t.nodes.clear()
        s.out = s.t.nodes.new("ShaderNodeOutputMaterial")

    def n(s, ty, **k):
        o = s.t.nodes.new(ty)
        for q, v in k.items():
            setattr(o, q, v)
        return o

    def put(s, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            s.t.links.new(v, sock)
        elif isinstance(v, tuple) and len(v) == 3 and sock.type == "RGBA":
            sock.default_value = (*v, 1)
        else:
            sock.default_value = v

    def math(s, op, x, y=None, z=None, clamp=False):
        o = s.n("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, v in enumerate((x, y, z)):
            if v is not None:
                s.put(o.inputs[i], v)
        return o.outputs[0]

    def ss(s, x, lo, hi, to0=0.0, to1=1.0):
        o = s.n("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        for i, v in enumerate((x, lo, hi, to0, to1)):
            s.put(o.inputs[i], v)
        return o.outputs[0]

    def mix(s, f, x, y):
        o = s.n("ShaderNodeMix", data_type="RGBA")
        s.put(o.inputs[0], f), s.put(o.inputs[6], x), s.put(o.inputs[7], y)
        return o.outputs[2]

    def noise(s, v, scale, detail=3.0, rough=.55):
        o = s.n("ShaderNodeTexNoise")
        s.put(o.inputs["Vector"], v)
        o.inputs["Scale"].default_value, o.inputs["Detail"].default_value, o.inputs["Roughness"].default_value = scale, detail, rough
        return o.outputs[0]

    def cells(s, v, scale, feature="F1"):
        o = s.n("ShaderNodeTexVoronoi", feature=feature)
        s.put(o.inputs["Vector"], v)
        o.inputs["Scale"].default_value = scale
        return o

    def attr(s, name, kind="GEOMETRY"):
        return s.n("ShaderNodeAttribute", attribute_name=name, attribute_type=kind).outputs["Fac"]

    def bump(s, h, dist, strength=1.0, under=None):
        o = s.n("ShaderNodeBump")
        o.inputs["Strength"].default_value, o.inputs["Distance"].default_value = strength, dist
        s.put(o.inputs["Height"], h)
        if under is not None:
            s.put(o.inputs["Normal"], under)
        return o.outputs[0]

    def bsdf(s, **k):
        b = s.n("ShaderNodeBsdfPrincipled")
        for q, v in k.items():
            s.put(b.inputs[q.replace("_", " ")], v)
        return b.outputs[0]


def m_soil():
    """damp loam: dark, crumbly, a film of water on the fresh faces, now and then a grit or a pale fibre"""
    t = NT("FXS_SOIL")
    v, fresh, rnd = t.n("ShaderNodeTexCoord").outputs["Object"], t.attr("fresh"), t.attr("rnd")
    inst = t.n("ShaderNodeObjectInfo").outputs["Random"]
    big, mid, fine = t.noise(v, 45, 4), t.noise(v, 260, 4, .6), t.noise(v, 1500, 3, .6)
    c = t.mix(t.ss(big, .35, .68), (.046, .029, .0175), (.112, .071, .043))
    c = t.mix(t.ss(mid, .52, .74, 0, .75), c, (.195, .130, .082))
    c = t.mix(t.math("MULTIPLY", t.ss(fine, .40, .60, 0, 1), .30), c, (.026, .0165, .0105))
    c = t.mix(t.math("MULTIPLY", fresh, .50), c, (.050, .029, .0165))
    c = t.mix(t.math("MULTIPLY", t.ss(inst, 0, 1), .38), c, (.150, .108, .072))
    g = t.cells(v, 330)
    pick = t.n("ShaderNodeSeparateColor")
    t.put(pick.inputs[0], g.outputs["Color"])
    grit = t.math("MULTIPLY", t.math("GREATER_THAN", pick.outputs[0], .955), t.ss(g.outputs["Distance"], .42, .30))
    c = t.mix(grit, c, t.mix(pick.outputs[1], (.20, .165, .12), (.085, .072, .060)))
    wet = t.math("MAXIMUM", t.math("MULTIPLY", fresh, t.ss(big, .30, .55, .35, 1)), t.ss(t.noise(v, 95, 3), .56, .66, 0, .85))
    r = t.math("ADD", t.math("MULTIPLY", wet, -.40), t.math("ADD", .84, t.math("MULTIPLY", t.math("SUBTRACT", mid, .5), .35)), clamp=True)
    n = t.bump(t.math("ADD", fine, t.math("MULTIPLY", mid, 1.6)), .00045, .8, t.bump(big, .0016, .5))
    n = t.bump(grit, .0005, .9, n)
    b = t.bsdf(Base_Color=c, Roughness=r, Specular_IOR_Level=.5, Normal=n, Coat_Weight=t.math("MULTIPLY", wet, .16), Coat_Roughness=.24, Coat_IOR=1.33)
    t.t.links.new(b, t.out.inputs[0])
    return t.m


def m_blade():
    t = NT("FXS_BLADE")
    v, u, rnd = t.n("ShaderNodeTexCoord").outputs["Object"], t.attr("fresh"), t.attr("rnd")
    green = t.mix(rnd, (.050, .108, .016), (.120, .185, .034))
    green = t.mix(t.ss(u, .72, 1.0, 0, .6), green, (.26, .23, .075))
    green = t.mix(t.ss(u, .22, .0), green, (.42, .44, .25))      # pale foot of the blade
    straw = t.mix(t.noise(v, 160, 2), (.34, .245, .115), (.20, .135, .062))
    c = t.mix(t.ss(rnd, .06, .12), straw, green)
    dirt = t.ss(t.noise(v, 120, 4, .65), .50, .64, 0, .85)
    c = t.mix(dirt, c, (.030, .019, .011))
    w = t.n("ShaderNodeTexWave", wave_type="BANDS", bands_direction="X")
    t.put(w.inputs["Vector"], v)
    w.inputs["Scale"].default_value, w.inputs["Distortion"].default_value = 900, 1.0
    b = t.bsdf(Base_Color=c, Roughness=t.math("ADD", .30, t.math("MULTIPLY", dirt, .45)), Specular_IOR_Level=.5, Normal=t.bump(w.outputs[1], .00012, .5))
    tr = t.n("ShaderNodeBsdfTranslucent")
    t.put(tr.inputs[0], t.mix(.35, c, (.20, .30, .03)))
    mx = t.n("ShaderNodeMixShader")
    t.put(mx.inputs[0], t.math("MULTIPLY", t.math("SUBTRACT", 1.0, dirt), .38))
    t.t.links.new(b, mx.inputs[1]), t.t.links.new(tr.outputs[0], mx.inputs[2]), t.t.links.new(mx.outputs[0], t.out.inputs[0])
    return t.m


def m_root():
    t = NT("FXS_ROOT")
    v = t.n("ShaderNodeTexCoord").outputs["Object"]
    c = t.mix(t.attr("rnd"), (.42, .33, .215), (.22, .15, .085))
    c = t.mix(t.ss(t.noise(v, 210, 3), .50, .62, 0, .8), c, (.040, .025, .015))
    t.t.links.new(t.bsdf(Base_Color=c, Roughness=.55, Specular_IOR_Level=.4), t.out.inputs[0])
    return t.m


def m_water():
    t = NT("FXS_WATER")
    b = t.bsdf(Base_Color=(.96, .925, .87), Roughness=.0, IOR=1.333, Transmission_Weight=1.0)
    tr = t.n("ShaderNodeBsdfTransparent")
    t.put(tr.inputs[0], (.86, .83, .78))
    lp, mx = t.n("ShaderNodeLightPath"), t.n("ShaderNodeMixShader")
    t.t.links.new(lp.outputs["Is Shadow Ray"], mx.inputs[0]), t.t.links.new(b, mx.inputs[1]), t.t.links.new(tr.outputs[0], mx.inputs[2]), t.t.links.new(mx.outputs[0], t.out.inputs[0])
    return t.m


def m_dust(scale):
    """fine wet earth: thick knots dark brown, thin veils pale; detail below the grid drifts with the flow"""
    t = NT("FXS_DUST")
    xyz = t.n("ShaderNodeSeparateXYZ")
    t.put(xyz.inputs[0], t.n("ShaderNodeTexCoord").outputs["Object"])
    cb = t.n("ShaderNodeCombineXYZ")
    t.put(cb.inputs[0], xyz.outputs[0]), t.put(cb.inputs[1], t.math("ADD", xyz.outputs[1], t.attr("flow", "OBJECT"))), t.put(cb.inputs[2], t.math("SUBTRACT", xyz.outputs[2], t.math("MULTIPLY", t.attr("flow", "OBJECT"), .22)))
    d = t.n("ShaderNodeVolumeInfo").outputs["Density"]
    q = t.n("ShaderNodeTexNoise")
    t.put(q.inputs["Vector"], cb.outputs[0])
    q.inputs["Scale"].default_value, q.inputs["Detail"].default_value, q.inputs["Roughness"].default_value, q.inputs["Distortion"].default_value = 17, 3, .62, .0
    k = t.math("SUBTRACT", d, t.math("MULTIPLY", t.math("SUBTRACT", 1.0, q.outputs[0]), t.ss(d, .0, .55, .30, .16)), clamp=True)      # the noise eats the thin edges
    pv = t.n("ShaderNodeVolumePrincipled")
    t.put(pv.inputs["Color"], t.mix(t.ss(d, .02, .55), (.97, .86, .71), (.84, .665, .48)))
    t.put(pv.inputs["Density"], t.math("MULTIPLY", t.math("POWER", k, 1.25), scale))
    pv.inputs["Anisotropy"].default_value = .38
    t.t.links.new(pv.outputs[0], t.out.inputs["Volume"])
    return t.m


earthy, water = [m_soil(), m_blade(), m_root()], [m_water()]
names = [str(n) for n in M["names"]]
for i, n in enumerate(names):
    V, F, m = M[n + "|V"], M[n + "|F"], M[n + "|m"]
    me = bpy.data.meshes.new(f"FXSM_{i:03d}_{n}")
    me.vertices.add(len(V)), me.vertices.foreach_set("co", V.ravel())
    me.loops.add(F.size), me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel())
    me.polygons.add(len(F)), me.polygons.foreach_set("loop_start", np.arange(len(F), dtype=np.int32) * 3)
    for q in (water if n.startswith(("bead", "thread")) else earthy):
        me.materials.append(q)
    me.polygons.foreach_set("material_index", m.astype(np.int32)), me.polygons.foreach_set("use_smooth", np.ones(len(F), bool))
    me.update(calc_edges=True)
    for k in ("fresh", "rnd"):
        me.attributes.new(k, "FLOAT", "POINT").data.foreach_set("value", np.asarray(M[n + "|" + k], np.float32))
    lib.objects.link(bpy.data.objects.new(me.name, me))           # children are picked in the order of their names


def fly(rot):
    g = bpy.data.node_groups.new("FXS_FLY" + ("" if rot else "_BEADS"), "GeometryNodeTree")
    for d in ("INPUT", "OUTPUT"):
        g.interface.new_socket("Geometry", in_out=d, socket_type="NodeSocketGeometry")
    N, K = g.nodes.new, g.links.new
    gi, go = N("NodeGroupInput"), N("NodeGroupOutput")
    on = lambda S, nm: next(o for o in S if o.enabled and o.name == nm)

    def at(n, ty):
        o = N("GeometryNodeInputNamedAttribute")
        o.data_type = ty
        o.inputs["Name"].default_value = n
        return on(o.outputs, "Attribute")

    def m(op, *v):
        o = N("ShaderNodeMath")
        o.operation = op
        for i, q in enumerate(v):
            if isinstance(q, (int, float)):
                o.inputs[i].default_value = q
            else:
                K(q, o.inputs[i])
        return o.outputs[0]

    idx, pos = N("GeometryNodeInputIndex").outputs[0], N("GeometryNodeInputPosition").outputs[0]
    now = m("ROUND", m("MULTIPLY", m("SUBTRACT", N("GeometryNodeInputSceneTime").outputs["Frame"], float(F0)), float(PER)))      # rounded: the number of pieces does not change inside a shutter
    sel = m("MULTIPLY", m("GREATER_THAN", now, m("SUBTRACT", at("on", "FLOAT"), .5)), m("LESS_THAN", now, m("ADD", at("off", "FLOAT"), .5)))
    geo = gi.outputs[0]
    if rot:
        def tip(k):
            e = N("GeometryNodeFieldAtIndex")
            e.data_type, e.domain = "FLOAT_VECTOR", "POINT"
            K(m("ADD", idx, float(k)), on(e.inputs, "Index")), K(pos, on(e.inputs, "Value"))
            s = N("ShaderNodeVectorMath")
            s.operation = "SUBTRACT"
            K(on(e.outputs, "Value"), s.inputs[0]), K(pos, s.inputs[1])
            return s.outputs[0]
        x = N("FunctionNodeAxesToRotation")
        x.primary_axis, x.secondary_axis = "X", "Y"
        K(tip(1), x.inputs[0]), K(tip(2), x.inputs[1])
        st = N("GeometryNodeStoreNamedAttribute")
        st.data_type, st.domain = "QUATERNION", "POINT"
        st.inputs["Name"].default_value = "rt"
        K(geo, st.inputs["Geometry"]), K(x.outputs[0], on(st.inputs, "Value"))
        geo = st.outputs[0]
        sel = m("MULTIPLY", sel, m("LESS_THAN", m("MODULO", idx, 3.0), .5))
    mp = N("GeometryNodeMeshToPoints")
    K(geo, mp.inputs["Mesh"]), K(sel, mp.inputs["Selection"])
    ci = N("GeometryNodeCollectionInfo")
    ci.inputs["Collection"].default_value, ci.inputs["Separate Children"].default_value, ci.inputs["Reset Children"].default_value = lib, True, True
    ip = N("GeometryNodeInstanceOnPoints")
    K(mp.outputs[0], ip.inputs["Points"]), K(ci.outputs[0], ip.inputs["Instance"])
    ip.inputs["Pick Instance"].default_value = True
    K(at("model", "INT"), ip.inputs["Instance Index"]), K(at("scale", "FLOAT"), ip.inputs["Scale"])
    if rot:
        K(at("rt", "QUATERNION"), ip.inputs["Rotation"])
    K(ip.outputs[0], go.inputs[0])
    return g


G = {True: fly(True), False: fly(False)}
os.makedirs(R + "/out/fxs_cache", exist_ok=True)
steps, AL = Z["steps"], Z["alive"]
T = len(steps)
first, last = AL.argmax(0) + steps[0], steps[-1] - AL[::-1].argmax(0)
rows = np.arange(AL.shape[1])
for c, n in enumerate(("slab", "clod", "crumb", "grass", "bead", "thread")):
    i = np.where(Z["cls"] == c)[0]
    X = Z["P"][:, i].copy()
    k0, k1 = (first[i] - steps[0]).clip(0, T - 1), (last[i] - steps[0]).clip(0, T - 1)
    v0 = X[np.minimum(k0 + 1, T - 1), np.arange(len(i))] - X[k0, np.arange(len(i))]
    v1 = X[k1, np.arange(len(i))] - X[np.maximum(k1 - 1, 0), np.arange(len(i))]
    for t in range(T):                                          # before birth and after death the piece goes on straight: the shutter looks half a step over the edge
        q = t < k0
        X[t, q] = X[k0[q], np.where(q)[0]] - v0[q] * (k0[q] - t)[:, None].clip(0, 2)
        q = t > k1
        X[t, q] = X[k1[q], np.where(q)[0]] + v1[q] * (t - k1[q])[:, None].clip(0, 2)
    rot = n != "bead"
    if rot:
        q = Z["Q"][:, i].astype(np.float32)
        for t in range(T):
            b, e = t < k0, t > k1
            q[t, b], q[t, e] = q[k0[b], np.where(b)[0]], q[k1[e], np.where(e)[0]]
        x, y, z, w = np.moveaxis(q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-9), -1, 0)
        ax = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)], -1)
        ay = np.stack([2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)], -1)
        X = np.stack([X, X + .1 * ax, X + .1 * ay], 2).reshape(T, -1, 3)
    path = f"{R}/out/fxs_cache/FXS_{n}.pc2"
    with open(path, "wb") as f:
        f.write(b"POINTCACHE2\0" + np.array([1, X.shape[1]], "<i4").tobytes() + np.array([0, 1], "<f4").tobytes() + np.array([T], "<i4").tobytes())
        f.write(X.astype("<f4").tobytes())
    me = bpy.data.meshes.new("FXS_" + n)
    me.vertices.add(X.shape[1]), me.vertices.foreach_set("co", X[1].astype(np.float32).ravel())
    r = 3 if rot else 1
    for k, v, ty in (("on", first[i], "FLOAT"), ("off", last[i], "FLOAT"), ("scale", Z["scale"][i], "FLOAT"), ("model", Z["model"][i], "INT")):
        me.attributes.new(k, ty, "POINT").data.foreach_set("value", np.repeat(v, r).astype(np.int32 if ty == "INT" else np.float32))
    o = bpy.data.objects.new("FXS_" + n, me)
    o.location = Z["O"]
    col.objects.link(o)
    mc = o.modifiers.new("cache", "MESH_CACHE")
    mc.cache_format, mc.filepath, mc.interpolation, mc.time_mode, mc.play_mode = "PC2", path, "LINEAR", "FRAME", "SCENE"
    mc.frame_scale, mc.frame_start = float(PER), float(PER * F0 + steps[0])
    o.modifiers.new("fly", "NODES").node_group = G[rot]
    print("FXS", n, len(i), "alive at step 50:", int(AL[51, i].sum()), "MB", round(os.path.getsize(path) / 1e6), flush=True)
if a.get("vol", "1") == "1" and os.path.exists(R + "/out/fxs_dust/meta.json"):
    j = json.load(open(R + "/out/fxs_dust/meta.json"))           # written by fxslow_vdb.py
    dm = m_dust(float(a.get("dens", 42)))
    size = 0
    for s in range(j["steps"]):
        path = f"{R}/out/fxs_dust/d_{s:03d}.vdb"
        size += os.path.getsize(path)
        v = bpy.data.volumes.new(f"FXS_DUST_{s:03d}")
        v.filepath = path
        v.materials.append(dm)
        v.render.space, v.render.step_size = "WORLD", .036
        o = bpy.data.objects.new(v.name, v)
        o.matrix_world = Matrix(P["root"][80 + s].tolist()) @ Matrix.Translation(j["lo"])
        o["flow"] = 14.0 * s / 200
        col.objects.link(o)
        for d in ("hide_render", "hide_viewport"):              # one volume per step
            for f, h in ((F0 - 50, True), (F0 + (s - .5) / PER, False), (F0 + (s + .5) / PER, True)):
                if s == 0 and f == F0 + (s - .5) / PER:
                    f = F0 - 1
                if s == j["steps"] - 1 and h and f > F0:
                    f = F0 + s / PER + 1
                setattr(o, d, h)
                o.keyframe_insert(d, frame=f)
        cur = [c for l in o.animation_data.action.layers for st in l.strips for b in st.channelbags for c in b.fcurves]
        for c in cur:
            for k in c.keyframe_points:
                k.interpolation = "CONSTANT"
    print("FXS dust", j["steps"], "volumes, MB", round(size / 1e6))
bpy.ops.wm.save_as_mainfile(filepath=R + "/out/fx_slow.blend", compress=False)
print("FXS SAVED", round(os.path.getsize(R + "/out/fx_slow.blend") / 1e6), "MB")
