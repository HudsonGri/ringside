"""New clods, crumbs and turf pieces for the film's flying dirt, for pictures from half a metre away (reel S2, S9).
blender -b scenes/E10.blend -P scripts/fx_lib_reel.py -- save=scenes/E11.blend [lib=out/fx_lib_reel.npz]
Replaces what stands in FX_LIB_0 (clods), FX_LIB_1 (crumbs) and FX_LIB_3 (tufts) and sets the largest index in FX_GN_0, _1, _3. Points, sizes, flight and numbers of the pieces stay as they are.
The shapes come from fx_lib_make.py; after saving everything is inside the .blend."""
import os
import sys

import bpy
import numpy as np

R = os.path.expanduser("~/ring")
a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--") + 1:] if "=" in q) if "--" in sys.argv else {}


class NT:
    def __init__(s, name):
        old = bpy.data.materials.get(name)
        if old:
            bpy.data.materials.remove(old)
        s.m = bpy.data.materials.new(name)
        s.m.use_nodes = True
        s.m.cycles.emission_sampling = "NONE"                   # the clay wave gives every material a glow; without this Cycles lists every triangle of every clod as a lamp (30 s per picture)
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

    def math(s, op, x, y=None, clamp=False):
        o = s.n("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, v in enumerate((x, y)):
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

    def metres(s, unit):
        """place on the piece in true metres: the instance scale is the attribute size of its point, so grain has the same size on every clod"""
        size = s.n("ShaderNodeAttribute", attribute_name="size", attribute_type="INSTANCER").outputs["Fac"]
        k = s.math("ADD", size, s.math("MULTIPLY", s.math("LESS_THAN", size, 1e-5), unit))      # not on an instance: the usual size
        v = s.n("ShaderNodeVectorMath", operation="SCALE")
        s.put(v.inputs[0], s.n("ShaderNodeTexCoord").outputs["Object"]), s.put(v.inputs["Scale"], k)
        r = s.n("ShaderNodeVectorMath", operation="SCALE")
        r.inputs[0].default_value = (3.1, 5.7, 1.9)
        s.put(r.inputs["Scale"], s.n("ShaderNodeObjectInfo").outputs["Random"])
        o = s.n("ShaderNodeVectorMath", operation="ADD")
        s.put(o.inputs[0], v.outputs[0]), s.put(o.inputs[1], r.outputs[0])
        return o.outputs[0]

    def noise(s, v, scale, detail=3.0, rough=.55):
        o = s.n("ShaderNodeTexNoise")
        s.put(o.inputs["Vector"], v)
        o.inputs["Scale"].default_value, o.inputs["Detail"].default_value, o.inputs["Roughness"].default_value = scale, detail, rough
        return o.outputs[0]

    def attr(s, name):
        return s.n("ShaderNodeAttribute", attribute_name=name).outputs["Fac"]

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
            if q.replace("_", " ") in b.inputs:
                s.put(b.inputs[q.replace("_", " ")], v)
        s.t.links.new(b.outputs[0], s.out.inputs[0])
        return s.m


def m_soil(name, unit):
    """wet loam: matte brown, darker in the clefts, paler on dried crumbs; only a few wet places shine"""
    t = NT(name)
    v, fresh, cav, inst = t.metres(unit), t.attr("fresh"), t.attr("cav"), t.n("ShaderNodeObjectInfo").outputs["Random"]
    big, mid = t.noise(v, 60, 3), t.noise(v, 420, 4, .62)
    c = t.mix(t.ss(big, .34, .68), (.046, .0275, .0150), (.094, .0570, .0320))
    c = t.mix(t.ss(mid, .52, .74, 0, .60), c, (.150, .097, .057))
    c = t.mix(t.ss(mid, .46, .28, 0, .55), c, (.023, .0138, .0080))
    c = t.mix(t.math("MULTIPLY", fresh, .40), c, (.050, .0285, .0150))
    c = t.mix(t.math("MULTIPLY", inst, .34), c, (.122, .078, .045))
    c = t.mix(t.ss(cav, .05, .75, 0, .72), c, (.017, .0102, .0060))
    c = t.mix(t.ss(cav, -.10, -.80, 0, .34), c, (.170, .112, .067))
    wet = t.math("MULTIPLY", t.ss(t.noise(v, 85, 2), .58, .68), t.ss(cav, .25, -.15))
    r = t.math("SUBTRACT", .95, t.math("MULTIPLY", wet, .46))
    n = t.bump(mid, .0011, .75)
    return t.bsdf(Base_Color=c, Roughness=r, Specular_IOR_Level=t.math("ADD", .10, t.math("MULTIPLY", wet, .30)), Diffuse_Roughness=1.0, Normal=n)


def m_blade():
    t = NT("FXR_BLADE")
    v, u, rnd = t.metres(.05), t.attr("fresh"), t.attr("rnd")
    c = t.mix(rnd, (.052, .100, .017), (.128, .180, .036))
    c = t.mix(t.ss(u, .70, 1.0, 0, .6), c, (.255, .215, .080))
    c = t.mix(t.ss(u, .22, .0), c, (.36, .36, .20))
    c = t.mix(t.ss(rnd, .06, .12), (.285, .200, .096), c)
    dirt = t.ss(t.noise(v, 130, 3, .65), .48, .62, 0, .85)
    return t.bsdf(Base_Color=t.mix(dirt, c, (.070, .040, .020)), Roughness=t.math("ADD", .46, t.math("MULTIPLY", dirt, .42)), Specular_IOR_Level=.30)


def m_root():
    t = NT("FXR_ROOT")
    c = t.mix(t.attr("rnd"), (.34, .235, .130), (.165, .100, .050))
    return t.bsdf(Base_Color=t.mix(t.ss(t.noise(t.metres(.035), 230, 2), .48, .60, 0, .8), c, (.060, .034, .017)), Roughness=.80, Specular_IOR_Level=.15)


def m_stone():
    t = NT("FXR_STONE")
    v = t.metres(.035)
    c = t.mix(t.attr("rnd"), (.235, .200, .160), (.110, .092, .076))
    k = t.noise(v, 520, 3)
    return t.bsdf(Base_Color=t.mix(t.ss(k, .50, .62, 0, .75), c, (.085, .050, .026)), Roughness=.78, Specular_IOR_Level=.22, Normal=t.bump(k, .0004, .5))


def cavity(V, F, soil):
    """-1 on the crest of a crumb, +1 at the bottom of a cleft"""
    n = len(V)
    f = F[soil]
    e = np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]
    e = np.r_[e, e[:, ::-1]]
    fn = np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]])
    N = np.stack([sum(np.bincount(f[:, k], fn[:, i], n) for k in range(3)) for i in range(3)], 1)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    deg = np.maximum(np.bincount(e[:, 0], minlength=n), 1)
    M = lambda q: np.stack([np.bincount(e[:, 0], q[e[:, 1], i], n) for i in range(q.shape[1])], 1) / deg[:, None]
    X = V.copy()
    for _ in range(14):                                         # against the surface smoothed over a few crumbs
        X = .4 * X + .6 * M(X)
    c = ((X - V) * N).sum(1)[:, None]
    for _ in range(2):
        c = .5 * c + .5 * M(c)
    c = c[:, 0]
    on = np.zeros(n, bool)
    on[np.unique(f)] = True
    s = np.percentile(np.abs(c[on]), 92) + 1e-9
    return np.where(on, np.clip(c / s, -1, 1), 0).astype(np.float32)


Z = np.load(R + "/" + a.get("lib", "out/fx_lib_reel.npz"))
U = dict(zip(("clod", "crumb", "tuft"), Z["unit"].tolist()))
names = sorted(str(n) for n in Z["names"])
rest = [m_blade(), m_root(), m_stone()]
total = 0
for k, kind in ((0, "clod"), (1, "crumb"), (3, "tuft")):
    lib = bpy.data.collections[f"FX_LIB_{k}"]
    old = list(lib.objects)
    place = old[0].location.copy()
    for o in old:                                               # only the templates go, nothing else uses them
        me = o.data
        bpy.data.objects.remove(o)
        if me.users == 0:
            bpy.data.meshes.remove(me)
    mats = [m_soil("FXR_SOIL_" + kind.upper(), U[kind])] + rest
    L = [n for n in names if n.startswith(kind)]
    for n in L:
        V, F, m = Z[n + "|V"], Z[n + "|F"], Z[n + "|m"]
        me = bpy.data.meshes.new("FXR_" + n)
        me.vertices.add(len(V)), me.vertices.foreach_set("co", V.ravel())
        me.loops.add(F.size), me.loops.foreach_set("vertex_index", F.ravel())
        me.polygons.add(len(F)), me.polygons.foreach_set("loop_start", np.arange(len(F), dtype=np.int32) * 3)
        for q in mats:
            me.materials.append(q)
        me.polygons.foreach_set("material_index", m.astype(np.int32)), me.polygons.foreach_set("use_smooth", np.ones(len(F), bool))
        me.update(calc_edges=True)
        for q, x in (("fresh", Z[n + "|fresh"]), ("rnd", Z[n + "|rnd"]), ("cav", cavity(V.astype(float), F, m == 0))):
            me.attributes.new(q, "FLOAT", "POINT").data.foreach_set("value", np.asarray(x, np.float32))
        o = bpy.data.objects.new(n, me)
        o.location = place                                      # far below the ground, as before
        lib.objects.link(o)
        total += len(V)
    g = bpy.data.node_groups[f"FX_GN_{k}"]
    r = next(q for q in g.nodes if q.bl_idname == "FunctionNodeRandomValue")
    next(q for q in r.inputs if q.name == "Max" and q.enabled).default_value = len(L) - 1
    print("FXLIB", lib.name, "old", len(old), "new", len(L), "largest index", len(L) - 1, "points in the air library", sum(len(q.data.vertices) for q in lib.objects))
bpy.context.view_layer.update()
print("FXLIB M vertices", round(total / 1e6, 2))
if "save" in a:
    p = a["save"] if os.path.isabs(a["save"]) else R + "/" + a["save"]
    bpy.ops.wm.save_as_mainfile(filepath=p, compress=False)
    print("FXLIB SAVED", p, round(os.path.getsize(p) / 1e6), "MB")
