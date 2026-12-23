"""Assemble the driver: blender -b --factory-startup -P driver_build.py -- drape=driver/x.npz out=out/driver.blend [cache=1]
-> collection DRIVER (car frame, no lights/cameras), textures packed."""
import bpy, os, sys, math
import numpy as np
from mathutils import Matrix, Vector
R = os.path.expanduser(os.environ.get("DRV_ROOT", "~/ring"))
os.chdir(R)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import driver_belts_mesh as BM
K = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--") + 1:] if "=" in q)
BAKE = K.get("bake", "0") == "1"                                # 1: performance from out/driver_cache/*.pc2 (driver_bake.py)
BK = np.load("driver/bake.npz") if BAKE else None
D = dict(X=BK["suit"], F=np.load("driver/garment.npz")["F"]) if BAKE else np.load(K["drape"])
FIT = dict(helmet=BK["helmet"][0], hans=BK["hans"][0]) if BAKE else np.load("driver/fit.npz")   # 3x4 rig matrices
CACHE = os.path.realpath(R + "/out/driver_cache/" + K.get("ver", "v1")) + "/"      # the folder itself, also when R is a private copy with links
T = "driver/tex/"
KIT = "driver_src/helmet/"
S = 0.0079
for c in list(bpy.data.collections):
    bpy.data.collections.remove(c)
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
COL = bpy.data.collections.new("DRIVER")
bpy.context.scene.collection.children.link(COL)


# ---------------------------------------------------------------- shader helpers
class NT:
    REST = False                                               # True: procedural textures follow the "rest" attribute of deforming meshes

    def __init__(s, name):
        old = bpy.data.materials.get(name)
        if old:
            bpy.data.materials.remove(old)
        s.m = bpy.data.materials.new(name)
        s.m.use_nodes = True
        s.t = s.m.node_tree
        s.t.nodes.clear()
        s.out = s.n("ShaderNodeOutputMaterial")
        s.p = s.n("ShaderNodeBsdfPrincipled")
        s.l(s.p.outputs[0], s.out.inputs[0])

    def n(s, k, **a):
        q = s.t.nodes.new(k)
        for i, v in a.items():
            setattr(q, i, v)
        return q

    def l(s, a, b):
        s.t.links.new(a, b)
        return b

    def set(s, node=None, **a):
        node = node or s.p
        for k, v in a.items():
            if k.replace("_", " ") not in node.inputs:
                continue
            i = node.inputs[k.replace("_", " ")]
            if hasattr(v, "is_output") or hasattr(v, "links"):
                s.l(v, i)
            else:
                i.default_value = (*v, 1.0) if isinstance(v, tuple) and len(v) == 3 and i.type == "RGBA" else v
        return node

    def img(s, path, vec=None, data=True, box=None, interp="Linear", ext="REPEAT"):
        im = bpy.data.images.get(os.path.basename(path)) or bpy.data.images.load(os.path.abspath(path))
        im.colorspace_settings.name = "Non-Color" if data else "sRGB"
        q = s.n("ShaderNodeTexImage", image=im, interpolation=interp, extension=ext)
        if box is not None:
            q.projection = "BOX"
            q.projection_blend = box
        if vec is not None:
            s.l(vec, q.inputs[0])
        return q

    def obj(s, scale=1.0, rot=(0, 0, 0)):
        m = s.n("ShaderNodeMapping")
        m.inputs["Scale"].default_value = (scale,) * 3 if np.isscalar(scale) else scale
        m.inputs["Rotation"].default_value = rot
        if NT.REST:
            s.l(s.n("ShaderNodeAttribute", attribute_name="rest").outputs["Vector"], m.inputs[0])
        else:
            s.l(s.n("ShaderNodeTexCoord").outputs["Object"], m.inputs[0])
        return m.outputs[0]

    def uv(s, scale=(1, 1, 1), name=None):
        c = s.n("ShaderNodeUVMap")
        if name:
            c.uv_map = name
        m = s.n("ShaderNodeMapping")
        m.inputs["Scale"].default_value = scale
        s.l(c.outputs[0], m.inputs[0])
        return m.outputs[0]

    def math(s, op, a, b=0.0, c=0.0, clamp=False):
        q = s.n("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, v in enumerate((a, b, c)):
            if hasattr(v, "links"):
                s.l(v, q.inputs[i])
            else:
                q.inputs[i].default_value = v
        return q.outputs[0]

    def mix(s, f, a, b, mode="MIX"):
        q = s.n("ShaderNodeMix", data_type="RGBA", blend_type=mode)
        for i, v in ((0, f), (6, a), (7, b)):
            if hasattr(v, "links"):
                s.l(v, q.inputs[i])
            else:
                q.inputs[i].default_value = (*v, 1.0) if isinstance(v, tuple) else v
        return q.outputs[2]

    def noise(s, vec, scale, detail=3, rough=.55):
        q = s.n("ShaderNodeTexNoise")
        s.l(vec, q.inputs["Vector"])
        q.inputs["Scale"].default_value = scale
        q.inputs["Detail"].default_value = detail
        q.inputs["Roughness"].default_value = rough
        return q.outputs[0]

    def bump(s, h, dist, strength=1.0, normal=None):
        q = s.n("ShaderNodeBump")
        q.inputs["Distance"].default_value = dist
        q.inputs["Strength"].default_value = strength
        s.l(h, q.inputs["Height"])
        if normal is not None:
            s.l(normal, q.inputs["Normal"])
        return q.outputs[0]

    def sep(s, c):
        q = s.n("ShaderNodeSeparateColor")
        s.l(c, q.inputs[0])
        return q.outputs


def lin(*c):
    f = lambda x: x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4
    return tuple(f(q / 255) for q in c)


# ---------------------------------------------------------------- materials
def wear_nodes(t, scale=4.0):
    return t.sep(t.img(T + "wear.png", t.obj(scale), box=.25).outputs[0])


def m_paint():
    t = NT("DRV_HelmetPaint")
    a = t.img(KIT + "atlas.png", data=False)
    op = t.img(KIT + "helmet-opacity.tga")
    w = wear_nodes(t)
    base = t.mix(1.0, a.outputs[0], (.80, .80, .79), "MULTIPLY")
    base = t.mix(t.math("MULTIPLY", w[1], .55), base, lin(120, 108, 92))         # brake and road dust specks
    # dirt film heavier low on the shell
    z = t.n("ShaderNodeSeparateXYZ")
    t.l(t.obj(1.0), z.inputs[0])
    low = t.math("MULTIPLY", t.math("SUBTRACT", -.02, z.outputs[2]), 7.0, clamp=True)
    base = t.mix(t.math("MULTIPLY", low, t.math("MULTIPLY", w[2], .22)), base, lin(96, 86, 74))
    peel = t.noise(t.obj(1.0), 620, 2)
    t.set(Base_Color=base, Roughness=.38, Alpha=t.math("GREATER_THAN", op.outputs[0], .5))
    cr = t.math("ADD", .035, t.math("ADD", t.math("MULTIPLY", w[2], .13), t.math("MULTIPLY", w[1], .5)), clamp=True)
    n = t.bump(peel, .00006, .5)
    n2 = t.bump(w[0], .00005, -.6, n)
    t.set(Coat_Weight=1.0, Coat_Roughness=cr, Coat_IOR=1.5, Coat_Normal=n2, Normal=n)
    return t.m


def m_visor():
    t = NT("DRV_VisorGlass")
    w = wear_nodes(t)
    t.set(Base_Color=(.010, .011, .013), Roughness=.05, Metallic=0.0, IOR=1.58, Coat_Weight=1.0, Coat_Roughness=t.math("ADD", .015, t.math("MULTIPLY", w[2], .06)), Coat_IOR=1.6)
    if "Thin Film Thickness" in t.p.inputs:                      # light iridium mirror
        t.set(Thin_Film_Thickness=150.0, Thin_Film_IOR=1.45)
    t.set(Normal=t.bump(t.noise(t.obj(1.0), 26, 1), .0004, .3))
    return t.m


def m_tearoff():
    """clear 50 micron film: see-through, glossy, slightly wavy"""
    t = NT("DRV_TearOff")
    w = wear_nodes(t, 5.0)
    wav = t.noise(t.obj((1, 1, 3)), 34, 2)
    n = t.bump(wav, .0011, .5)
    g = t.n("ShaderNodeBsdfGlossy")
    g.inputs["Roughness"].default_value = .04
    t.l(n, g.inputs["Normal"])
    tr = t.n("ShaderNodeBsdfTransparent")
    tr.inputs[0].default_value = (.93, .94, .93, 1)
    fr = t.n("ShaderNodeFresnel")
    fr.inputs[0].default_value = 1.6
    t.l(n, fr.inputs["Normal"])
    mx = t.n("ShaderNodeMixShader")
    t.l(t.math("ADD", t.math("MULTIPLY", fr.outputs[0], 1.5), t.math("MULTIPLY", w[1], .25), clamp=True), mx.inputs[0])
    t.l(tr.outputs[0], mx.inputs[1])
    t.l(g.outputs[0], mx.inputs[2])
    t.l(mx.outputs[0], t.out.inputs[0])
    return t.m


def m_atlas(name, rough, coat=0.0, gain=1.0, floor=(.012, .012, .013), img="atlas.png", bump=.00012, bscale=900):
    t = NT(name)
    a = t.img(KIT + img, data=False)
    w = wear_nodes(t)
    b = t.mix(1.0, t.mix(1.0, a.outputs[0], (gain,) * 3, "MULTIPLY"), floor, "ADD")
    b = t.mix(t.math("MULTIPLY", w[1], .5), b, lin(126, 115, 100))
    t.set(Base_Color=b, Roughness=t.math("ADD", rough, t.math("MULTIPLY", w[2], .15), clamp=True), Coat_Weight=coat, Coat_Roughness=.06, Normal=t.bump(t.noise(t.obj(1.0), bscale, 2), bump, .6))
    return t.m


def m_plain(name, col, rough, metal=0.0, nscale=700, nd=.0001, dust=.5, coat=0.0, sheen=0.0, spec=.5):
    t = NT(name)
    w = wear_nodes(t)
    t.set(Base_Color=t.mix(t.math("MULTIPLY", w[1], dust), col, lin(128, 117, 102)), Roughness=t.math("ADD", rough, t.math("MULTIPLY", w[2], .16), clamp=True), Metallic=metal, Coat_Weight=coat, Sheen_Weight=sheen,
          Specular_IOR_Level=spec, Normal=t.bump(t.noise(t.obj(1.0), nscale, 3), nd, .7, t.bump(w[0], .00003, -.5)))
    return t.m


def m_hans_carbon():
    """hand-laid 2 mm twill under satin lacquer; every ply follows its part (uv in metres), the two tow directions catch the light in turn"""
    t = NT("DRV_HansCarbon")
    c = t.sep(t.img(T + "carbon.png", t.uv((50.0, 50.0, 1), "UV")).outputs[0])
    w = wear_nodes(t)
    big = t.noise(t.obj(1.0), 22, 2)
    col = t.mix(t.math("MULTIPLY", c[0], .9), (.0075, .008, .0085), (.030, .0315, .034))
    col = t.mix(t.math("MULTIPLY", w[1], .55), col, lin(124, 113, 98))
    tg = t.n("ShaderNodeTangent", direction_type="UV_MAP")
    n = t.bump(c[2], .00003, .5)
    cr = t.math("ADD", .16, t.math("ADD", t.math("MULTIPLY", w[2], .24), t.math("MULTIPLY", t.math("SUBTRACT", big, .5), .12)), clamp=True)
    t.set(Base_Color=col, Roughness=.36, Specular_IOR_Level=.75, Anisotropic=.20, Anisotropic_Rotation=t.math("MULTIPLY", c[1], .25), Tangent=tg.outputs[0], Normal=n,
          Coat_Weight=.75, Coat_Roughness=cr, Coat_Normal=t.bump(w[0], .00005, -.8, t.bump(t.noise(t.obj(1.0), 160, 2), .00010, .5)))
    return t.m


def m_rubber_grip():
    """moulded rubber with a fine pebble, dull, polished a little where the belt has run"""
    t = NT("DRV_HansGrip")
    v = t.obj(1.0)
    vo = t.n("ShaderNodeTexVoronoi", feature="F1")
    t.l(v, vo.inputs["Vector"])
    vo.inputs["Scale"].default_value = 900
    w = wear_nodes(t)
    t.set(Base_Color=t.mix(t.math("MULTIPLY", w[1], .8), (.017, .017, .018), lin(118, 108, 94)), Roughness=t.math("SUBTRACT", .86, t.math("MULTIPLY", w[2], .22)), Specular_IOR_Level=.4,
          Normal=t.bump(vo.outputs[0], .00016, -.8, t.bump(t.noise(v, 60, 2), .0004, .3)))
    return t.m


def m_web(name="DRV_Webbing", col=lin(196, 22, 20), tint=(1, .55, .5), lanes=100.0, sheen=.25):
    t = NT(name)
    uv = t.uv((20.0, 20.0, 1), "UV")                             # uv in metres: tile 50 mm
    sh, h = t.img(T + "web_shade.png", uv), t.img(T + "web_height.png", uv)
    w = wear_nodes(t, 5.0)
    c = t.mix(1.0, col, sh.outputs[0], "MULTIPLY")
    c = t.mix(t.math("MULTIPLY", w[2], .16), c, lin(92, 74, 62))
    c = t.mix(t.math("MULTIPLY", w[1], .4), c, lin(150, 138, 122))
    # five herringbone lanes with a groove between them, readable at arm's length
    u = t.n("ShaderNodeSeparateXYZ")
    t.l(t.uv((1, 1, 1), "UV"), u.inputs[0])
    ln = t.math("ABSOLUTE", t.math("SUBTRACT", t.math("FRACT", t.math("MULTIPLY", u.outputs[0], lanes)), .5))
    gr = t.math("SMOOTH_MIN", 1.0, t.math("MULTIPLY", t.math("SUBTRACT", .5, ln), 7.0), .3)
    c = t.mix(t.math("MULTIPLY", t.math("SUBTRACT", 1.0, gr), .45), c, tuple(q * .25 for q in col))
    n = t.bump(gr, .00035, .8, t.bump(t.noise(t.obj(1.0), 90, 2), .0008, .35))
    t.set(Base_Color=c, Roughness=.62, Sheen_Weight=sheen, Sheen_Roughness=.3, Sheen_Tint=tint, Specular_IOR_Level=.35, Normal=t.bump(h.outputs[0], .0006, 1.0, n))
    return t.m


def m_suit(prefix="suit", A=1.0, name="DRV_Suit", hrange=.003, twill=.85, matt=.93, spec=.15):
    """matte aramid twill. No gloss anywhere: all the realism is structure (diagonal rib, uneven yarn, worn ridges, seams), plus a trace of fibre fuzz at grazing angles"""
    t = NT(name)
    a, h, m = t.img(T + prefix + "_color.png", data=False), t.img(T + prefix + "_height.png"), t.sep(t.img(T + prefix + "_mask.png").outputs[0])
    uv = t.uv((A, A, 1), "UV")                                   # metres on the cloth
    flat = t.math("SUBTRACT", 1.0, t.math("MAXIMUM", m[0], m[1]), clamp=True)
    x = t.n("ShaderNodeSeparateXYZ")
    t.l(uv, x.inputs[0])
    wob = t.math("MULTIPLY", t.noise(uv, 520, 2), .8)             # yarn irregularity bends the rib
    f = t.math("ADD", t.math("MULTIPLY", t.math("ADD", x.outputs[0], t.math("MULTIPLY", x.outputs[1], .70)), 1000 / twill * .82), wob)
    tri = t.math("ABSOLUTE", t.math("SUBTRACT", t.math("MULTIPLY", t.math("FRACT", f), 2.0), 1.0))      # 1 in the groove, 0 on the rib
    groove = t.math("POWER", tri, 2.4)
    pick = t.math("MULTIPLY", t.math("ADD", t.math("SINE", t.math("MULTIPLY", x.outputs[1], 6283 / .62)), 1.0), .5)     # filling yarns crossing the rib
    yw, yf = t.noise(t.uv((A, A * .05, 1), "UV"), 1900, 1), t.noise(t.uv((A * .05, A, 1), "UV"), 1900, 1)              # single warp and filling yarns, long streaks a yarn wide
    yarn = t.math("SUBTRACT", t.math("ADD", yw, yf), 1.0)
    slub = t.noise(uv, 130, 3)
    fold = t.n("ShaderNodeNewGeometry").outputs["Pointiness"]
    worn = t.math("MULTIPLY", t.math("SUBTRACT", fold, .515), 9.0, clamp=True)                                       # crests of folds are rubbed pale
    n = t.bump(h.outputs[0], hrange, 1.0)
    rh = t.math("MULTIPLY", t.math("SUBTRACT", t.math("ADD", 1.0, t.math("MULTIPLY", pick, .25)), t.math("ADD", groove, t.math("MULTIPLY", yarn, .5))), flat)
    n = t.bump(rh, .00012, 1.0, n)
    k = t.math("SUBTRACT", 1.0, t.math("MULTIPLY", t.math("MULTIPLY", groove, flat), .34))
    k = t.math("MULTIPLY", k, t.math("ADD", 1.0, t.math("MULTIPLY", t.math("MULTIPLY", yarn, flat), .85)))
    k = t.math("MULTIPLY", k, t.math("ADD", .94, t.math("MULTIPLY", slub, .12)))
    hs = t.n("ShaderNodeHueSaturation")
    t.l(a.outputs[0], hs.inputs["Color"])
    t.l(k, hs.inputs["Value"])
    c = t.mix(t.math("MULTIPLY", t.math("MULTIPLY", worn, flat), .20), hs.outputs[0], (.20, .23, .30))
    rough = t.math("SUBTRACT", matt, t.math("MULTIPLY", m[1], .22))
    t.set(Base_Color=c, Roughness=rough, Specular_IOR_Level=t.math("ADD", spec, t.math("MULTIPLY", m[1], .16)), Diffuse_Roughness=.6, Sheen_Weight=.045, Sheen_Roughness=.22, Sheen_Tint=(.62, .68, .85), Coat_Weight=0.0, Normal=n)
    return t.m


def m_knit(name, col, scale=.0016):
    t = NT(name)
    v = t.obj(1.0)
    wv = t.n("ShaderNodeTexWave", wave_type="BANDS", bands_direction="X")
    t.l(v, wv.inputs[0])
    wv.inputs["Scale"].default_value = 1 / scale / 3.18
    wv.inputs["Distortion"].default_value = .8
    n = t.bump(wv.outputs[1], .0004, .7, t.bump(t.noise(v, 900, 2), .0003, .5))
    t.set(Base_Color=t.mix(t.math("MULTIPLY", wv.outputs[1], .35), col, tuple(q * .45 for q in col)), Roughness=.85, Sheen_Weight=.5, Specular_IOR_Level=.25, Normal=n)
    return t.m


# ---------------------------------------------------------------- mesh helpers
def add(name, V, F, mat, uv=None, sub=0, parent=None, smooth=True, solid=0.0, offset=-1.0):
    me = bpy.data.meshes.new(name)
    V = np.asarray(V, np.float32)
    F = np.asarray(F)
    me.from_pydata(V.tolist(), [], F.tolist())
    if uv is not None:
        l = me.uv_layers.new(name="UV")
        l.data.foreach_set("uv", np.asarray(uv, np.float32).ravel())
    if smooth:
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    me.materials.append(mat)
    me.attributes.new("rest", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", V.ravel())
    o = bpy.data.objects.new(name, me)
    COL.objects.link(o)
    if parent:
        o.parent = parent
    return o


def empty(name, M):
    e = bpy.data.objects.new(name, None)
    e.empty_display_size = .05
    COL.objects.link(e)
    e.matrix_world = Matrix(np.r_[M, [[0, 0, 0, 1]]].tolist())
    return e


def soft(V, F, it=2, k=.5):
    """light smoothing that removes solver grain but keeps folds"""
    n = len(V)
    i = np.r_[F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]]
    j = np.r_[F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]]
    cnt = np.bincount(i, minlength=n)[:, None]
    X = np.asarray(V, float).copy()
    for _ in range(it):
        s = np.stack([np.bincount(i, X[j, a], n) for a in range(3)], 1) / cnt
        X = X * (1 - k) + s * k
    return X


# ---------------------------------------------------------------- helmet + HANS from the kit
RIG_H, RIG_Y = empty("DRV_RIG_HELMET", FIT["helmet"]), empty("DRV_RIG_HANS", FIT["hans"])
VIS_OPEN, VIS_AX = math.radians(float(K.get("visor", 10))), Vector((0, .0194, .2333))      # visor cracked open about its hinge: 10 deg = 22 mm at the centre, two fingers
RIG_V = empty("DRV_RIG_VISOR", np.eye(4)[:3])
RIG_V.parent = RIG_H
RIG_V.matrix_local = Matrix.Translation(VIS_AX) @ Matrix.Rotation(VIS_OPEN, 4, "X")
paint, visor, tear = m_paint(), m_visor(), m_tearoff()
sticker = m_atlas("DRV_VisorSticker", .34, coat=.35, gain=.80)
rubber = m_plain("DRV_Rubber", (.020, .020, .021), .62, nscale=520, nd=.00014)
plastic = m_plain("DRV_Plastic", (.026, .026, .028), .42, nscale=1500, nd=.00007)
chrome = m_plain("DRV_Steel", (.56, .55, .53), .24, 1.0, nscale=900, nd=.00002, dust=.3)
alu = m_plain("DRV_Alu", (.30, .305, .315), .32, 1.0, nscale=1200, nd=.00003, dust=.35)
axis = m_plain("DRV_VisorAxis", (.045, .045, .048), .36, .6, nscale=1200, nd=.00004)
inside = m_plain("DRV_Lining", (.022, .022, .024), .9, nscale=1100, nd=.0005, sheen=.5, dust=.2)
pad = m_plain("DRV_HansPad", (.020, .020, .022), .92, nscale=1300, nd=.0005, sheen=.12, dust=.7, spec=.2)
carb = m_hans_carbon()
MAP = dict(paintMat=paint, rubberMat=rubber, airIntakeMat=plastic, insideMat=inside, chromeMat=chrome, hansPaddingMat=pad, hansPlasticMat=plastic, hansAluMat=alu, hansCarbonMat=carb, hardPlasticMat=plastic,
           visorStickerMat=sticker, tearoffMat=tear, visorAxisMat=axis, visorGlassMat=visor)
before = set(bpy.data.objects)
bpy.ops.wm.obj_import(filepath=os.path.abspath(KIT + "Bell_HP77_ABP-OBJ_SubdivL2.obj"), forward_axis="Y", up_axis="Z")
M = Matrix(((-S, 0, 0, 0), (0, 0, S, 0), (0, S, 0, 0), (0, 0, 0, 1)))
SKIP = ("ped_rear_legacy", "ped_ear", "ped_top", "front_spoiler", "hans_strip", "hans_shell", "hans_padding", "hans_connect", "hans_screw")    # the restraint itself is our own model (driver_hans.py)
helmet_parts = {}
for o in [o for o in bpy.data.objects if o not in before]:
    if o.type != "MESH" or o.name.startswith(SKIP):
        bpy.data.objects.remove(o)
        continue
    o.data.transform(M @ o.matrix_world)
    o.matrix_world = Matrix.Identity(4)
    for c in list(o.users_collection):
        c.objects.unlink(o)
    COL.objects.link(o)
    n = o.name
    o.parent = RIG_H
    if n.startswith(("visor_glass", "visor_sticker", "visor_tearoff")):
        o.parent = RIG_V
        o.data.transform(Matrix.Translation(-VIS_AX))
    o.data.polygons.foreach_set("use_smooth", np.ones(len(o.data.polygons), bool))
    for s in o.material_slots:
        b = s.material.name.split(".")[0]
        s.material = MAP.get(b, plastic)
    o.name = o.data.name = "DRV_" + n
    if n in ("helmet_shell", "visor_glass", "ped_rear_2020"):     # baked, never live: Cycles would dice a trailing Subsurf to pixels
        q = o.modifiers.new("subsurf", "SUBSURF")
        q.levels, q.render_levels, q.uv_smooth = 1, 1, "PRESERVE_BOUNDARIES"
        bpy.context.view_layer.update()
        me_ = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get()))
        o.modifiers.clear()
        old = o.data
        o.data = me_
        bpy.data.meshes.remove(old)
        me_.name = "DRV_" + n
    helmet_parts[n] = o
for m in list(bpy.data.materials):
    if not m.users and not m.name.startswith("DRV_"):
        bpy.data.materials.remove(m)

# ---------------------------------------------------------------- suit, gloves, webbing
uvd = np.load("driver/garment_uv.npz")
X = D["X"] if BAKE else D["Xf"] if "Xf" in D else soft(D["X"], D["F"], int(K.get("soft", 2)))
import driver_finish
VIS = driver_finish.visible_faces(np.load("driver/garment.npz"))      # the sleeve ends inside the glove cuff
NT.REST = True
SX, SFU, SUV = X, D["F"][VIS], uvd["UV"][VIS]
if BAKE and os.path.exists("driver/suit_fine.npz"):                  # since v18 the visible part of the right sleeve has half the mesh size (driver_shape.py); recognised by the number of points in the cache
    q = np.load("driver/suit_fine.npz")
    if int(np.fromfile(CACHE + "DRV_Suit.pc2", "<i4", 1, offset=16)[0]) == len(X) + len(q["a"]):
        X = np.asarray(X)
        SX, SFU, SUV = np.concatenate([X, (X[q["a"]] + X[q["b"]]) / 2]), q["F"][q["vis"]], q["UV"][q["vis"]]
        print("BUILD refined suit", len(SX), "points", len(SFU), "faces")
suit = add("DRV_Suit", SX, SFU, m_suit("suit", float(uvd["A"])), SUV)
B = np.load("driver/belts.npz")
web = m_web()
for k in B.files:
    if k.startswith("grid_") and not BAKE:
        v, f, u = BM.solid_uv(B[k])
        add("DRV_Belt_" + k[5:], v, f, web, u)
# ---------------------------------------------------------------- tethers, balaclava, epaulettes, buckle, intercom
def m_epaulette(side):
    t = NT("DRV_Epaulette_" + side)
    uv = t.uv((1 / .140, 1 / .070, 1), "UV")                     # cap: 140 mm back -> front, 70 mm neck -> armhole
    a, h = t.img(T + f"epaulette{side}_color.png", uv, data=False, ext="EXTEND"), t.img(T + f"epaulette{side}_height.png", uv, ext="EXTEND")
    n = t.bump(t.noise(t.uv((1, 1, 1), "UV"), 1500, 2), .00004, .6, t.bump(h.outputs[0], .003, 1.0))
    x = t.n("ShaderNodeSeparateXYZ")
    t.l(t.uv((1, 1, 1), "UV"), x.inputs[0])
    tri = t.math("ABSOLUTE", t.math("SUBTRACT", t.math("MULTIPLY", t.math("FRACT", t.math("MULTIPLY", t.math("ADD", x.outputs[0], t.math("MULTIPLY", x.outputs[1], .7)), 965.0)), 2.0), 1.0))
    g = t.math("POWER", tri, 2.4)
    t.set(Base_Color=t.mix(t.math("MULTIPLY", g, .30), a.outputs[0], (.004, .005, .008)), Roughness=.93, Specular_IOR_Level=.15, Diffuse_Roughness=.6, Sheen_Weight=.045, Sheen_Roughness=.22, Sheen_Tint=(.62, .68, .85),
          Normal=t.bump(t.math("SUBTRACT", 1.0, g), .00011, 1.0, n))
    return t.m


def m_flange():
    """black melange panel of the floating shoulder: bound edge, two rows of topstitching"""
    t = NT("DRV_Flange")
    uv = t.uv((1, 1, 1), "UV")
    u = t.n("ShaderNodeSeparateXYZ")
    t.l(uv, u.inputs[0])
    e = u.outputs[0]                                            # metres from the armhole towards the free edge
    dash = t.math("LESS_THAN", t.math("FRACT", t.math("DIVIDE", u.outputs[1], .0030)), .72)
    st = 0.0
    for q in (.0105, .0205, .0265):
        k = t.math("MULTIPLY", t.math("LESS_THAN", t.math("ABSOLUTE", t.math("SUBTRACT", e, q)), .00036), dash)
        st = k if st == 0.0 else t.math("MAXIMUM", st, k)
    grooves = 0.0
    for q in (.0105, .0205, .0265):
        k = t.math("SUBTRACT", 1.0, t.math("MULTIPLY", t.math("ABSOLUTE", t.math("SUBTRACT", e, q)), 520.0), clamp=True)
        grooves = k if grooves == 0.0 else t.math("MAXIMUM", grooves, k)
    fine = t.noise(t.uv((1, .22, 1), "UV"), 2200, 2)
    fin2 = t.noise(t.uv((.22, 1, 1), "UV"), 2200, 2)
    mel = t.math("MULTIPLY", t.math("ADD", fine, fin2), .5)
    c = t.mix(t.math("MULTIPLY", t.math("SUBTRACT", mel, .35), 2.2, clamp=True), (.014, .0145, .016), (.036, .037, .040))
    c = t.mix(t.math("MULTIPLY", st, .7), c, (.075, .078, .085))
    pk = t.noise(t.uv((1, 1, 1), "UV"), 95, 2)
    n = t.bump(t.math("ADD", t.math("MULTIPLY", grooves, -1.0), t.math("MULTIPLY", t.math("MULTIPLY", grooves, pk), .9)), .0007, .9)
    t.set(Base_Color=c, Roughness=.93, Specular_IOR_Level=.14, Diffuse_Roughness=.6, Sheen_Weight=.04, Sheen_Roughness=.22, Normal=t.bump(mel, .00009, .9, n))
    return t.m


def m_skin():
    t = NT("DRV_Skin")
    v = t.obj(1.0)
    big, small, pore = t.noise(v, 38, 3), t.noise(v, 260, 3), t.noise(v, 1500, 2)
    c = t.mix(big, lin(186, 136, 110), lin(162, 103, 82))
    c = t.mix(t.math("MULTIPLY", small, .30), c, lin(150, 92, 74))
    t.set(Base_Color=c, Roughness=t.math("ADD", .36, t.math("MULTIPLY", small, .18)), Subsurface_Weight=.22, Subsurface_Radius=(.0085, .0035, .0018), Subsurface_Scale=1.0, Specular_IOR_Level=.48, Normal=t.bump(pore, .00018, .5, t.bump(small, .0004, .25)))
    return t.m


def m_eye():
    t = NT("DRV_Eye")
    im = t.img(T + "iris.png", t.uv((1, 1, 1), "UV"), data=False, ext="EXTEND")
    vein = t.noise(t.obj(1.0), 420, 4, .7)
    c = t.mix(t.math("MULTIPLY", t.math("SUBTRACT", vein, .58), 1.2, clamp=True), im.outputs[0], lin(196, 120, 110))
    t.set(Base_Color=c, Roughness=.30, Coat_Weight=1.0, Coat_Roughness=.02, Coat_IOR=1.38, Subsurface_Weight=.05, Subsurface_Radius=(.003, .001, .001))
    return t.m


def m_balaclava():
    """two-layer white aramid knit, flatlock seams over the crown and along the jaw"""
    t = NT("DRV_Balaclava")
    v = t.obj(1.0)
    p = t.n("ShaderNodeSeparateXYZ")
    t.l(v, p.inputs[0])
    wv = t.n("ShaderNodeTexWave", wave_type="BANDS", bands_direction="X")
    t.l(v, wv.inputs[0])
    wv.inputs["Scale"].default_value = 1000 / 1.1 / 20
    wv.inputs["Distortion"].default_value = .8
    s1 = t.math("SUBTRACT", 1.0, t.math("MULTIPLY", t.math("ABSOLUTE", p.outputs[0]), 420.0), clamp=True)
    s2 = t.math("SUBTRACT", 1.0, t.math("MULTIPLY", t.math("ABSOLUTE", t.math("ADD", t.math("SUBTRACT", p.outputs[2], 1.500), t.math("MULTIPLY", p.outputs[1], -.45))), 420.0), clamp=True)
    s = t.math("MAXIMUM", s1, s2)
    zig = t.math("LESS_THAN", t.math("FRACT", t.math("MULTIPLY", t.math("ADD", p.outputs[1], p.outputs[2]), 420.0)), .55)
    folds = t.noise(v, 26, 2)
    c = t.mix(t.math("MULTIPLY", wv.outputs[1], .16), lin(203, 201, 194), lin(150, 148, 142))
    c = t.mix(t.math("MULTIPLY", s, t.math("MULTIPLY", zig, .45)), c, lin(120, 119, 116))
    n = t.bump(folds, .0050, .55)
    n = t.bump(s, .0008, .7, n)
    t.set(Base_Color=c, Roughness=.80, Specular_IOR_Level=.30, Sheen_Weight=.12, Subsurface_Weight=.06, Subsurface_Radius=(.002, .002, .002), Normal=t.bump(wv.outputs[1], .00012, .7, n))
    return t.m


def m_image(name, path, rough, coat=0.0):
    t = NT(name)
    a = t.img(path, t.uv((1, 1, 1), "UV"), data=False, ext="EXTEND")
    w = wear_nodes(t)
    t.set(Base_Color=t.mix(t.math("MULTIPLY", w[1], .5), t.mix(1.0, a.outputs[0], (.86, .86, .85), "MULTIPLY"), lin(120, 110, 96)), Roughness=t.math("ADD", rough, t.math("MULTIPLY", w[2], .25)), Coat_Weight=coat, Coat_Roughness=.08)
    return t.m


def m_tape():
    t = NT("DRV_Tape")
    uv = t.uv((1, 1, 1), "UV")
    ck = t.n("ShaderNodeTexChecker")
    t.l(uv, ck.inputs["Vector"])
    ck.inputs["Scale"].default_value = 900
    wr = t.noise(t.uv((60, 260, 1), "UV"), 1.0, 3)
    t.set(Base_Color=t.mix(wr, (.028, .029, .032), (.055, .056, .060)), Roughness=.46, Specular_IOR_Level=.5, Normal=t.bump(ck.outputs[1], .00005, .5, t.bump(wr, .0006, .6)))
    return t.m


EX = BK if BAKE else np.load("driver/extras.npz")
XM = dict(tether=m_web("DRV_Tether", (.024, .024, .026), (.8, .85, 1), 154.0, .10), tether_label=m_image("DRV_TetherLabel", T + "tether_label.png", .55), hans_carbon=carb, hans_pad=pad, hans_grip=m_rubber_grip(),
          hans_guide=m_plain("DRV_HansGuide", (.36, .018, .014), .36, .85, nscale=1300, nd=.00003, dust=.6), flange=m_flange(), balaclava=m_balaclava(), skin=m_skin(), eye=m_eye(), hair=m_plain("DRV_Hair", lin(46, 32, 24), .42, nscale=900, nd=0.0, dust=0.0),
          foam=m_plain("DRV_Foam", (.016, .016, .017), .95, nscale=1500, nd=.0008, dust=.2), tape=m_tape(), hans_label=m_image("DRV_HansLabel", T + "hans_label.png", .34, .4),
          steel=m_plain("DRV_SteelX", (.56, .55, .53), .24, 1.0, nscale=900, nd=.00002, dust=.3), plastic=m_plain("DRV_PlasticX", (.026, .026, .028), .42, nscale=1500, nd=.00007),
          alu=m_plain("DRV_AluX", (.30, .305, .315), .32, 1.0, nscale=1200, nd=.00003, dust=.35), web=web, thread=m_plain("DRV_Thread", lin(206, 203, 196), .55, nscale=2500, nd=.00003, dust=.25), cheek=m_plain("DRV_CheekPad", lin(84, 86, 91), .88, nscale=1300, nd=.00022, dust=.10, sheen=.25),
          cheekpipe=m_plain("DRV_CheekPiping", lin(150, 151, 154), .62, nscale=1500, nd=.00004, dust=.15), leadrubber=m_plain("DRV_LeadRubber", (.017, .017, .018), .62, nscale=1600, nd=.00005, dust=.35), cable=m_plain("DRV_Cable", (.042, .043, .047), .40, nscale=900, nd=.00005, dust=.5))
for s_ in "RL":
    XM["epaulette_" + s_] = m_epaulette(s_)
import driver_names as DN
RG = dict(str(q).split(":") for q in EX["rigid"]) if BAKE else {}
# gloves: mesh, uv, weights and materials as delivered, vertices set to frame 1 (car frame)
with bpy.data.libraries.load(R + "/" + K.get("hands", "out/hands.blend")) as (s_lib, d_lib):
    d_lib.objects = [q for q in s_lib.objects if q.startswith("DRV_Glove_")]
for o in d_lib.objects:
    k_ = o.name.split(".")[0]
    o.name = k_
    COL.objects.link(o)
    o.parent = None
    o.matrix_world = Matrix.Identity(4)
    o.modifiers.clear()
    if k_[4:] + "|V" in EX.files:
        v_ = EX[k_[4:] + "|V"]
    else:                                                       # gloves delivered as finished caches: their first frame
        nv_ = int(np.fromfile(CACHE + k_ + ".pc2", "<i4", 1, offset=16)[0])
        v_ = np.fromfile(CACHE + k_ + ".pc2", "<f4", nv_ * 3, offset=32).reshape(-1, 3)
    assert len(v_) == len(o.data.vertices), (k_, len(v_), len(o.data.vertices))
    o.data.vertices.foreach_set("co", np.asarray(v_, np.float32).ravel())
    o.data.update()
for n in EX["names"]:
    n = str(n)
    if n.startswith("Glove_"):
        continue
    m_ = XM[n] if n in XM else XM["epaulette_" + n[-1] if n.startswith("Epaulette") else DN.material(n)]
    add("DRV_" + n, EX[n + "|V"], EX[n + "|F"], m_, EX[n + "|UV"] if n + "|UV" in EX.files else None, parent={"helmet": RIG_H, "hans": RIG_Y}.get(RG.get(n)))
if BAKE:
    # ---- performance: point caches read from disk frame by frame (sample 0 = frame 1, linear between samples so the shutter sees motion)
    for o in COL.objects:
        p = CACHE + o.name + ".pc2"
        if o.type == "MESH" and os.path.exists(p):
            nv = int(np.fromfile(p, "<i4", 1, offset=16)[0])
            assert nv == len(o.data.vertices), (o.name, nv, len(o.data.vertices))
            m = o.modifiers.new("perf", "MESH_CACHE")
            m.cache_format, m.filepath, m.interpolation = "PC2", p, "LINEAR"
            m.time_mode, m.play_mode, m.frame_start, m.frame_scale = "FRAME", "SCENE", 1.0, 1.0
            m.deform_mode, m.factor = "OVERWRITE", 1.0
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    for rig, key in ((RIG_H, "helmet"), (RIG_Y, "hans")):
        rig.rotation_mode = "QUATERNION"
        last = None
        for i, M3 in enumerate(BK[key]):
            M4 = Matrix(np.r_[M3, [[0, 0, 0, 1]]].tolist())
            q = M4.to_quaternion()
            if last is not None and q.dot(last) < 0:
                q.negate()
            last = q.copy()
            rig.location, rig.rotation_quaternion = M4.to_translation(), q
            rig.keyframe_insert("location", frame=i + 1)
            rig.keyframe_insert("rotation_quaternion", frame=i + 1)
    bpy.context.scene.frame_start, bpy.context.scene.frame_end = 1, len(BK["helmet"])
    bpy.context.scene.frame_set(1)
print("BUILD objects", len(COL.objects), "tris", sum(len(o.data.loop_triangles) if o.type == "MESH" and not o.data.calc_loop_triangles() else 0 for o in COL.objects))
bpy.ops.file.pack_all()
os.makedirs(os.path.dirname(K["out"]) or ".", exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(K["out"]), compress=True)
print("SAVED", K["out"], round(os.path.getsize(K["out"]) / 1e6, 1), "MB")
