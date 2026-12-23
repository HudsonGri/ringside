"""GRIFFITH helmet paint for the Bell HP77 kit. In Blender:  import helmet_paint; helmet_paint.apply(objects)
Works on the raw kit (paintMat, visorGlassMat, ...) and on the driver builder's parts (DRV_HelmetPaint, DRV_VisorGlass, ...). Only touches slots of the objects passed in.
apply(objects, maps="~/ring/out/helmet", res=4096, px=.75, extra=True, visor_kind="blue"|"fire", fill=.30, pack=True)
  px     size of one image pixel on the helmet in mm (0.75 for the film frame, about 0.2 for beauty close-ups): sets how much single flakes and scratches are resolved, so they cannot boil under the denoiser
  extra  also mounts the kit's clear aero strips and the anti-fog posts; they follow the shell / the visor, however far it has been opened
  fill   watts of HP77_KICK, a soft light only the helmet and balaclava see, as if the passenger window were a little brighter: it keeps the crown white under the black roof. 0 = off"""
import bpy, os, math, numpy as np
from mathutils import Matrix, Vector
UVM = .917                                                        # metres of shell per UV unit (0.224 mm per texel at 4096)
class T:
    def __init__(s, name):
        o = bpy.data.materials.get(name)
        if o: bpy.data.materials.remove(o)
        s.m = bpy.data.materials.new(name); s.m.use_nodes = True; s.t = s.m.node_tree; s.t.nodes.clear(); s.o = s.n("OutputMaterial"); s.p = s.n("BsdfPrincipled"); s.l(s.p.outputs[0], s.o.inputs[0]); s.uv = s.n("TexCoord").outputs["UV"]
    def n(s, k, **a):
        q = s.t.nodes.new("ShaderNode" + k)
        for i, v in a.items(): setattr(q, i, v)
        return q
    def l(s, a, b): s.t.links.new(a, b)
    def i(s, node, **a):
        for k, v in a.items():
            q = node.inputs[k.replace("_", " ")]
            if hasattr(v, "links"): s.l(v, q)
            else: q.default_value = (*v, 1.0) if isinstance(v, tuple) and q.type == "RGBA" and len(v) == 3 else v
        return node
    def mt(s, op, a, b=None, c=None, clamp=False):
        q = s.n("Math", operation=op, use_clamp=clamp)
        for k, v in enumerate((a, b, c)):
            if v is None: continue
            if hasattr(v, "links"): s.l(v, q.inputs[k])
            else: q.inputs[k].default_value = v
        return q.outputs[0]
    def vm(s, op, a, b=None, scale=None, out=0):
        q = s.n("VectorMath", operation=op)
        for k, v in enumerate((a, b)):
            if v is None: continue
            if hasattr(v, "links"): s.l(v, q.inputs[k])
            else: q.inputs[k].default_value = v
        if scale is not None:
            if hasattr(scale, "links"): s.l(scale, q.inputs["Scale"])
            else: q.inputs["Scale"].default_value = scale
        return q.outputs[out]
    def mix(s, f, a, b, mode="MIX"):
        q = s.n("Mix", data_type="RGBA", blend_type=mode)
        for k, v in ((0, f), (6, a), (7, b)):
            if hasattr(v, "links"): s.l(v, q.inputs[k])
            else: q.inputs[k].default_value = (*v, 1.0) if isinstance(v, tuple) else v
        return q.outputs[2]
    def ms(s, f, a, b):                                            # mix shader
        q = s.n("MixShader"); (s.l(f, q.inputs[0]) if hasattr(f, "links") else setattr(q.inputs[0], "default_value", f)); s.l(a, q.inputs[1]); s.l(b, q.inputs[2]); return q.outputs[0]
    def out(s, sh): s.l(sh, s.o.inputs[0])
    def img(s, path, data, scale=None, loc=None, rot=0.0, ext="REPEAT"):
        k = os.path.basename(path); im = bpy.data.images.get(k)
        if not im or (os.path.abspath(bpy.path.abspath(im.filepath)) != os.path.abspath(path) and not im.packed_file): im = bpy.data.images.load(os.path.abspath(path), check_existing=True)
        im.colorspace_settings.name = "Non-Color" if data else "sRGB"; q = s.n("TexImage", image=im, interpolation="Linear", extension=ext); uv = s.uv
        if scale is not None: mp = s.n("Mapping", vector_type="POINT"); s.l(uv, mp.inputs[0]); mp.inputs["Scale"].default_value = (*scale, 1); mp.inputs["Location"].default_value = (*(loc or (0, 0)), 0); mp.inputs["Rotation"].default_value = (0, 0, rot); uv = mp.outputs[0]
        s.l(uv, q.inputs[0]); s.last = q; return q.outputs[0]
    def sep(s, c): q = s.n("SeparateColor"); s.l(c, q.inputs[0]); return q.outputs
    def noise(s, mm, detail=2, rough=.5, vec=None):                # feature size in millimetres
        q = s.n("TexNoise"); s.l(vec or s.uv, q.inputs["Vector"]); s.i(q, Scale=UVM/(mm*1e-3), Detail=detail, Roughness=rough); return q.outputs[0]
    def bump(s, h, dist, strength=1.0, normal=None):
        q = s.n("Bump"); s.i(q, Height=h, Distance=dist, Strength=strength)
        if normal is not None: s.l(normal, q.inputs["Normal"])
        return q.outputs[0]
    def cell(s, mm): v = s.n("TexVoronoi", voronoi_dimensions="2D"); s.l(s.uv, v.inputs["Vector"]); v.inputs["Scale"].default_value = UVM/(mm*1e-3); return v.outputs["Color"]
    def flake(s, mm, amount, normal=None, big=None):               # aluminium flakes: every cell gets its own small random tilt; a few large ones wink
        g = normal or s.n("NewGeometry").outputs["Normal"]; d = s.vm("SCALE", s.vm("SUBTRACT", s.cell(mm), (.5, .5, .5)), scale=amount)
        if big: c = s.cell(big[0]); h = s.sep(c); d = s.vm("ADD", d, s.vm("SCALE", s.vm("SUBTRACT", c, (.5, .5, .5)), scale=s.mt("MULTIPLY", s.mt("GREATER_THAN", h[2], 1 - big[2]), big[1])))
        return s.vm("NORMALIZE", s.vm("ADD", g, d))
    def facing(s, lo=.10): g = s.n("NewGeometry"); return s.mt("MAXIMUM", s.mt("ABSOLUTE", s.vm("DOT_PRODUCT", g.outputs["Normal"], g.outputs["Incoming"], out=1)), lo)
    def film(s, c): return s.mt("SUBTRACT", 1.0, s.mt("POWER", s.mt("SUBTRACT", 1.0, c, clamp=True), s.mt("DIVIDE", 1.0, s.facing())), clamp=True)      # a loose film looks denser at a glancing angle
    def schlick(s, f0=.045): return s.mt("ADD", f0, s.mt("MULTIPLY", 1 - f0, s.mt("POWER", s.mt("SUBTRACT", 1.0, s.facing(0.0)), 5.0)))
    def matte(s, col): d = s.n("BsdfDiffuse"); s.i(d, Color=col, Roughness=1.0); return d.outputs[0]
DUST = (.40, .345, .275)
def grit(t, u, dens, px):                                          # settled film + single grains
    f = t.mt("MULTIPLY", u, t.mt("ADD", .55, t.mt("MULTIPLY", t.noise(max(.7, px*1.6), 2, .6), .9))); g = t.mt("MULTIPLY", t.mt("MULTIPLY", t.mt("SUBTRACT", t.noise(max(.8, px*1.4), 1, .5), .69, clamp=True), 7.0, clamp=True), dens); return t.mt("ADD", f, t.mt("MULTIPLY", g, .30), clamp=True)
def paint(name, maps, share, opacity=None, px=.75):
    t = T(name); b = t.img(maps + "/hp77_base.png", False); q = t.sep(t.img(maps + "/hp77_mrf.png", True)); brushed = t.last.outputs["Alpha"]; t.last.image.alpha_mode = "CHANNEL_PACKED"; x, u = (t.sep(t.img(f"{maps}/hp77_{k}.png", True)) for k in ("hcx", "use")); lod = min(1.0, .30/px)
    nb = t.bump(x[0], .00018, 1.0); nf = t.flake(.20, t.mt("MULTIPLY", q[2], .26*lod), nb, big=(.36, t.mt("MULTIPLY", q[2], .36), .022*lod**.5)); rough = t.mt("ADD", t.mt("ADD", q[1], t.mt("MULTIPLY", q[2], .06*(1 - lod))), t.mt("MULTIPLY", brushed, .11))      # the belt is satin, not mirror: streaky mirror images read as a render error
    t.i(t.p, Base_Color=b, Metallic=q[0], Roughness=rough, Normal=nf, IOR=1.5)
    tg = t.n("Tangent", direction_type="UV_MAP"); t.i(t.p, Anisotropic=t.mt("MULTIPLY", brushed, .72), Anisotropic_Rotation=.25, Tangent=tg.outputs[0])      # grooves run round the helmet, so the glint stands across them as a fan
    peel = t.bump(t.noise(2.4, 1), .0000042, .9); peel = t.bump(x[0], .000022, 1.0, peel)                                       # the clear levels the paint, but edges still telegraph a little
    sw = t.img(share + "/hp77_swirl.png", True, scale=(UVM/.060,)*2, rot=.4); peel = t.bump(sw, .0000028, .8, peel)              # polishing swirls
    haze = t.mt("MULTIPLY", t.mt("SUBTRACT", t.noise(46, 4, .62), .46, clamp=True), .05); HK = float(os.environ.get("HELMK", "1.2")); r = t.mt("ADD", t.mt("ADD", .016 - .010*HK, haze), t.mt("ADD", t.mt("MULTIPLY", u[1], .26), t.mt("MULTIPLY", u[0], .20)), clamp=True)
    t.i(t.p, Coat_Weight=x[1], Coat_Roughness=r, Coat_IOR=1.52, Coat_Tint=(1.0, .992, .975), Coat_Normal=peel)
    # a season of wear, sized to be seen at half a millimetre per pixel: stone chips down to the primer, scuffs along the airflow, a dust film that a glove has wiped
    wob = t.vm("ADD", t.uv, t.vm("SCALE", t.vm("SUBTRACT", t.cell(.9), (.5, .5, .5)), scale=.0006)); vo = t.n("TexVoronoi", voronoi_dimensions="2D"); t.l(wob, vo.inputs["Vector"]); vo.inputs["Scale"].default_value = UVM/.0125; rc = t.sep(vo.outputs["Color"]); size = t.mt("ADD", .045, t.mt("MULTIPLY", t.mt("POWER", rc[1], 4.0), .125))
    chip = t.mt("MULTIPLY", t.mt("LESS_THAN", vo.outputs["Distance"], size), t.mt("GREATER_THAN", rc[0], .86 - .07*HK)); mp = t.n("Mapping", vector_type="POINT"); t.l(t.uv, mp.inputs[0]); mp.inputs["Rotation"].default_value = (0, 0, .10); mp.inputs["Scale"].default_value = (1.0, 34.0, 1.0)
    sc = t.mt("MULTIPLY", t.mt("MULTIPLY", t.mt("SUBTRACT", t.noise(34, 3, .55, mp.outputs[0]), .60, clamp=True), 5.0, clamp=True), t.mt("MULTIPLY", t.mt("SUBTRACT", t.noise(75, 3, .6), .52, clamp=True), 5.0, clamp=True)); wipe = t.mt("MULTIPLY", t.mt("SUBTRACT", t.noise(58, 4, .62), .40, clamp=True), 1.7, clamp=True)
    body = t.ms(chip, t.p.outputs[0], t.matte((.155, .150, .142))); body = t.ms(t.mt("MULTIPLY", sc, .17 + .17*HK), body, t.matte((.46, .45, .43)))
    t.out(t.ms(t.film(t.mt("ADD", t.mt("ADD", t.mt("MULTIPLY", grit(t, t.mt("MINIMUM", u[0], .10), x[2], px), 1.35), t.mt("MULTIPLY", wipe, .030)), t.mt("MULTIPLY", u[1], .012))), body, t.matte(DUST)))
    if opacity: o = t.img(opacity, True); tr = t.n("BsdfTransparent"); t.out(t.ms(t.mt("GREATER_THAN", o, .5), tr.outputs[0], t.o.inputs[0].links[0].from_socket))
    return t.m
FILM = dict(blue=(186.0, 2.2, (.62, .56, .52)), fire=(150.0, 2.2, (.46, .35, .26)))
def visor(maps, kind="blue", px=.75):
    """outside: iridium mirror, a metal under an interference film, so the colour turns with the angle; about a seventh of the light goes through a smoke tint. Black print, grease and midges come from the maps"""
    f, ior, col = FILM[kind]; t = T("HP77_VISOR"); b = t.img(maps + "/hp77_base.png", False); q, u, x = (t.sep(t.img(f"{maps}/hp77_{k}.png", True)) for k in ("mrf", "use", "hcx")); nr = t.bump(t.noise(38, 1), .00016, .3)
    rg = t.mt("ADD", t.mt("ADD", .022, t.mt("MULTIPLY", t.mt("SUBTRACT", t.noise(30, 4, .6), .5, clamp=True), .14)), t.mt("MULTIPLY", u[1], .30)); (t.i(t.p, Base_Color=t.mix(t.mt("POWER", t.mt("SUBTRACT", 1.0, t.facing(0.0), clamp=True), 1.35), (.40, .245, .082), (.33, .078, .024)), Metallic=1.0, Roughness=rg, Normal=nr) if kind == "fire" else t.i(t.p, Base_Color=col, Metallic=1.0, Roughness=rg, Thin_Film_Thickness=f, Thin_Film_IOR=ior, Normal=nr))      # gold that runs to deep orange at the rim; the interference model slipped into magenta
    tr = t.n("BsdfTransparent"); tr.inputs[0].default_value = (.30, .20, .12, 1); see = t.ms(.965 if kind == "fire" else .86, tr.outputs[0], t.p.outputs[0]); k = t.n("BsdfPrincipled"); t.i(k, Base_Color=(.008, .008, .009), Roughness=t.mt("ADD", .055, t.mt("MULTIPLY", u[1], .28)), IOR=1.55, Normal=nr)
    hg = t.n("Attribute"); hg.attribute_name = "hp_hinge"; s_ = t.ms(t.mt("MULTIPLY", q[0], t.mt("GREATER_THAN", hg.outputs["Fac"], .035)), k.outputs[0], see);      # race visors are printed black round the pivots; a mirror there just goes pink
    s_ = t.ms(u[2], s_, t.matte(b)); t.out(t.ms(t.film(t.mt("ADD", grit(t, t.mt("MULTIPLY", u[0], .45), t.mt("MULTIPLY", x[2], .5), px), t.mt("MULTIPLY", u[1], .035))), s_, t.matte(DUST))); return t.m      # grease shows as a pale smear on the dark mirror
def visor_in():                                                    # inside face: smoke polycarbonate with its own dark reflection
    t = T("HP77_VISOR_IN"); t.i(t.p, Base_Color=(.012, .011, .012), Roughness=.07, IOR=1.58, Normal=t.bump(t.noise(38, 1), .00016, .3)); tr = t.n("BsdfTransparent"); tr.inputs[0].default_value = (.30, .20, .12, 1); t.out(t.ms(.72, tr.outputs[0], t.p.outputs[0])); return t.m
def visor_rim():                                                   # the 3 mm sawn and polished edge carries light, so it glows a little
    t = T("HP77_VISOR_RIM"); t.i(t.p, Base_Color=(.30, .20, .13), Roughness=.16, IOR=1.58, Subsurface_Weight=.6, Subsurface_Radius=(.004, .003, .002), Subsurface_Scale=1.0, Normal=t.bump(t.noise(.5, 2), .00001, .6)); return t.m
def metal(name, col, rough, share=None, mm=.6, dust=.05, metallic=1.0):
    t = T(name); r = t.mt("ADD", rough, t.mt("MULTIPLY", t.mt("SUBTRACT", t.noise(9, 4, .6), .5, clamp=True), .3)); c = t.mix(0.0, col, col)
    if share: e = t.img(share + "/hp77_labels.png", True, scale=(8192/1024, 8192/936), loc=(-585/1024, -(8192 - 819 - 936)/936), ext="CLIP"); c = t.mix(e, col, tuple(v*.25 for v in col)); r = t.mt("ADD", r, t.mt("MULTIPLY", e, .25))      # laser-etched marks from the kit
    t.i(t.p, Base_Color=c, Metallic=metallic, Roughness=r, Normal=t.bump(t.noise(mm, 2), .000012, .6)); t.out(t.ms(t.film(t.mt("MULTIPLY", t.noise(3, 3, .6), dust)), t.p.outputs[0], t.matte(DUST))); return t.m
def clear(name, tint, f0, wave=0.0, dust=.02, cut=None):
    """thin clear plastic without refraction: reflection by hand-made Fresnel on the front face only, so a two-sided sheet never turns into a mirror and it costs no glass bounces"""
    t = T(name); g = t.n("BsdfGlossy"); g.inputs["Roughness"].default_value = .025; front = t.mt("SUBTRACT", 1.0, t.n("NewGeometry").outputs["Backfacing"]); edge = t.mt("POWER", t.mt("SUBTRACT", 1.0, t.facing(0.0)), 3.0); c = t.mix(edge, tint, tuple(v*.62 for v in tint))
    if wave: t.l(t.bump(t.noise(85, 1), wave, .5), g.inputs["Normal"])
    tr = t.n("BsdfTransparent"); t.l(c, tr.inputs[0]); s_ = t.ms(t.mt("MULTIPLY", t.schlick(f0), front), tr.outputs[0], g.outputs[0]); t.out(t.ms(t.mt("MULTIPLY", t.film(t.mt("MULTIPLY", t.noise(2, 3, .6), dust)), front), s_, t.matte(DUST))); t.t.nodes.remove(t.p)
    if cut: o = t.img(cut, True); v = t.n("BsdfTransparent"); t.out(t.ms(t.mt("GREATER_THAN", o, .25), v.outputs[0], t.o.inputs[0].links[0].from_socket))           # outline of the film, with its pull tab
    return t.m
def plain(name, col, rough): t = T(name); t.i(t.p, Base_Color=col, Roughness=t.mt("ADD", rough, t.mt("MULTIPLY", t.mt("SUBTRACT", t.noise(7, 3), .5), .15)), Normal=t.bump(t.noise(.5, 2), .00002, .6)); t.out(t.ms(t.film(t.mt("MULTIPLY", t.noise(3, 3, .6), .035)), t.p.outputs[0], t.matte(DUST))); return t.m
KEYS = dict(paint=("paintMat", "DRV_HelmetPaint", "HP77_PAINT"), strip=("visorStickerMat", "DRV_VisorSticker"), visor=("visorGlassMat", "DRV_VisorGlass", "HP77_VISOR"), pivot=("visorAxisMat", "DRV_VisorAxis", "HP77_PIVOT"), tear=("tearoffMat", "DRV_TearOff", "HP77_TEAROFF"), steel=("chromeMat", "DRV_Steel", "HP77_STEEL"))
kit = lambda o: o.name.split(".")[0].removeprefix("DRV_")
def fit(o, ref, idx, count):                                       # rigid motion between the kit position of a part and where its vertices are now
    me = o.data
    if len(me.vertices) != count: return Matrix.Identity(4)
    co = np.empty(count*3, np.float32); me.vertices.foreach_get("co", co); A, B = ref.astype(float), co.reshape(-1, 3)[idx].astype(float); ca, cb = A.mean(0), B.mean(0); U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb)); D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]); R = Vt.T @ D @ U.T
    M = Matrix.Identity(4); M.translation = Vector(cb - R @ ca)
    for i in range(3):
        for j in range(3): M[i][j] = R[i, j]
    return M
def guard(o):                                                      # a Subdivision modifier in last place is diced by Cycles through the wide lens and eats many GB: put a no-op behind it
    if o.modifiers and o.modifiers[-1].type == "SUBSURF": q = o.modifiers.new("no_dicing", "TRIANGULATE"); q.min_vertices = 5
def thicken(o, m_in, m_rim, mm=3.0):                              # the kit's visor is one sheet: give it the real 3 mm, a smoke inside face and a bright cut edge
    me = o.data; v = np.empty(len(me.vertices)*3); me.vertices.foreach_get("co", v); C = v.reshape(-1, 3); c, k = np.empty(len(me.polygons)*3), np.empty(len(me.polygons)*3); me.polygons.foreach_get("center", c); me.polygons.foreach_get("normal", k); d = c.reshape(-1, 3) - [0, C[:, 1].min() + .030, C[:, 2].mean()]; d[:, 2] *= .25; out = float(np.mean((d*k.reshape(-1, 3)).sum(1) > 0)) > .5
    if any(m.type == "SOLIDIFY" for m in o.modifiers): print("helmet_paint: visor already has thickness"); return
    while len(me.materials) > 1: me.materials.pop(index=len(me.materials) - 1)
    me.materials.append(m_in); me.materials.append(m_rim); q = o.modifiers.new("thickness", "SOLIDIFY"); q.thickness = mm*1e-3; q.offset = -1 if out else 1; q.use_rim = True; q.use_even_offset = True; q.material_offset = 1; q.material_offset_rim = 2; print("helmet_paint: visor 3 mm, normals", "out" if out else "in")
def apply(objects, maps=None, res=4096, opacity=None, pack=True, px=.75, extra=True, visor_kind="blue", fill=.30):
    root = os.path.abspath(os.path.expanduser(maps or "~/ring/out/helmet")); maps = root if os.path.exists(root + "/hp77_base.png") else f"{root}/{res}"; share = root if os.path.exists(root + "/hp77_extra.npz") else os.path.dirname(root)
    if opacity is None and os.path.exists(share + "/helmet-opacity.tga"): opacity = share + "/helmet-opacity.tga"
    M = dict(paint=paint("HP77_PAINT", maps, share, opacity, px), visor=visor(maps, visor_kind, px), pivot=metal("HP77_PIVOT", (.22, .215, .21), .40, share, .35, .10, .55), steel=metal("HP77_STEEL", (.105, .104, .106), .44, share, .6, .13, .25), tear=clear("HP77_TEAROFF", (.975, .98, .975), .042, .00012, cut=share + "/tearoff-opacity.tga" if os.path.exists(share + "/tearoff-opacity.tga") else None)); M["strip"] = M["paint"]; assert all(M.values()), f"missing material: {[k for k, v in M.items() if not v]}"; n = 0; objs = [o for o in objects if o.type == "MESH"]; glass = shell = None
    for o in objs:
        if kit(o) == "helmet_shell": shell = o
        for s in o.material_slots:
            k = s.material.name.split(".")[0] if s.material else ""
            for kind, names in KEYS.items():
                if kit(o) == "visor_tearoff": s.material = M["tear"]; continue
                if k in names and (kind != "steel" or kit(o).startswith(("hans_conn", "padding_screw", "visor_", "cool", "coll"))): s.material = M[kind]; n += 1
        if kit(o) == "visor_glass":
            glass = o; bpy.context.view_layer.update(); pv = [sum((q.matrix_world @ v.co for v in q.data.vertices), Vector())/len(q.data.vertices) for q in objs if kit(q) in ("visor_axis_L", "visor_axis_R")]; W = o.matrix_world; at = o.data.attributes.get("hp_hinge") or o.data.attributes.new("hp_hinge", "FLOAT", "POINT")
            at.data.foreach_set("value", np.array([min(((W @ v.co) - c).length for c in pv) if pv else 1.0 for v in o.data.vertices], np.float32)); print("helmet_paint: hinge print round", len(pv), "pivots, nearest", round(min(d.value for d in at.data), 3)); thicken(o, visor_in(), visor_rim())
    for o in objs:
        if any(s.material and s.material.name.startswith("HP77_") for s in o.material_slots): guard(o)
    if extra and shell and os.path.exists(share + "/hp77_extra.npz"):
        Z = np.load(share + "/hp77_extra.npz"); mt = dict(pedTrnspMat=clear("HP77_CLEAR", (.945, .96, .965), .05, dust=.008), postMat=plain("HP77_POST", (.022, .022, .024), .28)); dark = plain("HP77_POLY", (.024, .024, .026), .36)
        for nm in Z["names"]:
            nm = str(nm)
            if "ped" in nm: continue                                 # the clear aero strips only showed as stray hairlines across the paint
            old = bpy.data.objects.get("DRV_" + nm)
            if old: bpy.data.objects.remove(old)
            host = glass if str(Z[nm + "|a"]) == "visor" and glass else shell; hk = kit(host); V, L, k = Z[nm + "|V"], Z[nm + "|L"], Z[nm + "|n"]; me = bpy.data.meshes.new("DRV_" + nm); me.vertices.add(len(V)); me.vertices.foreach_set("co", V.ravel()); me.loops.add(len(L)); me.loops.foreach_set("vertex_index", L); me.polygons.add(len(k)); me.polygons.foreach_set("loop_start", np.r_[0, np.cumsum(k)[:-1]].astype(np.int32)); me.polygons.foreach_set("loop_total", k)
            u = me.uv_layers.new(name="UVMap"); u.data.foreach_set("uv", Z[nm + "|uv"].ravel()); ms_ = [str(q) for q in Z[nm + "|m"]]; un = sorted(set(ms_)); [me.materials.append(mt.get(q) or (M["steel"] if q == "chromeMat" else dark)) for q in un]; me.polygons.foreach_set("material_index", np.array([un.index(q) for q in ms_], np.int32)); me.polygons.foreach_set("use_smooth", np.ones(len(k), bool)); me.update(); me.validate()
            o = bpy.data.objects.new("DRV_" + nm, me); (host.users_collection[0] if host.users_collection else bpy.context.scene.collection).objects.link(o); o.parent = host; o.matrix_parent_inverse = Matrix.Identity(4); o.matrix_basis = fit(host, Z[f"ref|{hk}|V"], Z[f"ref|{hk}|i"], int(Z[f"ref|{hk}|N"]))
            if nm.startswith("antifog"): e = o.modifiers.new("edge", "EDGE_SPLIT"); e.split_angle = math.radians(35)
    for o in objs:
        if kit(o).startswith("ped_"): o.hide_render = True; print("helmet_paint: hidden", o.name)      # clear rear spoiler: only ever showed as a bright hairline through the logo
    if fill and shell: kicker(shell, fill)
    if pack:
        for im in bpy.data.images:
            if im.name.startswith(("hp77_", "helmet-opacity")) and not im.packed_file and im.has_data: im.pack()
    print("helmet_paint: slots", n, "maps", maps, "visor", visor_kind, "fill", fill); return M
def kicker(shell, energy=.30, loc=(.62, .10, .36), size=(.55, .26), color=(.86, .93, 1.0)):
    """soft daylight from the passenger window, light-linked to the helmet. loc in the helmet's own frame (metres, +X right, +Y forward)"""
    for q in [q for q in bpy.data.objects if q.name.startswith("HP77_KICK")]: bpy.data.objects.remove(q)
    d = bpy.data.lights.new("HP77_KICK", "AREA"); d.shape = "RECTANGLE"; d.size, d.size_y = size; d.energy = energy; d.color = color; o = bpy.data.objects.new("HP77_KICK", d); shell.users_collection[0].objects.link(o); o.parent = shell; o.location = loc; o.rotation_euler = (Vector((0, .01, .23)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler(); o.visible_camera = False
    old = bpy.data.collections.get("HP77_KICK_RECEIVERS"); (bpy.data.collections.remove(old) if old else None); col = bpy.data.collections.new("HP77_KICK_RECEIVERS"); o.light_linking.receiver_collection = col; up = lambda q: [q.parent] + (up(q.parent) if q.parent else [])
    for q in bpy.data.objects:
        if any(k in q.name for k in ("visor_glass", "visor_tearoff", "visor_sticker")): continue                      # its reflection in the closed visor shows in the rear-view mirror as a white spot
        if q.type == "MESH" and (q == shell or shell in up(q) or (shell.parent and shell.parent in up(q)) or any(s.material and "Balaclava" in s.material.name for s in q.material_slots)): col.objects.link(q)
    print("helmet_paint: fill light on", len(col.objects), "helmet parts"); return o
