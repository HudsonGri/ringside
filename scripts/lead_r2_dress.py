"""Materials and livery for the race car. import lead_r2_dress; lead_r2_dress.dress("A")   (works on the objects of collection LEAD in the open file)"""
import bpy, os, math
W = os.path.expanduser("~/ring/lead_r2")
LOOK = {                                                         # accent, rim, cage, helmet, mirror caps follow the body map
 "A": dict(accent=(.62, .010, .012), rim=(.030, .030, .032), rim_m=.7, cage=(.78, .78, .77), helmet=(.75, .75, .74), grille=(.020, .020, .021)),
 "B": dict(accent=(.76, .80, .0), rim=(.40, .41, .42), rim_m=.9, cage=(.78, .78, .77), helmet=(.76, .80, .0), grille=(.016, .017, .022)),
 "C": dict(accent=(.58, .80, .0), rim=(.030, .030, .032), rim_m=.7, cage=(.78, .78, .77), helmet=(.05, .05, .05), grille=(.018, .018, .018)),
 "E": dict(accent=(.62, .010, .012), rim=(.62, .62, .62), rim_m=.6, cage=(.78, .78, .77), helmet=(.70, .70, .70), grille=(.016, .017, .022)),
 "D": dict(accent=(.90, .085, .055), rim=(.55, .55, .56), rim_m=.8, cage=(.78, .78, .77), helmet=(.75, .75, .75), grille=(.018, .016, .022))}
class G:                                                          # tiny node-graph helper
    def __init__(s, m):
        m.use_nodes = True; s.nt = m.node_tree; s.nt.nodes.clear(); s.out = s.n("ShaderNodeOutputMaterial")
    def n(s, t, **k):
        q = s.nt.nodes.new(t)
        for a, v in k.items(): setattr(q, a, v)
        return q
    def k(s, a, b): s.nt.links.new(a, b)
    def val(s, i, v):
        if hasattr(v, "links"): s.k(v, i)
        else: i.default_value = v
    def math(s, op, *v, clamp=False):
        q = s.n("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, x in enumerate(v): s.val(q.inputs[i], x)
        return q.outputs[0]
    def rng(s, v, a, b, c=0., d=1., smooth=False):
        q = s.n("ShaderNodeMapRange"); q.interpolation_type = "SMOOTHSTEP" if smooth else "LINEAR"; s.val(q.inputs[0], v)
        for i, x in enumerate((a, b, c, d)): s.val(q.inputs[i+1], x)
        return q.outputs[0]
    def mix(s, f, a, b, blend="MIX"):
        q = s.n("ShaderNodeMix", data_type="RGBA", blend_type=blend); s.val(q.inputs[0], f)
        for i, x in ((6, a), (7, b)):
            if hasattr(x, "links"): s.k(x, q.inputs[i])
            else: q.inputs[i].default_value = (*x[:3], 1)
        return q.outputs[2]
    def noise(s, vec, scale, detail=2., rough=.5, stretch=None):
        if stretch: m = s.n("ShaderNodeMapping"); m.inputs["Scale"].default_value = stretch; s.k(vec, m.inputs[0]); vec = m.outputs[0]
        q = s.n("ShaderNodeTexNoise"); s.k(vec, q.inputs["Vector"]); q.inputs["Scale"].default_value = scale; q.inputs["Detail"].default_value = detail; q.inputs["Roughness"].default_value = rough; return q.outputs[0]
    def obj(s): q = s.n("ShaderNodeTexCoord").outputs["Object"]; x = s.n("ShaderNodeSeparateXYZ"); s.k(q, x.inputs[0]); return q, x.outputs[0], x.outputs[1], x.outputs[2]
    def bsdf(s, **k):
        b = s.n("ShaderNodeBsdfPrincipled"); s.k(b.outputs[0], s.out.inputs[0])
        for a, v in k.items():
            i = b.inputs[a.replace("_", " ")]
            if hasattr(v, "links"): s.k(v, i)
            else: i.default_value = (*v, 1) if isinstance(v, tuple) and len(v) == 3 and i.type == "RGBA" else v
        return b
    def img(s, path, uv=None, vec=None, color=True, ext="EXTEND"):
        q = s.n("ShaderNodeTexImage"); q.image = bpy.data.images.load(path, check_existing=False); q.image.colorspace_settings.name = "sRGB" if color else "Non-Color"; q.extension = ext; q.interpolation = "Linear"
        if vec is None: u = s.n("ShaderNodeUVMap"); u.uv_map = uv; vec = u.outputs[0]
        s.k(vec, q.inputs[0]); return q
DIRT = (.070, .062, .052)
def film(g, amount=1.0, low=.10, high=.95):                       # road film: thick at the sill, a grey veil on the tail, runs downwards, fine spatter; returns 0..1
    p, x, y, z = g.obj(); h = g.rng(z, high, low); h = g.math("POWER", h, 2.0); n1 = g.noise(p, 4.2, 7, .62, (1, 1, .30)); n2 = g.noise(p, 150, 3); n3 = g.noise(p, 26, 4, .6, (1, 1, .10)); base = g.math("MULTIPLY", g.math("MULTIPLY", h, g.rng(n1, .25, .80, .30, 1.15)), g.rng(n3, .30, .70, .70, 1.25)); back = g.rng(y, -1.7, -2.15, 0, .085); veil = g.math("MULTIPLY", back, g.rng(n3, .30, .72, .45, 1.3)); sp = g.math("MULTIPLY", g.math("MULTIPLY", g.rng(g.noise(p, 520, 2), .66, .74, 0, .55), g.rng(n2, .45, .62)), g.math("POWER", g.rng(z, .74, .22), 1.6)); f = g.math("ADD", g.math("ADD", g.math("MULTIPLY", base, .95), veil), sp); return g.math("MULTIPLY", f, amount, clamp=True), (p, x, y, z)
EARTH_KEYS = ((283, 0.), (297, 1.))                               # frames in which the right rear corner picks up earth on the verge
def wetness(g, p, z, top=.66, low=.24):                           # water that runs down the lower car: vertical streaks, 0..1
    return g.math("MULTIPLY", g.rng(z, top, low), g.rng(g.noise(p, 7.5, 5, .6, (1, 1, .20)), .36, .62))
def corners(g, p, x, y, z):                                       # spray of the rear wheels baked onto both rear corners
    return g.math("MULTIPLY", g.math("MULTIPLY", g.rng(g.math("ABSOLUTE", x), .38, .68), g.rng(y, -1.28, -1.75)), g.math("MULTIPLY", g.rng(z, .76, .42), g.rng(g.noise(p, 10, 7, .66, (1, 1, .40)), .34, .68, .10, .66)))
def earth(g, p, x, y, z):                                         # clods and smears on the right rear corner, keyed inside the material: (mask, colour)
    v = g.n("ShaderNodeValue"); v.label = v.name = "EARTH"; o = v.outputs[0]
    for f_, k in EARTH_KEYS: o.default_value = k; o.keyframe_insert("default_value", frame=f_)
    R = g.math("MULTIPLY", g.math("MULTIPLY", g.rng(x, .24, .60), g.rng(y, -1.34, -1.84)), g.rng(z, .80, .34)); k = g.math("MULTIPLY", R, o); n = g.math("ADD", g.math("MULTIPLY", g.noise(p, 15, 7, .62), .58), g.math("MULTIPLY", g.noise(p, 85, 4, .6), .42)); th = g.math("MULTIPLY_ADD", k, -.27, .74); e = g.math("MULTIPLY", g.rng(g.math("SUBTRACT", n, th), -.012, .035), g.rng(k, 0, .06)); return e, g.mix(g.noise(p, 45, 5, .6), (.040, .026, .016), (.125, .086, .054))
def painted(m, col, metal, rough, coat, amount=1.0, uvtex=None, spray=0.):
    g = G(m); f, (p, x, y, z) = film(g, amount)
    if spray: f = g.math("ADD", f, g.math("MULTIPLY", corners(g, p, x, y, z), spray), clamp=True)
    we = wetness(g, p, z); ea, eacol = earth(g, p, x, y, z)
    if uvtex: c = g.img(uvtex[0], uvtex[1]).outputs[0]; q = g.n("ShaderNodeSeparateColor"); g.k(g.img(uvtex[2], uvtex[1], color=False).outputs[0], q.inputs[0]); metal, rough, coat = q.outputs[0], q.outputs[1], q.outputs[2]
    else: c = col
    lw = g.n("ShaderNodeLayerWeight"); lw.inputs[0].default_value = .35; flop = g.math("MULTIPLY", g.math("POWER", lw.outputs["Facing"], 1.6), g.math("MULTIPLY", metal, .85)); c = g.mix(flop, c, (.0, .0, .0))                      # metallic paint goes dark as it turns away
    ch = g.math("MULTIPLY", g.rng(g.noise(p, 640, 1.), .785, .80), g.math("MULTIPLY", g.math("MULTIPLY", g.rng(z, .66, .34), g.rng(g.math("ABSOLUTE", x), .55, .80)), g.rng(g.noise(p, 9, 2.), .50, .62))); c = g.mix(ch, c, (.10, .10, .105))                                                        # stone chips down to the primer, in clusters, low
    rb = g.math("MULTIPLY", g.math("MULTIPLY", g.rng(g.math("ABSOLUTE", x), .52, .70), g.rng(y, -1.30, -1.75)), g.math("MULTIPLY", g.rng(z, .66, .52), g.rng(g.noise(p, 9, 5, .6, (1, 1, 3.2)), .52, .70, 0, .55))); c = g.mix(rb, c, (.012, .012, .012))      # rubber smeared on the corners behind the tyres
    c = g.mix(f, c, DIRT); r = g.math("ADD", g.math("MULTIPLY", f, .45), rough, clamp=True); ct = g.math("MULTIPLY", coat, g.rng(f, 0, .75, 1., .10)); c = g.mix(g.math("MULTIPLY", we, g.math("MULTIPLY", f, .55)), c, (.018, .016, .014)); ct = g.math("MAXIMUM", ct, g.math("MULTIPLY", we, .9)); cr_ = g.math("MULTIPLY", g.math("MULTIPLY_ADD", f, .35, .035), g.rng(we, 0, 1, 1., .35))          # wet grime is darker and shines
    c = g.mix(ea, c, eacol); r = g.math("MAXIMUM", r, g.math("MULTIPLY", ea, .88)); ct = g.math("MULTIPLY", ct, g.rng(ea, 0, 1, 1., .06)); metal = g.math("MULTIPLY", metal, g.math("SUBTRACT", 1., ea)); eb = g.n("ShaderNodeBump"); eb.inputs["Strength"].default_value = .8; eb.inputs["Distance"].default_value = .006; g.k(ea, eb.inputs["Height"])
    bp = g.n("ShaderNodeBump"); bp.inputs["Strength"].default_value = .03; bp.inputs["Distance"].default_value = .0004; g.k(g.noise(p, 420, 1.5), bp.inputs["Height"]); b = g.bsdf(Base_Color=c, Metallic=metal, Roughness=r, Coat_Weight=ct, Coat_Roughness=cr_, Coat_IOR=1.5, Specular_IOR_Level=.38); g.k(bp.outputs[0], b.inputs["Coat Normal"]); g.k(eb.outputs[0], b.inputs["Normal"]); return g, b
def dress(V, tex=None, strip=True):
    tex = tex or f"{W}/tex/{V}"; L = LOOK[V]; M = bpy.data.materials; col = bpy.data.collections["LEAD"]
    def m(n): return M.get(n) or M.new(n)
    for i in [i for i in bpy.data.images if i.filepath and "/lead_r2/tex/" in bpy.path.abspath(i.filepath)]: bpy.data.images.remove(i)
    painted(m("R2_PAINT"), None, 0, .3, 1, 1.25, (tex + "/body.png", "LIV", tex + "/prop.png"), spray=1.)
    painted(m("R2_ACCENT"), L["accent"], 0., .32, 1., .95)
    for n, t in (("R2_WING", "wing"), ("R2_ENDPLATE", "plate")): g = G(m(n)); f, _ = film(g, .45); c = g.mix(f, g.img(f"{tex}/{t}.png", "UVMap").outputs[0], DIRT); g.bsdf(Base_Color=c, Roughness=g.math("ADD", g.math("MULTIPLY", f, .4), .30), Coat_Weight=.9, Coat_Roughness=.05, Specular_IOR_Level=.4)
    g = G(m("R2_PANEL")); f, _ = film(g, .16); t = g.img(tex + "/panel.png", "UVMap").outputs[0]; g.bsdf(Base_Color=g.mix(f, t, DIRT), Roughness=.42, Coat_Weight=.3, Coat_Roughness=.12)
    g = G(m("R2_CARBON")); f, (p, x, y, z) = film(g, .80); we = wetness(g, p, z, .42, .12); ea, eacol = earth(g, p, x, y, z); w = g.n("ShaderNodeTexChecker"); g.k(p, w.inputs[0]); w.inputs["Scale"].default_value = 260; c = g.mix(w.outputs[1], (.013, .013, .014), (.021, .021, .023)); g.bsdf(Base_Color=g.mix(ea, g.mix(g.math("MULTIPLY", we, g.math("MULTIPLY", f, .5)), g.mix(f, c, DIRT), (.016, .014, .012)), eacol), Roughness=g.math("MAXIMUM", g.math("ADD", g.math("MULTIPLY", f, .4), .34), g.math("MULTIPLY", ea, .88)), Coat_Weight=g.math("MULTIPLY", g.math("MULTIPLY_ADD", we, .45, .55), g.rng(ea, 0, 1, 1., .05)), Coat_Roughness=g.rng(we, 0, 1, .12, .03))
    g = G(m("R2_BLACK")); f, _ = film(g, .22); g.bsdf(Base_Color=g.mix(f, (.010, .010, .0105), DIRT), Roughness=.6, Specular_IOR_Level=.3)
    g = G(m("R2_SOOT")); g.bsdf(Base_Color=(.016, .013, .011), Roughness=.85, Metallic=.2)
    g = G(m("R2_VOID")); g.bsdf(Base_Color=(.004, .004, .004), Roughness=.9)
    g = G(m("R2_STRUT")); p, x, y, z = g.obj(); br_ = g.noise(p, 40, 4, .6, (6, 6, .35)); g.bsdf(Base_Color=g.mix(g.rng(br_, .3, .7), (.78, .785, .79), (.87, .873, .875)), Metallic=.08, Roughness=g.rng(br_, .3, .7, .32, .46), Specular_IOR_Level=.5)                    # bare milled aluminium, bead-blasted: stays light under any sky
    g = G(m("R2_ALU")); g.bsdf(Base_Color=(.55, .55, .56), Metallic=1., Roughness=.34)
    g = G(m("R2_TITAN")); f, (p, x, y, z) = film(g, .35); cr = g.n("ShaderNodeValToRGB"); g.k(g.math("ADD", g.math("ABSOLUTE", x), g.math("MULTIPLY", g.noise(p, 9, 2), .10)), cr.inputs[0]); e = cr.color_ramp.elements; e[0].position, e[0].color = .06, (.20, .13, .085, 1); e[1].position, e[1].color = .60, (.34, .31, .28, 1)
    for q, c in ((.16, (.30, .19, .10, 1)), (.26, (.16, .12, .20, 1)), (.36, (.20, .22, .30, 1))): k = e.new(q); k.color = c                                                                     # heat colours fade away from the tips
    g.bsdf(Base_Color=g.mix(f, cr.outputs[0], DIRT), Metallic=g.rng(f, 0, .6, 1, .3), Roughness=g.math("ADD", g.math("MULTIPLY", f, .5), .30))
    g = G(m("LAMP_RAIN")); p, x, y, z = g.obj(); at = g.n("ShaderNodeAttribute", attribute_type="VIEW_LAYER", attribute_name="lead_rain"); u = g.math("SUBTRACT", g.math("FRACT", g.math("MULTIPLY", g.math("ADD", x, 5.), 1/.011)), .5); v = g.math("SUBTRACT", g.math("FRACT", g.math("MULTIPLY", g.math("SUBTRACT", z, .4165), 1/.0106)), .5); d = g.math("SQRT", g.math("ADD", g.math("MULTIPLY", u, u), g.math("MULTIPLY", v, v))); led = g.rng(d, .46, .22, .10, 1., True)
    g.bsdf(Base_Color=g.mix(led, (.050, .002, .002), (.30, .016, .014)), Roughness=.22, Coat_Weight=1., Emission_Color=(1, .006, .003), Emission_Strength=g.math("MULTIPLY", g.math("MULTIPLY", led, at.outputs["Fac"]), 8.5))
    g = G(m("R2_TOW")); g.bsdf(Base_Color=(.52, .012, .012), Roughness=.75, Sheen_Weight=.2)
    g = G(m("R2_CAGE")); g.bsdf(Base_Color=L["cage"], Roughness=.42, Coat_Weight=.2)
    g = G(m("R2_SEATSHELL")); g.bsdf(Base_Color=(.018, .018, .020), Roughness=.5, Coat_Weight=.3)
    g = G(m("R2_HELMET")); p, x, y, z = g.obj(); c = g.mix(g.math("LESS_THAN", g.math("ABSOLUTE", g.math("ADD", x, .355)), .022), L["helmet"], L["accent"]); g.bsdf(Base_Color=c, Roughness=.25, Coat_Weight=1.)
    g = G(m("R2_NET")); g.bsdf(Base_Color=(.012, .012, .013), Roughness=.8)
    g = G(m("R2_TYRE")); p, x, y, z = g.obj(); gr = g.n("ShaderNodeAttribute"); gr.attribute_name = "groove"; d = gr.outputs["Fac"]; nz = g.noise(p, 38, 4); c = g.mix(d, g.mix(nz, (.017, .017, .017), (.030, .029, .028)), (.006, .006, .006)); r = g.math("SQRT", g.math("ADD", g.math("MULTIPLY", y, y), g.math("MULTIPLY", z, z))); cb = g.n("ShaderNodeCombineXYZ"); g.k(g.math("MULTIPLY", g.math("MULTIPLY", g.math("ARCTAN2", z, y), -3/(2*math.pi)), g.math("SIGN", x)), cb.inputs[0]); vv = g.math("DIVIDE", g.math("SUBTRACT", r, .270), .036); g.k(vv, cb.inputs[1]); im = g.img(tex + "/tyre.png", vec=cb.outputs[0], ext="REPEAT"); on = g.math("MULTIPLY", g.math("GREATER_THAN", vv, .02), g.math("LESS_THAN", vv, .98)); c = g.mix(g.math("MULTIPLY", im.outputs[1], on), c, (.42, .42, .41)); mud = g.math("MULTIPLY", g.rng(g.noise(p, 6, 6, .62), .42, .66), g.rng(d, 0, 1, .38, .75)); c = g.mix(mud, c, (.050, .044, .036)); g.bsdf(Base_Color=c, Roughness=g.rng(nz, .3, .7, .16, .46), Specular_IOR_Level=.6)              # wet rubber with road grime, mostly in the grooves
    for n, c in (("R2_NUT_L", (.55, .010, .010)), ("R2_NUT_R", (.010, .060, .50))): g = G(m(n)); g.bsdf(Base_Color=c, Metallic=.75, Roughness=.28, Coat_Weight=.4)
    for q in [q for q in M if q.name.startswith("EXT_Rim")]: g = G(q); f, _ = film(g, .0); p = g.obj()[0]; dd = g.rng(g.noise(p, 14, 5), .35, .75, .10, .55); g.bsdf(Base_Color=g.mix(dd, L["rim"], (.050, .045, .040)), Metallic=g.math("MULTIPLY", g.math("SUBTRACT", 1., dd), L["rim_m"]), Roughness=g.math("ADD", g.math("MULTIPLY", dd, .4), .28), Coat_Weight=.3)
    # ---- polycarbonate windows: clear, a trace of tint, the strip and the number stuck on the rear one
    gm = m("R2_GLASS"); g = G(gm); p, x, y, z = g.obj(); t = g.n("ShaderNodeBsdfTransparent"); rear = g.rng(y, -.56, -.55, 1., 0.); tc_ = g.n("ShaderNodeCombineColor"); [g.k(g.rng(rear, 0, 1, a_, b_), tc_.inputs[i_]) for i_, (a_, b_) in enumerate(((.88, .55), (.90, .56), (.90, .56)))]; g.k(tc_.outputs[0], t.inputs[0]); gl = g.n("ShaderNodeBsdfGlossy"); gl.inputs["Roughness"].default_value = .045; fr = g.n("ShaderNodeFresnel"); fr.inputs[0].default_value = 1.21; a = g.n("ShaderNodeMixShader"); g.k(g.math("MULTIPLY", fr.outputs[0], g.rng(rear, 0, 1, 1., .35)), a.inputs[0]);          # rear pane: smoked, its sky reflection held down, so that struts, number and cage stand out against it
    g.k(t.outputs[0], a.inputs[1]); g.k(gl.outputs[0], a.inputs[2])
    cb = g.n("ShaderNodeCombineXYZ"); g.k(g.math("DIVIDE", g.math("ADD", x, .75), 1.5), cb.inputs[0]); g.k(g.math("DIVIDE", g.math("SUBTRACT", z, .80), .42), cb.inputs[1]); im = g.img(tex + "/glass.png", vec=cb.outputs[0], ext="CLIP"); b = g.bsdf(Base_Color=im.outputs[0], Roughness=.38, Coat_Weight=.35, Coat_Roughness=.08, Specular_IOR_Level=.3); s = g.n("ShaderNodeMixShader"); g.k(g.math("MULTIPLY", im.outputs[1], g.math("LESS_THAN", y, -.55)), s.inputs[0]); g.k(a.outputs[0], s.inputs[1]); g.k(b.outputs[0], s.inputs[2]); g.k(s.outputs[0], g.out.inputs[0])
    for o in list(col.objects):
        if o.type != "MESH" or not o.material_slots or not o.material_slots[0].material: continue
        n = o.material_slots[0].material.name
        if n.startswith("INT_Windows"): o.hide_render = True
        elif "Rollbar" in n: o.material_slots[0].material = m("R2_CAGE")
        elif n.startswith("EXT_Glass_Windows.") : o.material_slots[0].material = gm
    for q in [q for q in M if q.name.startswith("EXT_grid")]:              # black insert of the tail spoiler, team name in white
        g = G(q); f, (p, x, y, z) = film(g, .5); cb = g.n("ShaderNodeCombineXYZ"); g.k(g.math("DIVIDE", g.math("ADD", x, .42), .84), cb.inputs[0]); g.k(g.math("DIVIDE", g.math("SUBTRACT", z, .778), .057), cb.inputs[1]); im = g.img(tex + "/tail.png", vec=cb.outputs[0], ext="CLIP"); c = g.mix(g.math("MULTIPLY", im.outputs[1], g.math("LESS_THAN", y, -1.9)), L["grille"], (.70, .70, .69)); g.bsdf(Base_Color=g.mix(f, c, DIRT), Roughness=.42, Coat_Weight=.3)
    return L
