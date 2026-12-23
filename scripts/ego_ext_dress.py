"""Materials of our own race car. Stripes are functions of the car's own coordinates, evaluated in the shader: sharp at any distance, no seams between panels. Lettering is projected artwork from reel_car/tex."""
import bpy, os, sys, math
sys.path[:0] = [os.path.expanduser("~/ring/lead_r2/scripts")]
from lead_r2_dress import G
W = os.path.expanduser("~/ring/reel_car"); CLO, CHI, INK, PEARL, SILVER, GOLD = (.55, .020, .003), (.92, .130, .009), (.010, .010, .011), (.735, .745, .755), (.74, .745, .77), (.86, .56, .20); DIRT = (.070, .062, .052)
EARTH = ((282, 0.), (307, 1.))                # mud from the Porsche's wheels, film frames
def shared(g, path, vec, color=False, ext="CLIP"):                 # one datablock for all materials
    q = g.n("ShaderNodeTexImage"); q.image = bpy.data.images.load(path, check_existing=True); q.image.colorspace_settings.name = "sRGB" if color else "Non-Color"; q.extension = ext; q.interpolation = "Cubic"; g.k(vec, q.inputs[0]); return q
def mudmask(g, p, x, y, z, nx, ny, nz):                            # -> earth 0..1, film 0..1, thickness; arrives hit by hit
    v = g.n("ShaderNodeValue"); v.name = v.label = "EGO_EARTH"; o = v.outputs[0]
    for fr, k in EARTH: o.default_value = k; o.keyframe_insert("default_value", frame=fr)
    ad = g.nt.animation_data; fcs = [fc for la in ad.action.layers for st in la.strips for cb in st.channelbags for fc in cb.fcurves] if hasattr(ad.action, "layers") else list(ad.action.fcurves)
    for fc in fcs:
        for kp in fc.keyframe_points: kp.interpolation = "LINEAR"
    wt = g.rng(nz, .50, .68, smooth=True); wt = g.math("MULTIPLY", wt, g.math("GREATER_THAN", y, .76)); wf = g.math("MULTIPLY", g.math("MULTIPLY", g.rng(ny, .22, .42, smooth=True), g.math("GREATER_THAN", y, 1.2)), g.math("SUBTRACT", 1., wt)); ws = g.math("MULTIPLY", g.rng(g.math("ABSOLUTE", nx), .20, .42, smooth=True), g.math("SUBTRACT", 1., g.math("MAXIMUM", wt, wf))); E = F = T = None
    for f, w, (u, u0, u1), (v_, v0, v1) in (("top", wt, (x, -1.1, 1.1), (y, .75, 2.6)), ("front", wf, (x, -1.1, 1.1), (z, .05, .85)), ("right", g.math("MULTIPLY", ws, g.math("GREATER_THAN", x, 0.)), (y, -2.5, 2.6), (z, .04, 1.12)), ("left", g.math("MULTIPLY", ws, g.math("LESS_THAN", x, 0.)), (y, -2.5, 2.6), (z, .04, 1.12))):
        cb = g.n("ShaderNodeCombineXYZ"); g.k(g.math("DIVIDE", g.math("SUBTRACT", u, u0), u1 - u0), cb.inputs[0]); g.k(g.math("DIVIDE", g.math("SUBTRACT", v_, v0), v1 - v0), cb.inputs[1]); s = g.n("ShaderNodeSeparateColor"); g.k(shared(g, f"{W}/tex/mud_{f}.png", cb.outputs[0]).outputs[0], s.inputs[0]); on = g.math("MULTIPLY", g.rng(g.math("SUBTRACT", o, s.outputs[1]), 0, .03), w); t = g.math("MULTIPLY", s.outputs[0], on); d = g.math("MULTIPLY", g.math("MULTIPLY", s.outputs[2], w), g.rng(o, .05, .9)); T = g.math("ADD", T, t) if T is not None else t; F = g.math("ADD", F, d) if F is not None else d
    e = g.rng(g.math("ADD", T, g.math("MULTIPLY", g.math("SUBTRACT", g.noise(p, 420, 3, .6), .5), .30)), .16, .32); return g.math("MAXIMUM", e, g.math("MULTIPLY", g.rng(T, .02, .16), .55)), F, T                                        # thin mud lets the paint through
class H(G):                                                       # works on an existing node tree
    def __init__(s, m):
        m.use_nodes = True; s.nt = m.node_tree; s.out = next(n for n in s.nt.nodes if n.type == "OUTPUT_MATERIAL"); s.b = next((n for n in s.nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
def get(g, b, n): i = b.inputs[n]; return i.links[0].from_socket if i.is_linked else (tuple(i.default_value)[:3] if i.type == "RGBA" else i.default_value)
def put(g, b, n, v): i = b.inputs[n]; [g.nt.links.remove(l) for l in list(i.links)]; g.val(i, v if hasattr(v, "links") or not isinstance(v, tuple) else (*v, 1) if i.type == "RGBA" else v)
def fmix(g, f, a, b): return g.math("MULTIPLY_ADD", f, g.math("SUBTRACT", b, a), a)
def lay(g, b, m, c=None, metal=None, rough=None, coat=None, crough=None, aniso0=False):
    if c is not None: put(g, b, "Base Color", g.mix(m, get(g, b, "Base Color"), c))
    for n, v in (("Metallic", metal), ("Roughness", rough), ("Coat Weight", coat), ("Coat Roughness", crough)):
        if v is not None: put(g, b, n, fmix(g, m, get(g, b, n), v))
    if aniso0: put(g, b, "Anisotropic", fmix(g, m, get(g, b, "Anisotropic"), 0.))
def curve(g, v, pts):                                             # smooth function through points, real units
    v0, v1 = min(p[0] for p in pts), max(p[0] for p in pts); o0, o1 = min(p[1] for p in pts), max(p[1] for p in pts); fc = g.n("ShaderNodeFloatCurve"); cm = fc.mapping; c = cm.curves[0]; q = sorted(((p[0] - v0)/(v1 - v0), (p[1] - o0)/max(o1 - o0, 1e-6)) for p in pts)
    c.points[0].location = q[0]; c.points[1].location = q[-1]
    for p in q[1:-1]: c.points.new(*p)
    cm.update(); g.k(g.rng(v, v0, v1), fc.inputs["Value"]); return g.math("MULTIPLY_ADD", fc.outputs[0], o1 - o0, o0)
def step(g, v, w=.0009): return g.rng(v, -w, w)                    # inside where v > 0
def band(g, v, a, b): return g.math("MULTIPLY", step(g, g.math("SUBTRACT", v, a)), step(g, g.math("SUBTRACT", b, v)))
def geo(g): q = g.n("ShaderNodeNewGeometry"); vt = g.n("ShaderNodeVectorTransform", vector_type="NORMAL", convert_from="WORLD", convert_to="OBJECT"); g.k(q.outputs["Normal"], vt.inputs[0]); s = g.n("ShaderNodeSeparateXYZ"); g.k(vt.outputs[0], s.inputs[0]); return s.outputs[0], s.outputs[1], s.outputs[2]
def stripes(g, x, y, z, side=True, crown=True, where=None):        # -> colour, mask, metal, rough
    ax = g.math("ABSOLUTE", x); flow = g.rng(y, 2.6, -1.0, .30, 1.); candy = g.mix(flow, CLO, CHI); S = []
    if side:
        up = curve(g, y, [(-2.40, .985), (-1.90, .995), (-1.35, .955), (-.80, .850), (-.20, .705), (.40, .550), (.90, .410), (1.12, .318), (1.32, .245)]); lo = curve(g, y, [(-2.40, .925), (-1.90, .880), (-1.35, .795), (-.80, .660), (-.20, .505), (.40, .372), (.90, .275), (1.12, .240), (1.32, .2445)]); xi = curve(g, y, [(-2.4, .60), (-1.6, .70), (-.9, .78), (.2, .70), (1.4, .60)])
        s = g.math("MINIMUM", g.math("MULTIPLY", g.math("MINIMUM", g.math("SUBTRACT", z, lo), g.math("SUBTRACT", up, z)), .94), g.math("SUBTRACT", ax, xi)); on = step(g, g.math("SUBTRACT", 1.32, y))
        bw = curve(g, y, [(-2.10, .0), (-1.4, .040), (-.6, .072), (.3, .055), (.9, .022), (1.15, .0)]); d = g.math("SUBTRACT", g.math("SUBTRACT", lo, .026), z); sb = g.math("MINIMUM", g.math("MINIMUM", d, g.math("SUBTRACT", bw, d)), g.math("SUBTRACT", ax, xi)); S.append((s, on, sb, bw, d))
    if crown:
        w = curve(g, y, [(-2.40, .095), (-1.90, .115), (-.60, .165), (.50, .205), (1.40, .220), (1.90, .165), (2.25, .085), (2.45, .055)]); s3 = g.math("SUBTRACT", w, ax)
    c, m, me, r = (.5, .5, .5), 0., 0., .3
    def over(mask, col, metal, rough):
        nonlocal c, m, me, r
        c = g.mix(mask, c, col); m = g.math("MAXIMUM", m, mask) if hasattr(m, "links") else mask; me = fmix(g, mask, me, metal); r = fmix(g, mask, r, rough)
    if side:
        s, on, sb, bw, d = S[0]; M = lambda q: g.math("MULTIPLY", q, on)
        over(M(band(g, sb, -.0045, .0)), INK, 0., .3); over(M(step(g, sb)), SILVER, 1., .30); over(M(g.math("MULTIPLY", step(g, sb), step(g, g.math("SUBTRACT", .0016, g.math("ABSOLUTE", g.math("SUBTRACT", d, g.math("MULTIPLY", bw, .5))))))), GOLD, 1., .22)
        over(M(band(g, s, -.0205, -.0165)), CLO, 1., .28); over(M(band(g, s, -.0075, .0)), INK, 0., .3); over(M(step(g, s)), candy, .92, .27)
    if crown:
        k = where if where is not None else 1.; M = lambda q: g.math("MULTIPLY", q, k)
        over(M(band(g, s3, -.0215, -.0175)), CLO, 1., .28); over(M(band(g, s3, -.0170, -.0080)), PEARL, .4, .3); over(M(band(g, s3, -.0080, .0)), INK, 0., .3); over(M(step(g, s3)), g.mix(g.math("MULTIPLY", step(g, g.math("SUBTRACT", g.math("MULTIPLY", w, .30), ax)), .55), CHI, CLO), .92, .27)
    return c, m, me, r
def decals(g, x, y, z, nx, ny, nz, L):                            # list of (file, view, centre, size) -> colour, alpha
    c, al = None, None
    for f, view, (u0, v0), (w, h) in L:
        sg = {"left": -1, "right": 1, "rear": 1, "front": -1, "toprear": 1, "topfront": -1}[view]; hu, hv = {"left": (y, z), "right": (y, z), "rear": (x, z), "front": (x, z), "toprear": (x, y), "topfront": (x, y)}[view]; u = g.math("MULTIPLY_ADD", g.math("SUBTRACT", hu, u0), sg/w, .5); v = g.math("MULTIPLY_ADD", g.math("SUBTRACT", hv, v0), (sg if view.startswith("top") else 1)/h, .5); cb = g.n("ShaderNodeCombineXYZ"); g.k(u, cb.inputs[0]); g.k(v, cb.inputs[1]); im = g.img(f"{W}/tex/{f}.png", vec=cb.outputs[0], ext="CLIP"); im.interpolation = "Cubic"
        where = {"left": lambda: g.math("MULTIPLY", g.math("LESS_THAN", x, -.3), g.math("LESS_THAN", nx, -.30)), "right": lambda: g.math("MULTIPLY", g.math("GREATER_THAN", x, .3), g.math("GREATER_THAN", nx, .30)), "rear": lambda: g.math("MULTIPLY", g.math("LESS_THAN", y, -1.5), g.math("LESS_THAN", ny, -.30)), "front": lambda: g.math("MULTIPLY", g.math("GREATER_THAN", y, 1.5), g.math("GREATER_THAN", ny, .25)), "toprear": lambda: g.math("MULTIPLY", g.math("GREATER_THAN", nz, .35), g.math("GREATER_THAN", z, .90)), "topfront": lambda: g.math("GREATER_THAN", nz, .35)}[view]()
        q = g.math("MULTIPLY", im.outputs[1], where); c = g.mix(q, c if c is not None else (.5, .5, .5), im.outputs[0]) if c is not None else im.outputs[0]; al = g.math("MAXIMUM", al, q) if al is not None else q
    return c, al
def weather(g, b, amount=1., beads=1., earth=1., soil=1.):         # road film, wet, water beads, earth; on top of whatever is there
    p, x, y, z = g.obj(); nx, ny, nz = geo(g); ax = g.math("ABSOLUTE", x)
    n1 = g.noise(p, 4.2, 7, .62, (1, .45, 1)); n3 = g.noise(p, 24, 4, .6, (1, .16, 1)); low = g.math("MULTIPLY", g.math("POWER", g.rng(z, .72, .10), 1.9), g.math("MULTIPLY", g.rng(n1, .25, .80, .30, 1.15), g.rng(n3, .30, .70, .70, 1.25)))
    wh = g.math("MULTIPLY", g.math("MAXIMUM", g.math("MULTIPLY", g.rng(y, .98, .10), g.rng(y, 1.02, .98)) if False else g.math("MULTIPLY", g.math("LESS_THAN", y, 1.02), g.rng(y, -.05, .98)), g.rng(y, -1.66, -1.76)), g.math("MULTIPLY", g.rng(z, .74, .28), g.rng(g.noise(p, 9, 7, .66, (1, .5, 1)), .36, .70, .05, .62))); veil = g.math("MULTIPLY", g.rng(y, -1.75, -2.2, 0, .10), g.rng(n3, .3, .7, .4, 1.3)); fr_ = g.math("MULTIPLY", g.rng(y, 1.9, 2.4, 0, .09), g.rng(n3, .3, .7, .3, 1.3)); sp = g.math("MULTIPLY", g.math("MULTIPLY", g.rng(g.noise(p, 480, 2), .66, .74, 0, .6), g.rng(g.noise(p, 150, 3), .45, .62)), g.math("POWER", g.rng(z, .78, .20), 1.5))
    f = g.math("MULTIPLY", g.math("ADD", g.math("ADD", g.math("ADD", g.math("MULTIPLY", low, .85), wh), g.math("ADD", veil, fr_)), sp), amount*soil, clamp=True); we = g.math("MULTIPLY", g.rng(z, .60, .15), g.rng(g.noise(p, 7.5, 5, .6, (1, .5, .4)), .36, .62))
    put(g, b, "Base Color", g.mix(g.math("MULTIPLY", we, g.math("MULTIPLY", f, .5)), g.mix(f, get(g, b, "Base Color"), DIRT), (.018, .016, .014))); put(g, b, "Roughness", g.math("ADD", get(g, b, "Roughness"), g.math("MULTIPLY", f, .42), clamp=True)); put(g, b, "Metallic", g.math("MULTIPLY", get(g, b, "Metallic"), g.math("SUBTRACT", 1., f)))
    cw = g.math("MAXIMUM", g.math("MULTIPLY", get(g, b, "Coat Weight"), g.rng(f, 0, .8, 1., .12)), g.math("MULTIPLY", we, .9)); cr = g.math("MULTIPLY", g.math("ADD", get(g, b, "Coat Roughness"), g.math("MULTIPLY", f, .30)), g.rng(we, 0, 1, 1., .4))
    if beads:                                                     # drops: spherical caps on a Voronoi raster, two sizes; none where dirt is thick
        hs = None
        for sc_, seed, keep in ((118, 0., .42), (300, 7.3, .50)):
            mp = g.n("ShaderNodeMapping"); mp.inputs["Location"].default_value = (seed, seed, seed); g.k(p, mp.inputs[0]); vo = g.n("ShaderNodeTexVoronoi"); g.k(mp.outputs[0], vo.inputs["Vector"]); vo.inputs["Scale"].default_value = sc_; se = g.n("ShaderNodeSeparateColor"); g.k(vo.outputs["Color"], se.inputs[0]); r = g.math("MULTIPLY", g.math("MULTIPLY_ADD", g.math("MULTIPLY", se.outputs[0], se.outputs[0]), .30, .14), g.math("GREATER_THAN", se.outputs[1], 1 - keep)); q = g.math("DIVIDE", vo.outputs["Distance"], g.math("MAXIMUM", r, .001)); cap = g.math("MULTIPLY", g.math("SQRT", g.math("MAXIMUM", g.math("SUBTRACT", 1., g.math("MULTIPLY", q, q)), 0.)), g.math("DIVIDE", r, sc_*2.6)); hs = g.math("MAXIMUM", hs, cap) if hs is not None else cap
        hs = g.math("MULTIPLY", hs, g.math("MULTIPLY", g.rng(f, .30, .12), g.rng(g.noise(p, 3.2, 3), .38, .55)))
        bp = g.n("ShaderNodeBump"); bp.inputs["Strength"].default_value = 1.; bp.inputs["Distance"].default_value = float(beads); g.k(hs, bp.inputs["Height"]); o = b.inputs["Coat Normal"]
        if o.is_linked: g.k(o.links[0].from_socket, bp.inputs["Normal"])
        g.k(bp.outputs[0], o); dr = g.math("GREATER_THAN", hs, 1e-6); cr = fmix(g, dr, cr, .02)
    if earth:
        e, fm, th = mudmask(g, p, x, y, z, nx, ny, nz); fm = g.math("MULTIPLY", fm, earth, clamp=True); e = g.math("MULTIPLY", e, earth, clamp=True); haze = g.math("MULTIPLY", fm, g.rng(g.noise(p, 9, 6, .6, (1, .4, 1)), .25, .75, .25, .95)); put(g, b, "Base Color", g.mix(e, g.mix(haze, get(g, b, "Base Color"), (.115, .085, .056)), g.mix(g.math("ADD", g.math("MULTIPLY", th, .45), g.math("MULTIPLY", g.noise(p, 45, 5, .6), .55)), (.105, .073, .047), (.030, .020, .013)))); k = g.math("MAXIMUM", e, g.math("MULTIPLY", haze, .8)); put(g, b, "Roughness", fmix(g, k, get(g, b, "Roughness"), .82)); put(g, b, "Metallic", g.math("MULTIPLY", get(g, b, "Metallic"), g.math("SUBTRACT", 1., k))); cw = g.math("MULTIPLY", cw, g.rng(k, 0, 1, 1., .04)); eb = g.n("ShaderNodeBump"); eb.inputs["Strength"].default_value = 1.; eb.inputs["Distance"].default_value = .0045; g.k(g.math("MULTIPLY", e, g.math("ADD", th, g.math("MULTIPLY", g.noise(p, 260, 3), .25))), eb.inputs["Height"]); i = b.inputs["Normal"]
        if i.is_linked: g.k(i.links[0].from_socket, eb.inputs["Normal"])
        g.k(eb.outputs[0], i)
    put(g, b, "Coat Weight", cw); put(g, b, "Coat Roughness", cr)
SIDE = lambda s: [("door", s, (.42, .478), (.40, .40)), ("ghost_k", s, (-1.78, .6625), (.115, .1073)), ("prized_dl", s, (.105, .6855), (.19, .10)) if s == "left" else ("prized_dr", s, (.118, .683), (.19, .10)), ("tech1", s, (1.92, .392), (.20, .15)), ("racing_k", s, (.02, .222), (.98, .0588))]
def dress(num="59", rain_z=.2):
    M = bpy.data.materials
    def m(n): q = M.get(n) or M.new(n); q.use_nodes = True; return q
    def simple(n, w=None, **k): g = G(m(n)); b = g.bsdf(**k); g.b = b; (weather(g, b, **w) if w else None); return g, b
    # ---- paint: pearl over flakes, two layers, then stripes, lettering, weather
    g = G(m("EX_PAINT")); p, x, y, z = g.obj(); nx, ny, nz = geo(g); vo = g.n("ShaderNodeTexVoronoi"); g.k(p, vo.inputs["Vector"]); vo.inputs["Scale"].default_value = 2600; c = g.mix(.055, PEARL, vo.outputs["Color"]); fl = g.n("ShaderNodeLayerWeight"); fl.inputs[0].default_value = .35; c = g.mix(g.math("MULTIPLY", g.math("POWER", fl.outputs["Facing"], 1.8), .42), c, (.20, .215, .24)); b = g.bsdf(Base_Color=c, Metallic=.45, Roughness=.30, Coat_Weight=1., Coat_Roughness=.025, Coat_IOR=1.5)
    c, a, me, r = stripes(g, x, y, z); lay(g, b, a, c, me, r); c, a = decals(g, x, y, z, nx, ny, nz, SIDE("left") + SIDE("right") + [("nose", "topfront", (-.40, 1.80), (.34, .27)), ("prized_k", "topfront", (.461, 1.80), (.42, .147)), ("ghost_w", "topfront", (0, 1.98), (.16, .149)), ("arrow", "front", (-.52, .40), (.075, .09))]); lay(g, b, a, c, 0., .32); op = g.n("ShaderNodeBump"); op.inputs["Strength"].default_value = .03; op.inputs["Distance"].default_value = .0004; g.k(g.noise(p, 420, 1.5), op.inputs["Height"]); g.k(op.outputs[0], b.inputs["Coat Normal"]); weather(g, b, 1., 1., 1.)
    # ---- the cockpit's own carbon, crown stripe over the roof, lettering, weather
    g = H(m("EX_CARBON")); b = g.b; p, x, y, z = g.obj(); nx, ny, nz = geo(g); roof = g.math("MULTIPLY", g.math("MULTIPLY", g.rng(z, .955, .965), g.rng(nz, .3, .5)), g.math("MULTIPLY", g.rng(y, -.70, -.69), g.rng(y, .62, .61))); c, a, me, r = stripes(g, x, y, z, side=False, where=roof); lay(g, b, a, c, me, r, 1., .03, True); c, a = decals(g, x, y, z, nx, ny, nz, [("roof", "toprear", (0, -.10), (.74, .60)), ("hudware_wing", "toprear", (0, -2.288), (.80, .20))]); lay(g, b, a, c, 0., .32, 1., .04, True); ax = g.math("ABSOLUTE", x); pil = g.math("MULTIPLY", g.math("MULTIPLY", g.math("GREATER_THAN", y, .30), g.math("GREATER_THAN", z, .70)), g.math("MULTIPLY", g.math("GREATER_THAN", ax, .57), g.math("LESS_THAN", ax, 1.30))); lay(g, b, pil, (.0075, .0075, .0080), 0., .56, .16, .28, True); b.inputs["Specular IOR Level"].default_value if b.inputs["Specular IOR Level"].is_linked else put(g, b, "Specular IOR Level", fmix(g, pil, get(g, b, "Specular IOR Level"), .30)); weather(g, b, 1., 1., 1.)                     # windscreen frame: satin black (the weave broke up into teeth there)
    simple("EX_WIPER", dict(amount=.55, beads=0, earth=.7), Base_Color=(.0125, .0125, .0132), Roughness=.50, Coat_Weight=.35, Coat_Roughness=.16)
    for n in ("EX_DARKMETAL", "EX_PLASTIC", "EX_CHROME", "EX_PIANO", "EX_ALU"): g = H(m(n)); (weather(g, g.b, .8, 0, .8) if g.b else None)
    # ---- wheels
    def wheel(n, col, metal, rough, coat=.4, d=.45): g = G(m(n)); p = g.obj()[0]; dd = g.rng(g.noise(p, 13, 5), .35, .75, .04, d); g.bsdf(Base_Color=g.mix(dd, col, (.046, .041, .036)), Metallic=g.math("MULTIPLY", g.math("SUBTRACT", 1., dd), metal), Roughness=g.math("ADD", g.math("MULTIPLY", dd, .35), rough), Coat_Weight=coat, Coat_Roughness=.05)
    wheel("EX_RIM", (.028, .028, .030), .7, .26); wheel("EX_RIMLIP", (.50, .505, .52), 1., .24, .3); wheel("EX_SCREW", (.62, .60, .56), 1., .28, 0., .25); wheel("EX_NUT", (.80, .070, .008), .8, .25, .6, .15); wheel("EX_CALIPER", (.74, .055, .008), .3, .30, 1., .30); simple("EX_CARBON2", Base_Color=(.016, .016, .018), Roughness=.4, Coat_Weight=.5)
    g = G(m("EX_DISC")); p, x, y, z = g.obj(); rr = g.math("SQRT", g.math("ADD", g.math("MULTIPLY", y, y), g.math("MULTIPLY", z, z))); g.bsdf(Base_Color=(.30, .295, .29), Metallic=1., Roughness=g.math("MULTIPLY_ADD", g.math("SINE", g.math("MULTIPLY", rr, 5200)), .05, .27))
    if M.get("R2_TYRE"): M.remove(M["EX_TYRE"]) if M.get("EX_TYRE") and M["EX_TYRE"].users == 0 else None; pass
    import reel_parts as RP; RP.tyre_material(G, m("EX_TYRE"), os.path.expanduser("~/ring/lead_r2/tex/A/tyre.png"))
    # ---- lamps
    at = lambda g, n: (lambda q: q.outputs["Fac"])(g.n("ShaderNodeAttribute", attribute_type="VIEW_LAYER", attribute_name=n))
    g = G(m("EX_DRL")); g.bsdf(Base_Color=(.8, .8, .8), Roughness=.3, Emission_Color=(.86, .94, 1.), Emission_Strength=g.math("MULTIPLY", at(g, "ego_head"), 16.)); g = G(m("EX_PROJECTOR")); lw = g.n("ShaderNodeLayerWeight"); lw.inputs[0].default_value = .5; g.bsdf(Base_Color=(.05, .05, .055), Roughness=.05, Coat_Weight=1., Emission_Color=(.92, .96, 1.), Emission_Strength=g.math("MULTIPLY", at(g, "ego_head"), g.rng(lw.outputs["Facing"], .55, .05, .1, 9.)))
    g = G(m("EX_TAIL")); g.bsdf(Base_Color=(.24, .004, .004), Roughness=.25, Coat_Weight=1., Emission_Color=(1, .010, .003), Emission_Strength=g.math("ADD", g.math("MULTIPLY", at(g, "ego_tail"), 1.6), g.math("MULTIPLY", at(g, "ego_brake"), 6.))); simple("EX_TAILDARK", Base_Color=(.22, .012, .006), Roughness=.2, Coat_Weight=1.); simple("EX_MARKER", Base_Color=(.35, .05, .008), Roughness=.2, Coat_Weight=1.)
    g = G(m("EX_LAMPGLASS")); t = g.n("ShaderNodeBsdfTransparent"); t.inputs[0].default_value = (.93, .94, .95, 1); gl = g.n("ShaderNodeBsdfGlossy"); gl.inputs["Roughness"].default_value = .02; fr = g.n("ShaderNodeFresnel"); fr.inputs[0].default_value = 1.45; q = g.n("ShaderNodeMixShader"); g.k(fr.outputs[0], q.inputs[0]); g.k(t.outputs[0], q.inputs[1]); g.k(gl.outputs[0], q.inputs[2]); p, x, y, z = g.obj(); nx, ny, nz = geo(g); e, fm, th = mudmask(g, p, x, y, z, nx, ny, nz); df = g.n("ShaderNodeBsdfDiffuse"); df.inputs[0].default_value = (.070, .048, .031, 1); q2 = g.n("ShaderNodeMixShader"); g.k(g.math("MAXIMUM", e, g.math("MULTIPLY", fm, .35)), q2.inputs[0]); g.k(q.outputs[0], q2.inputs[1]); g.k(df.outputs[0], q2.inputs[2]); g.k(q2.outputs[0], g.out.inputs[0])
    g = G(m("EX_RAINLED")); p, x, y, z = g.obj(); u = g.math("SUBTRACT", g.math("FRACT", g.math("MULTIPLY", g.math("ADD", x, 5.), 1/.011)), .5); v = g.math("SUBTRACT", g.math("FRACT", g.math("MULTIPLY", g.math("SUBTRACT", z, rain_z), 1/.01067)), .5); led = g.rng(g.math("SQRT", g.math("ADD", g.math("MULTIPLY", u, u), g.math("MULTIPLY", v, v))), .46, .22, .10, 1., True); g.bsdf(Base_Color=g.mix(led, (.050, .002, .002), (.30, .016, .014)), Roughness=.22, Coat_Weight=1., Emission_Color=(1, .006, .003), Emission_Strength=g.math("MULTIPLY", g.math("MULTIPLY", led, at(g, "ego_rain")), 8.5))
    # ---- the rest
    g = G(m("EX_TITAN")); p, x, y, z = g.obj(); cr = g.n("ShaderNodeValToRGB"); g.k(g.math("ADD", g.rng(y, -2.29, -2.02), g.math("MULTIPLY", g.noise(p, 14, 3), .12)), cr.inputs[0]); e = cr.color_ramp.elements; e[0].position, e[0].color = .10, (.17, .11, .07, 1); e[1].position, e[1].color = .85, (.34, .31, .28, 1)
    for q, c in ((.30, (.32, .19, .09, 1)), (.45, (.17, .11, .22, 1)), (.60, (.17, .22, .33, 1))): k = e.new(q); k.color = c
    b = g.bsdf(Base_Color=cr.outputs[0], Metallic=1., Roughness=.26)
    simple("EX_ENGINE", Base_Color=(.035, .035, .037), Metallic=.4, Roughness=.55); simple("EX_BLACK", dict(amount=.5, beads=1., earth=0), Base_Color=(.011, .011, .012), Roughness=.42); simple("EX_STEEL", Base_Color=(.55, .55, .56), Metallic=1., Roughness=.30); simple("EX_TOW", dict(amount=.8, beads=0, earth=0), Base_Color=(.66, .035, .010), Roughness=.75)
    g = G(m("EX_PANEL")); b = g.bsdf(Base_Color=g.img(W + "/tex/board.png", "UVMap").outputs[0], Roughness=.42, Coat_Weight=.3, Coat_Roughness=.1); weather(g, b, .4, 1., 0)
