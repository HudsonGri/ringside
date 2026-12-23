"""Reel shot S5: the helmet alone in a black studio. 120 pictures at 25 fps, cut to 125 beats a minute = 12 pictures a beat:
  1 the parts hang apart as wireframe and snap home: 7 lining, 13 eye port seal, 16 spoiler, 19 visor, 22 vent sleeves and tear-off, 25 all screws, and everything is clay   25 the big softbox flares (brightest moment of the clay), then 28 edge lamps, 31 visor front, 34 lower rear and fill
  37 carbon (stands alone 43-49)   49 base coat (53-55)   55 candy orange   61 chrome, gold, visor mirror, decals, and the clear coat right behind them, all done at 67   67-88 the finished helmet, one slow line of light runs forward over chrome and gold   88-97 dive   97 macro slide; 103 106 two clicks of the pivot screw, 112 116 the flake flashes
blender -b -P reel_helmet.py -- save=scenes/reel_helmet.blend [res=4096|8192] [macro=DIR of the high-resolution crops]
Everything is keyed in the file (one camera, no cuts, animated shutter); nothing outside it is needed to render frames 1 to 120."""
import bpy, sys, os, math, numpy as np
sys.path.insert(0, os.path.expanduser("~/ring/scripts")); import lib_ring as L, helmet_paint as HP
from mathutils import Matrix, Vector, Euler
a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--")+1:] if "=" in q); R = L.R; S = .0079; RES = a.get("res", "4096"); W = R + "/reel_helmet"; FM = R + "/out/helmet"; SM = f"{W}/maps/{RES}"; OP = FM + "/helmet-opacity.tga"; LAST = 120; SWITCH = 94; LOCK = 97        # up to SWITCH the helmet with all its paint stages, from there on (in the middle of the dive) its twin with the macro maps
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; sc.frame_start, sc.frame_end = 1, LAST; sc.render.fps = 25
def ss(x): x = min(max(x, 0.0), 1.0); return x*x*(3 - 2*x)
def ss5(x): x = min(max(x, 0.0), 1.0); return x*x*x*(x*(6*x - 15) + 10)
# ================================================================ geometry
KM = Matrix(((-S, 0, 0, 0), (0, 0, S, 0), (0, S, 0, 0), (0, 0, 0, 1)))                                    # kit (x, y up, z front) -> metres, +Y forward
DROP = ("ped_rear_legacy", "ped_ear", "front_spoiler", "hans_shell", "hans_pad", "hans_connect", "hans_screw", "hans_strip", "hans_fast") + (() if a.get("top", "0") == "1" else ("ped_top",))
def load(path, sub):
    old = set(bpy.data.objects); bpy.ops.wm.obj_import(filepath=path, forward_axis="Y", up_axis="Z"); out = []
    for o in [q for q in bpy.data.objects if q not in old]:
        if o.type != "MESH" or o.name.split(".")[0].startswith(DROP): bpy.data.objects.remove(o); continue
        o.data.transform(KM @ o.matrix_world); o.matrix_world = Matrix.Identity(4); o.data.polygons.foreach_set("use_smooth", np.ones(len(o.data.polygons), bool)); out.append(o)
    return out
# ---- wireframe: the kit's own control cage, subdivided twice as it is meant to be; lines of the cage are kept brighter than the lines between
def wires():
    from mathutils.bvhtree import BVHTree
    res = []; obs = load(W + "/src/kit0.obj", 0)
    for o in obs:
        me = o.data; at = me.attributes.new("cage", "FLOAT", "EDGE"); at.data.foreach_set("value", np.ones(len(me.edges), np.float32)); m = o.modifiers.new("s", "SUBSURF"); m.levels = 2; m.boundary_smooth = "PRESERVE_CORNERS"
    dg = bpy.context.evaluated_depsgraph_get(); STR_ = BVHTree.FromObject(next(o for o in obs if o.name.split(".")[0] == "visor_sticker"), dg)
    for o in obs:
        k = o.name.split(".")[0]; e = o.evaluated_get(dg); me = e.to_mesh(); n = len(me.vertices); v, nn = np.empty(n*3, np.float32), np.empty(n*3, np.float32); me.vertices.foreach_get("co", v); me.vertex_normals.foreach_get("vector", nn); v, nn = v.reshape(-1, 3), nn.reshape(-1, 3); ed = np.empty(len(me.edges)*2, np.int32); me.edges.foreach_get("vertices", ed); ed = ed.reshape(-1, 2); c = np.zeros(len(me.edges), np.float32)
        if "cage" in me.attributes: me.attributes["cage"].data.foreach_get("value", c)
        if k == "visor_glass": keep = np.array([(STR_.find_nearest(Vector(q))[3] or 1) > .0014 for q in (v[ed[:, 0]] + v[ed[:, 1]])/2]); ed, c = ed[keep], c[keep]             # no lines of the visor under its sticker
        big = k in ("helmet_shell", "ped_rear_2020", "visor_glass", "visor_tearoff", "helmet_shell_padding"); P = (v + nn*.00014)[ed]; cg = np.where(c > .5, 1.0 if big else .55, .30 if big else .10).astype(np.float32)*(.45 if k == "helmet_shell_padding" else 1); wide_ = c > .5; m = len(ed); e.to_mesh_clear()
        cu = bpy.data.hair_curves.new("WIRE_" + k); cu.add_curves([2]*m); cu.attributes["position"].data.foreach_set("vector", P.reshape(-1).astype(np.float32)); r = cu.attributes.get("radius") or cu.attributes.new("radius", "FLOAT", "POINT"); r.data.foreach_set("value", np.repeat(np.where(wide_, .00010, .000055), 2).astype(np.float32)); q = cu.attributes.new("sn", "FLOAT_VECTOR", "POINT"); q.data.foreach_set("vector", nn[ed].reshape(-1).astype(np.float32)); q = cu.attributes.new("cage", "FLOAT", "POINT"); q.data.foreach_set("value", np.repeat(cg, 2)); w = bpy.data.objects.new("WIRE_" + k, cu); sc.collection.objects.link(w); w["flash"] = 0.0; res.append(w)
    for o in obs: bpy.data.objects.remove(o)
    print("wires", len(res), sum(len(w.data.curves) for w in res)); return res
def turned(ps):                                                     # lathe marks: rings round the axis of every screw and post
    for o in ps:
        if not HP.kit(o).startswith(("visor_axis", "visor_stop", "hans_conn", "padding_screw")): continue
        v = np.empty(len(o.data.vertices)*3, np.float32); o.data.vertices.foreach_get("co", v); v = v.reshape(-1, 3); c = (v.max(0) + v.min(0))/2; at = o.data.attributes.new("rc", "FLOAT", "POINT"); at.data.foreach_set("value", np.hypot(v[:, 1] - c[1], v[:, 2] - c[2]).astype(np.float32))
    for nm, col, ro in (("HP77_PIVOT", (.40, .39, .38), .25), ("HP77_STEEL", (.34, .335, .33), .27)):
        nt = bpy.data.materials[nm].node_tree; p = next(q for q in nt.nodes if q.type == "BSDF_PRINCIPLED"); at = nt.nodes.new("ShaderNodeAttribute"); at.attribute_name = "rc"; n = nt.nodes.new("ShaderNodeTexNoise"); n.noise_dimensions = "1D"; n.inputs["Scale"].default_value = 7000; n.inputs["Detail"].default_value = 3; nt.links.new(at.outputs["Fac"], n.inputs["W"]); b = nt.nodes.new("ShaderNodeBump"); b.inputs["Distance"].default_value = .000014; b.inputs["Strength"].default_value = .7; nt.links.new(n.outputs[0], b.inputs["Height"])
        if p.inputs["Normal"].is_linked: nt.links.new(p.inputs["Normal"].links[0].from_socket, b.inputs["Normal"])
        nt.links.new(b.outputs[0], p.inputs["Normal"]); m = nt.nodes.new("ShaderNodeMath"); m.operation = "MULTIPLY"; nt.links.new(p.inputs["Roughness"].links[0].from_socket, m.inputs[0]); m.inputs[1].default_value = ro/(.40 if nm == "HP77_PIVOT" else .44); nt.links.new(m.outputs[0], p.inputs["Roughness"]); x = nt.nodes.new("ShaderNodeMix"); x.data_type = "RGBA"; x.blend_type = "MULTIPLY"; x.inputs[0].default_value = 1; s = p.inputs["Base Color"]; k = 1.8 if nm == "HP77_PIVOT" else 2.8; nt.links.new(s.links[0].from_socket, x.inputs[6]); x.inputs[7].default_value = (k, k*.99, k*.975, 1); nt.links.new(x.outputs[2], s)
def backs(mt):                                                     # the inside of painted parts is bare, dull laminate
    nt = mt.node_tree; o = next(q for q in nt.nodes if q.type == "OUTPUT_MATERIAL"); cut = o.inputs[0].links[0].from_node; body = cut.inputs[2].links[0].from_socket; g = nt.nodes.new("ShaderNodeNewGeometry"); k = nt.nodes.new("ShaderNodeBsdfPrincipled"); k.inputs["Base Color"].default_value = (.016, .016, .017, 1); k.inputs["Roughness"].default_value = .55; x = nt.nodes.new("ShaderNodeMixShader"); nt.links.new(g.outputs["Backfacing"], x.inputs[0]); nt.links.new(body, x.inputs[1]); nt.links.new(k.outputs[0], x.inputs[2]); nt.links.new(x.outputs[0], cut.inputs[2])
def helmet(rig, px):
    ps = load(W + "/src/kit.obj", 1); sm = {}
    for o in ps:
        o.parent = rig
        if o.name.split(".")[0] in ("helmet_shell", "visor_glass", "ped_rear_2020"): q = o.modifiers.new("s", "SUBSURF"); q.levels, q.render_levels, q.uv_smooth = 0, 1, "PRESERVE_BOUNDARIES"
    HP.apply(ps, FM, res=int(RES), opacity=OP, px=px, visor_kind="fire", extra=True, pack=False, fill=0); ps += [o for o in bpy.data.objects if o.name.startswith("DRV_antifog")]
    for o in ps:
        if HP.kit(o).startswith("ped_"): o.hide_render = False
    backs(bpy.data.materials["HP77_PAINT"]); turned(ps); MT = bpy.data.materials; DEF = dict(rubberMat=HP.plain("HP77_RUBBER", (.018, .018, .019), .55), airIntakeMat=HP.plain("HP77_DUCT", (.012, .012, .013), .38), hardPlasticMat=MT.get("HP77_POLY") or HP.plain("HP77_POLY", (.024, .024, .026), .36), insideMat=cloth(), pedTrnspMat=HP.clear("HP77_CLEAR", (.93, .945, .95), .05, dust=.006))
    for o in ps:
        for s in o.material_slots:
            k = s.material.name.split(".")[0] if s.material else ""
            if k in DEF: s.material = DEF[k]
    return ps
def cloth():                                                        # brushed dark knit for the lining
    t = HP.T("HP77_LINING"); k = t.n("TexCoord").outputs["Object"]; w1 = t.n("TexWave", wave_type="BANDS", bands_direction="DIAGONAL"); t.l(k, w1.inputs["Vector"]); w1.inputs["Scale"].default_value = 420; w1.inputs["Distortion"].default_value = 1.2; f = t.n("TexNoise"); t.l(k, f.inputs["Vector"]); f.inputs["Scale"].default_value = 900; f.inputs["Detail"].default_value = 3
    big = t.n("TexNoise"); t.l(k, big.inputs["Vector"]); big.inputs["Scale"].default_value = 26; t.i(t.p, Base_Color=t.mix(f.outputs[0], (.016, .016, .018), (.042, .042, .046)), Roughness=.95, Sheen_Weight=.12, Sheen_Roughness=.4, Normal=t.bump(big.outputs[0], .0016, .5, t.bump(t.mt("ADD", w1.outputs[0], t.mt("MULTIPLY", f.outputs[0], .8)), .00025, .8))); return t.m
RIGB = bpy.data.objects.new("RIG_MACRO", None); sc.collection.objects.link(RIGB); os.environ["HELMK"] = a.get("wearb", "1.0"); partsB = helmet(RIGB, float(a.get("pxb", .035))); os.environ["HELMK"] = a.get("wear", "-.6")
def crop_in(mt, name):                                              # the macro reads a crop of the maps at four times the resolution where the window has one
    import json
    f = f"{W}/maps/crop/{name}"
    if not os.path.exists(f + ".json"): print("no crop", name); return
    j = json.load(open(f + ".json")); nt = mt.node_tree; N, Lk = nt.nodes.new, nt.links.new; uv = N("ShaderNodeTexCoord").outputs["UV"]; mp = N("ShaderNodeMapping"); mp.vector_type = "POINT"; k = 1/j["size"]; mp.inputs["Scale"].default_value = (k, k, 1); mp.inputs["Location"].default_value = (-j["u0"]*k, -(1 - j["v0"] - j["size"])*k, 0); Lk(uv, mp.inputs[0])
    k_ = N("ShaderNodeTexImage"); k_.image = bpy.data.images.load(f + "_mask.png", check_existing=True); k_.image.colorspace_settings.name = "Non-Color"; k_.extension = "CLIP"; Lk(mp.outputs[0], k_.inputs[0]); ins = k_.outputs[0]
    for t in [q for q in nt.nodes if q.type == "TEX_IMAGE" and q.image and q.image.name.split(".")[0] in ("hp77_base", "hp77_mrf", "hp77_hcx", "hp77_use")]:
        im = bpy.data.images.load(f"{f}_{t.image.name.split('.')[0][5:]}.png", check_existing=True); im.colorspace_settings.name = t.image.colorspace_settings.name; im.alpha_mode = t.image.alpha_mode; n = N("ShaderNodeTexImage"); n.image = im; n.extension = "EXTEND"; Lk(mp.outputs[0], n.inputs[0])
        for s, ty in ((0, "RGBA"), (1, "FLOAT")):
            ls = list(t.outputs[s].links)
            if not ls: continue
            x = N("ShaderNodeMix"); x.data_type = ty; Lk(ins, x.inputs[0]); i0, i1, o_ = (6, 7, 2) if ty == "RGBA" else (2, 3, 0)
            for l in ls: Lk(x.outputs[o_], l.to_socket)
            Lk(t.outputs[s], x.inputs[i0]); Lk(n.outputs[s], x.inputs[i1])
    print("crop in", mt.name, name, j)
KCHIP = .86 - .07*float(a.get("wear", "-.6"))
def no_chips(mt):
    q = [n for n in mt.node_tree.nodes if n.type == "MATH" and n.operation == "GREATER_THAN" and not n.inputs[1].is_linked and abs(n.inputs[1].default_value - KCHIP) < 1e-5]; assert len(q) == 1, len(q); q[0].inputs[1].default_value = 2.0
crop_in(bpy.data.materials["HP77_PAINT"], "flank"); crop_in(bpy.data.materials["HP77_PAINT"], "strip"); crop_in(bpy.data.materials["HP77_VISOR"], "glass")
for o in partsB: o.name = "MACRO_" + HP.kit(o)
for m in list(bpy.data.materials):
    if m.name.startswith("HP77_"): m.name = "MACRO_" + m.name
WIRES = wires(); RIG = bpy.data.objects.new("RIG_HELMET", None); sc.collection.objects.link(RIG)
for o in WIRES: o.parent = RIG
parts = helmet(RIG, float(a.get("px", .34))); MT = bpy.data.materials
# ================================================================ the wave: one node group knows how far each layer has come. d = place along the helmet, front +, rear -; the edge leans like the lines of the design
G = bpy.data.node_groups.new("REEL_STAGE", "ShaderNodeTree"); TILT = -.42; EDGE_ON = +.36; EDGE_OFF = -.36
def build_group():
    for k in ("M0", "M1", "M2", "M3", "M4", "M5", "Glow", "Fade", "Pulse"): G.interface.new_socket(k, in_out="OUTPUT", socket_type="NodeSocketFloat")
    N, Lk = G.nodes.new, G.links.new; o = N("NodeGroupOutput"); tc = N("ShaderNodeTexCoord"); sp = N("ShaderNodeSeparateXYZ"); Lk(tc.outputs["Object"], sp.inputs[0])
    def m(op, x, y=None, z=None, cl=False):
        q = N("ShaderNodeMath"); q.operation = op; q.use_clamp = cl
        for i, s in enumerate((x, y, z)):
            if s is None: continue
            if isinstance(s, (int, float)): q.inputs[i].default_value = s
            else: Lk(s, q.inputs[i])
        return q.outputs[0]
    d = m("ADD", sp.outputs[1], m("MULTIPLY", m("SUBTRACT", sp.outputs[2], .21), TILT)); glow = None
    for i in range(6):
        v = N("ShaderNodeValue"); v.name = v.label = f"W{i}"; v.outputs[0].default_value = EDGE_ON; e = m("SUBTRACT", d, v.outputs[0]); Lk(m("DIVIDE", m("ADD", e, .0004), .0008, cl=True), o.inputs[f"M{i}"])
        core = m("EXPONENT", m("MULTIPLY", m("ABSOLUTE", e), -1/.00036)); halo = m("MULTIPLY", m("EXPONENT", m("MULTIPLY", m("ABSOLUTE", e), -1/.007)), .035); q = m("ADD", core, halo); glow = q if glow is None else m("MAXIMUM", glow, q)
        if i == 0: Lk(m("SUBTRACT", 1.0, m("DIVIDE", e, .085, cl=True), cl=True), o.inputs["Fade"])                       # wires die out behind the clay
    v = N("ShaderNodeValue"); v.name = v.label = "WP"; v.outputs[0].default_value = -.5; e = m("DIVIDE", m("SUBTRACT", d, v.outputs[0]), .045); Lk(m("EXPONENT", m("MULTIPLY", m("MULTIPLY", e, e), -1.0)), o.inputs["Pulse"])
    Lk(glow, o.inputs["Glow"])
build_group()
def stage(nt): q = nt.nodes.get("STAGE") or nt.nodes.new("ShaderNodeGroup"); q.node_tree = G; q.name = "STAGE"; return q.outputs
GLOW = (1.0, .66, .34); GLOW_E = float(a.get("glow", 13.0)); CLAY = (.46, .45, .44)
class E:                                                            # editing helper for one material
    def __init__(s, mt): s.nt = mt.node_tree; s.st = stage(s.nt); s.N, s.K = s.nt.nodes.new, s.nt.links.new
    def put(s, q, v):
        if hasattr(v, "links"): s.K(v, q)
        else: q.default_value = (*v, 1.0) if isinstance(v, tuple) and len(v) == 3 and q.type == "RGBA" else v
    def src(s, q): return q.links[0].from_socket if q.is_linked else (tuple(q.default_value) if q.type in ("RGBA", "VECTOR") else q.default_value)
    def m(s, op, *v, cl=False):
        q = s.N("ShaderNodeMath"); q.operation = op; q.use_clamp = cl
        for i, x in enumerate(v): s.put(q.inputs[i], x)
        return q.outputs[0]
    def f(s, t, x, y): q = s.N("ShaderNodeMix"); q.data_type = "FLOAT"; s.put(q.inputs[0], t); s.put(q.inputs[2], x); s.put(q.inputs[3], y); return q.outputs[0]
    def c(s, t, x, y): q = s.N("ShaderNodeMix"); q.data_type = "RGBA"; s.put(q.inputs[0], t); s.put(q.inputs[6], x); s.put(q.inputs[7], y); return q.outputs[2]
    def sh(s, t, x, y): q = s.N("ShaderNodeMixShader"); s.put(q.inputs[0], t); s.K(x, q.inputs[1]); s.K(y, q.inputs[2]); return q.outputs[0]
    def tex(s, path): q = s.N("ShaderNodeTexImage"); q.image = bpy.data.images.load(path, check_existing=True); return q
    def raw(s):                                                     # black body under the wires, then clay; both with the edge light on top
        k = s.N("ShaderNodeBsdfPrincipled"); s.put(k.inputs["Base Color"], s.c(s.st["M0"], (.0012, .0012, .0014), CLAY)); s.put(k.inputs["Roughness"], s.f(s.st["M0"], .32, .62)); s.put(k.inputs["Specular IOR Level"], s.f(s.st["M0"], .10, .35)); return k.outputs[0]
    def glow(s, x): e = s.N("ShaderNodeEmission"); e.inputs[0].default_value = (*GLOW, 1); s.put(e.inputs[1], s.m("MULTIPLY", s.st["Glow"], GLOW_E)); q = s.N("ShaderNodeAddShader"); s.K(x, q.inputs[0]); s.K(e.outputs[0], q.inputs[1]); return q.outputs[0]
def out_of(nt): return next(q for q in nt.nodes if q.type == "OUTPUT_MATERIAL")
def staged(mt, layer="M1", glow=True):                              # any other material of the helmet: black, clay, then its own look with the given layer
    e = E(mt); o = out_of(e.nt); s = o.inputs[0].links[0].from_socket; r = e.sh(e.st[layer], e.raw(), s); e.K(e.glow(r) if glow else r, o.inputs[0])
def paint_stages(mt):
    e = E(mt); nt = e.nt; st = e.st; p = next(q for q in nt.nodes if q.type == "BSDF_PRINCIPLED"); I = p.inputs; o = out_of(nt); cut = o.inputs[0].links[0].from_node; body = cut.inputs[2].links[0].from_socket       # cut = the shell's opening mask
    s2, s3 = (e.tex(f"{SM}/reel_{k}_base.png") for k in ("s2", "s3")); r2, r3, cb = (e.tex(f"{SM}/reel_{k}.png") for k in ("s2_mrf", "s3_mrf", "carbon"))
    for q in (r2, r3, cb): q.image.colorspace_settings.name = "Non-Color"
    def sep(q): z = e.N("ShaderNodeSeparateColor"); e.K(q.outputs[0], z.inputs[0]); return z.outputs
    a2, a3, ac = sep(r2), sep(r3), sep(cb)
    # bare carbon: tows run two ways, each reflects across its own fibres, so one half of the weave is bright while the other is dark
    cc = e.c(ac[0], e.c(ac[2], (.0035, .0035, .004), (.012, .012, .0135)), e.c(ac[2], (.007, .007, .008), (.027, .027, .030))); fin = {k: e.src(I[k]) for k in ("Base Color", "Metallic", "Roughness", "Normal", "Anisotropic", "Anisotropic Rotation", "Coat Weight")}
    stp = lambda f, k, v1, v2, v3, v4: f(st["M4"], f(st["M3"], f(st["M2"], v1, v2), v3), v4)
    e.put(I["Base Color"], stp(e.c, 0, cc, s2.outputs[0], s3.outputs[0], fin["Base Color"])); e.put(I["Metallic"], stp(e.f, 0, .55, a2[0], a3[0], fin["Metallic"]))
    matte = e.f(st["M5"], e.m("ADD", fin["Roughness"], .10), fin["Roughness"]); e.put(I["Roughness"], stp(e.f, 0, .30, e.m("ADD", a2[1], .24), e.m("ADD", a3[1], .10), matte))
    e.put(I["Anisotropic"], stp(e.f, 0, .85, 0.0, 0.0, fin["Anisotropic"])); e.put(I["Anisotropic Rotation"], stp(e.f, 0, e.m("MULTIPLY", ac[0], .25), 0.0, 0.0, fin["Anisotropic Rotation"])); I["Specular IOR Level"].default_value = .5
    b = e.N("ShaderNodeBump"); e.put(b.inputs["Height"], ac[1]); b.inputs["Distance"].default_value = .00013; b.inputs["Strength"].default_value = 1.0
    vm = e.N("ShaderNodeMix"); vm.data_type = "VECTOR"; e.put(vm.inputs[0], st["M2"]); e.K(b.outputs[0], vm.inputs[4]); e.K(fin["Normal"], vm.inputs[5]); nz = e.N("ShaderNodeVectorMath"); nz.operation = "NORMALIZE"; e.K(vm.outputs[1], nz.inputs[0]); e.K(nz.outputs[0], I["Normal"])
    for q in nt.nodes:                                              # flakes belong to the candy and what comes after
        if q.type == "SEPARATE_COLOR" and q.inputs[0].is_linked and q.inputs[0].links[0].from_node.type == "TEX_IMAGE" and q.inputs[0].links[0].from_node.image.name.startswith("hp77_mrf"):
            fl = e.f(st["M4"], e.f(st["M3"], a2[2], a3[2]), q.outputs[2])
            for l in list(q.outputs[2].links):
                if l.to_socket != fl.node.inputs[3]: e.K(fl, l.to_socket)
    e.put(I["Coat Weight"], e.m("MULTIPLY", st["M5"], fin["Coat Weight"]))
    for q in [q for q in nt.nodes if q.type == "MIX_SHADER"]:       # chips, scuffs and dust come with the finished surface
        if q != cut and q.inputs[2].is_linked and q.inputs[2].links[0].from_node.type == "BSDF_DIFFUSE": e.put(q.inputs[0], e.m("MULTIPLY", st["M5"], e.src(q.inputs[0])))
    e.K(e.glow(e.sh(st["M1"], e.raw(), body)), cut.inputs[2])
def visor_stages(mt):                                               # clear smoked polycarbonate first; the gold mirror arrives with the other metals
    e = E(mt); o = out_of(e.nt); fin = o.inputs[0].links[0].from_socket; t = e.N("ShaderNodeBsdfTransparent"); t.inputs[0].default_value = (.42, .43, .45, 1); g = e.N("ShaderNodeBsdfGlossy"); g.inputs["Roughness"].default_value = .02; fr = e.N("ShaderNodeFresnel"); fr.inputs[0].default_value = 1.58; pc = e.sh(fr.outputs[0], t.outputs[0], g.outputs[0]); e.K(e.glow(e.sh(e.st["M1"], e.raw(), e.sh(e.st["M4"], pc, fin))), o.inputs[0])
no_chips(MT["HP77_PAINT"]); paint_stages(MT["HP77_PAINT"]); visor_stages(MT["HP77_VISOR"])
for m in {s.material for o in parts for s in o.material_slots if s.material} - {MT["HP77_PAINT"], MT["HP77_VISOR"]}: staged(m, "M4" if m.name in ("HP77_TEAROFF", "HP77_CLEAR") else "M1", glow=m.name not in ("HP77_TEAROFF", "HP77_CLEAR", "HP77_VISOR_IN"))
def clear_until(mt, layer):                                         # thin clear parts are simply not there before their layer
    nt = mt.node_tree; e = E(mt); o = out_of(nt); x = o.inputs[0].links[0].from_node; t = e.N("ShaderNodeBsdfTransparent")
    if x.type == "MIX_SHADER": e.K(t.outputs[0], x.inputs[1])
for m in ("HP77_TEAROFF", "HP77_CLEAR"): clear_until(MT[m], "M4")
def thin(mt, k):                                                    # the film only just shows: its tab went milky beside the pivot
    e = E(mt); o = out_of(e.nt); t = e.N("ShaderNodeBsdfTransparent"); q = e.sh(k, o.inputs[0].links[0].from_socket, t.outputs[0]); e.K(q, o.inputs[0]); return q.node.inputs[0]
tf_ = thin(MT["HP77_TEAROFF"], .84); thin(MT["MACRO_HP77_TEAROFF"], .45)
for f, v in ((37, .6), (60, .84), (79, .84), (87, .6)): tf_.default_value = v; tf_.keyframe_insert("default_value", frame=f)      # almost gone while the finished helmet turns, its old strength for the dive
# ---- wires
wm = bpy.data.materials.new("WIRE"); wm.use_nodes = True; nt = wm.node_tree; nt.nodes.clear(); o_ = nt.nodes.new("ShaderNodeOutputMaterial"); e = E(wm); at = e.N("ShaderNodeAttribute"); at.attribute_name = "sn"; ca = e.N("ShaderNodeAttribute"); ca.attribute_name = "cage"; fl_ = e.N("ShaderNodeAttribute"); fl_.attribute_type = "OBJECT"; fl_.attribute_name = "flash"; ge = e.N("ShaderNodeNewGeometry"); vt = e.N("ShaderNodeVectorTransform"); vt.vector_type = "NORMAL"; vt.convert_from, vt.convert_to = "OBJECT", "WORLD"; e.K(at.outputs["Vector"], vt.inputs[0]); dp = e.N("ShaderNodeVectorMath"); dp.operation = "DOT_PRODUCT"; e.K(vt.outputs[0], dp.inputs[0]); e.K(ge.outputs["Incoming"], dp.inputs[1])
fa = e.m("ABSOLUTE", dp.outputs["Value"]); br = e.m("MULTIPLY", ca.outputs["Fac"], e.m("ADD", .10, e.m("MULTIPLY", fa, .9))); em = e.N("ShaderNodeEmission"); em.inputs[0].default_value = (.80, .90, 1.0, 1); e.put(em.inputs[1], e.m("MULTIPLY", e.m("MULTIPLY", br, e.m("ADD", float(a.get("wire", 2.9)), e.m("MULTIPLY", fl_.outputs["Fac"], float(a.get("flash", 12))))), e.f(e.st["M0"], 1.0, .45))); tr = e.N("ShaderNodeBsdfTransparent"); e.K(e.sh(e.st["Fade"], tr.outputs[0], em.outputs[0]), o_.inputs[0]); 
for o in WIRES: o.data.materials.append(wm); o.visible_shadow = False; o.visible_diffuse = False
# ================================================================ time
def key(tree, name, pts):
    v = tree.nodes[name].outputs[0]
    for f, x in pts: v.default_value = x; v.keyframe_insert("default_value", frame=f)
def curves_of(idb):
    ad = idb.animation_data
    if not ad or not ad.action: return []
    act = ad.action
    if hasattr(act, "fcurves"): return list(act.fcurves)
    return [c for ly in act.layers for s in ly.strips for b in s.channelbags for c in b.fcurves]
F0, F1 = .214, -.205                                                # nose of the helmet, end of the spoiler: the edge touches the nose on the beat and leaves twelve pictures later
SWEEPS = [(18.5, 25), (37, 43), (49, 53), (55, 59.5), (61, 65.5), (62.7, 67)]; PAINT = 37         # PAINT = the picture in which the first layer arrives and the light changes from clay to paint
def sweep(i, f):
    p, q = SWEEPS[i]; v = (F1 - F0)/(q - p)
    if f < p: return EDGE_ON
    return max(EDGE_OFF, F1 + (f - q)*v*.8) if f > q else F0 + (F1 - F0)*(.55*(f - p)/(q - p) + .45*ss((f - p)/(q - p)))
for i in range(6): key(G, f"W{i}", [(f, sweep(i, f)) for f in range(1, LAST + 1)])
for c in curves_of(G):
    for k in c.keyframe_points: k.interpolation = "LINEAR"
def hide(o, on, off):                                               # rendered only in frames on..off
    for f, h in ((0, True), (on, False), (off + 1, True)): o.hide_render = h; o.keyframe_insert("hide_render", frame=f)
for o in WIRES: hide(o, 1, int(SWEEPS[0][1]) + 3)
# ---- parts: which way they leave, how far (m), when
# x = across (screws and posts), y = along (seals, visor and film to the front, spoiler to the rear), z = up and down (vent sleeves straight above their holes, lining below). Number at the end: the picture in which the part locks
def centre(o): v = np.empty(len(o.data.vertices)*3, np.float32); o.data.vertices.foreach_get("co", v); q = v.reshape(-1, 3); q = (q.max(0) + q.min(0))/2; return Vector((float(q[0]), float(q[1]), float(q[2])))
def way(k, c):
    sx = 1 if c.x > 0 else -1
    for names, v, lock in ((("helmet_shell_padding",), (0, 0, -.098), 7), (("visor_rubber",), (0, .060, 0), 13), (("visor_water",), (0, .095, 0), 13), (("ped_rear",), (0, -.165, 0), 16), (("visor_glass", "visor_sticker", "visor_tearoff_C"), (0, .165, 0), 19), (("visor_tearoff",), (0, .270, 0), 22), (("cooling_B",), (0, -.055, 0), 22), (("cooling", "colling"), (0, 0, .046), 22),
        (("visor_axis",), (sx*.150, 0, 0), 25), (("visor_stop",), (sx*.105, 0, 0), 25), (("visor_lock",), (sx*.07, 0, 0), 25), (("hans_conn_M",), (sx*.085, 0, 0), 25), (("hans_conn",), (sx*.130, 0, 0), 25), (("padding_screw",), (sx*.080, 0, 0), 25)):
        if k.startswith(names): return Vector(v), lock
def spread(f, lock, run=5.5):                                       # hang and creep, then home with a snap
    if f >= lock: return 0.0
    s = 1 - .05*max(f - 1, 0)/24
    return s if f <= lock - run else s*(1 - ((f - lock + run)/run)**2.2)
def flash(f, t, d=2.4): return math.exp(-(f - t)/d) if f >= t else 0.0
def linear(o):
    for q in curves_of(o):
        if q.data_path != "hide_render":
            for p in q.keyframe_points: p.interpolation = "LINEAR"
def pivot(o, c): p = bpy.data.objects.new("PIV_" + o.name, None); sc.collection.objects.link(p); p.parent = o.parent; o.parent = p; p.location = c; o.location = -c; return p                  # turns about its own axis; object coordinates of the part (the wave reads them) stay
CEN = {HP.kit(o): centre(o) for o in parts if o.type == "MESH"}
for o in parts + WIRES:
    k = HP.kit(o).removeprefix("WIRE_"); w = way(k, CEN[k]) if k in CEN else None
    if w:
        v, lock = w; c = CEN[k]; b = o.matrix_basis.translation.copy(); turn = (1 if v.x > 0 else -1)*math.radians(420) if k.startswith(("visor_axis", "visor_stop", "padding_screw", "hans_conn_M")) else 0.0; q = o
        if turn: q = pivot(o, c); b = c
        for f in range(0, 28):
            s = spread(f, lock); q.location = b + v*s; q.keyframe_insert("location", frame=f)
            if turn: q.rotation_euler = (turn*s, 0, 0); q.keyframe_insert("rotation_euler", frame=f)
        linear(q)
    if o in WIRES:
        for f in range(0, 31): o["flash"] = .30*flash(f, 1, 3.0) + (flash(f, w[1]) if w else 0.0); o.keyframe_insert('["flash"]', frame=f)
    for q in curves_of(o):
        if q.data_path != "hide_render":
            for p in q.keyframe_points: p.interpolation = "LINEAR"
KICK = [(7, (0, 0, 1)), (13, (0, -1, 0)), (16, (0, 1, 0)), (19, (0, -1, 0)), (22, (0, -.5, -.5)), (25, (0, 0, -.6))]                   # every hit pushes the helmet by a millimetre or two
def kick(f): return sum((Vector(d)*(.0022*math.exp(-(f - t)/1.5)*math.cos((f - t)*1.7)) for t, d in KICK if f >= t), Vector())
# ================================================================ light. Every source fades out towards its edges, so nothing with corners can show in the paint
def lamp(n, loc, tgt, sx, sy, e, col=(1, 1, 1), px=1.6, py=1.6, spread_=180, cam=False, on=(1, LOCK - 1), parent=None, fade=(LOCK - 8, LOCK, 1, 0), click=None, pre=0, hold=None, paint=1):
    d = bpy.data.lights.new(n, "AREA"); d.shape = "RECTANGLE"; d.size, d.size_y = sx, sy; d.energy = e; d.color = col; d.spread = math.radians(spread_); d.use_nodes = True; nt = d.node_tree; nt.nodes.clear(); o = nt.nodes.new("ShaderNodeOutputLight"); em = nt.nodes.new("ShaderNodeEmission"); nt.links.new(em.outputs[0], o.inputs[0]); g = nt.nodes.new("ShaderNodeNewGeometry"); s = nt.nodes.new("ShaderNodeSeparateXYZ"); nt.links.new(g.outputs["Parametric"], s.inputs[0]); r = []
    def m(op, x, y=None, cl=False):
        q = nt.nodes.new("ShaderNodeMath"); q.operation = op; q.use_clamp = cl
        for i, v in enumerate((x, y)):
            if v is None: continue
            if isinstance(v, (int, float)): q.inputs[i].default_value = v
            else: nt.links.new(v, q.inputs[i])
        return q.outputs[0]
    for i, pw in ((0, px), (1, py)): r.append(m("POWER", m("MULTIPLY", m("ADD", m("COSINE", m("MULTIPLY", m("SUBTRACT", s.outputs[i], .5), 2*math.pi)), 1.0), .5, True), pw))         # raised cosine: bright middle, nothing at the edge
    nt.links.new(m("MULTIPLY", r[0], r[1]), em.inputs[1]); ob = bpy.data.objects.new(n, d); sc.collection.objects.link(ob); ob.location = loc; ob.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat("-Z", "Y").to_euler(); ob.visible_camera = cam; ob.parent = parent
    for f in range(fade[0], fade[1] + 1) if fade else (): d.energy = e*(fade[2] + (fade[3] - fade[2])*ss((f - fade[0])/(fade[1] - fade[0]))); d.keyframe_insert("energy", frame=f)
    if click:                                                       # clay: the lamps come on with the clicks. (picture, level, peak): a peak up to 1.8 is a short overshoot of that step, a higher one makes the whole lamp flare and die down within five pictures
        last = pre; ks = [(16, 0), (20, pre)] if pre else []
        for t, v, pk in click: ks += [(t - 1, last)] + ([(t + i, v*(1 + (pk - 1)*w)) for i, w in enumerate((1, .62, .34, .16, .06, 0))] if pk > 1.8 else [(t + i, last + w*(v - last)) for i, w in ((0, pk), (1, 1.2), (2, .95), (4, 1)) if t + i <= PAINT]); last = v
        if click[-1][0] < PAINT - 3: ks.append((PAINT - 2, last if hold is None else hold))
        ks += [(PAINT + 3, 0)] if paint is None else [(f, paint + (1 - paint)*ss((f - PAINT - 2)/10)) for f in range(PAINT + 3, PAINT + 13)]                          # from here on the light of the paint part
        for f, k in ks: d.energy = e*k; d.keyframe_insert("energy", frame=f)
        on = (17 if pre else click[0][0], PAINT + 2 if paint is None else on[1])
    if on: hide(ob, *on)
    return ob
def linear_(o):
    for q in curves_of(o):
        if q.data_path != "hide_render":
            for p in q.keyframe_points: p.interpolation = "LINEAR"
W_ = bpy.data.worlds.new("BLACK"); sc.world = W_; W_.use_nodes = True; W_.node_tree.nodes["Background"].inputs[0].default_value = (0, 0, 0, 1)
T0 = (0, 0, .215); K = float(a.get("light", 1.0)); COOL, WARM = (.80, .89, 1.0), (1.0, .90, .78)
lamp("SOFTBOX", (-.75, -.15, 1.45), T0, 1.9, 1.3, 30*K, (1, .985, .96), 1.3, 1.2, fade=None, click=[(25, .74, 3.1)], hold=.5, paint=None)                                   # the big one, for the clay only: flares when the last screw locks and shapes everything until the paint comes
lamp("KEY_TOP", (-.30, .50, 1.30), (0, 0, .26), 1.8, .9, 18*K, (1.0, .98, .95), 1.3, 1.3, click=[(25, .4, 1.9)], pre=.12); lamp("BAR", (-.75, -1.30, 1.00), T0, 2.1, .40, 10*K, (1.0, .97, .93), 1.3, 1.2, click=[(34, .2, 1.6)], paint=.7); lamp("CARD_R", (1.40, -.62, .32), T0, .9, 1.3, 15*K, WARM, 1.4, 1.4, click=[(31, .4, 1.75)], paint=.25)
lamp("BACK_FILL", (.95, -2.5, .95), T0, 2.6, 1.5, 9*K, (1, .98, .95), 1.6, 1.6, click=[(34, .2, 1.5)], paint=.2)
CARD_ = lamp("CARD_L", (-1.30, -.40, -.40), T0, 1.7, .75, 11*K, (1, .98, .96), 1.3, 1.3, click=[(34, .3, 1.75)], paint=.25); lamp("RIM_L", (-.98, .85, .36), T0, .07, 1.6, 20*K, COOL, 1, 1, click=[(28, 1, 1.6)], pre=.3); lamp("RIM_R", (.98, .95, .42), T0, .07, 1.6, 20*K, (1, .97, .93), 1, 1, click=[(28, 1, 1.6)], pre=.3); lamp("LOW", (.05, -1.45, -.40), T0, 2.2, .75, 8*K, (.93, .96, 1.0), 1.4, 1.4, click=[(25, .2, 2.2), (34, .4, 1.6)], pre=.2, paint=.5)
# the low card on the left is what the chrome band mirrors. While the helmet turns it goes along, so the band keeps the look it has on 86 (brushed metal, dark letters) from the moment the metal arrives, instead of burning out
for f in list(range(49, 90)):
    x = math.atan2(-.40, -1.30) - math.radians(.62*(86 - max(min(f, 86), 61)))*ss((f - 49)/12); r_ = math.hypot(1.30, .40); CARD_.location = (r_*math.cos(x), r_*math.sin(x), -.40); CARD_.rotation_euler = (Vector(T0) - CARD_.location).to_track_quat("-Z", "Y").to_euler("XYZ", CARD_.rotation_euler); CARD_.keyframe_insert("location", frame=f); CARD_.keyframe_insert("rotation_euler", frame=f)
# and it steps back while the line of light crosses the band: then the letters are black and the metal keeps its brush marks
for f in range(58, 89): CARD_.data.energy = 11*K*(1 - .72*ss((f - 58)/7)*(1 - ss((f - 79)/9))); CARD_.data.keyframe_insert("energy", frame=f)
linear_(CARD_); linear_(CARD_.data)
# one thin line of light over the finished clear coat. It enters at the tail when the last edge has left there, runs slowly forward over the chrome band, the leaf and the gold lines (even speed on the screen) and reaches the gold visor when the dive begins; from 88 on it goes on as it did before
GL_L = lamp("GLINT", (0, -1.3, .3), T0, .05, 1.3, 11*K, (1, 1, 1), 1, 1, on=(66, 95), fade=(90, 95, 1, 0)); GL_W = float(a.get("glint", 13))
GLP = [(66, 118), (67, 129), (70, 165), (73, 186), (76, 202.5), (79, 215.5), (82, 229), (84, 238.5), (86, 249), (88, 261.4)]     # azimuth of the lamp: 180 = from the left of the picture, 270 = from the camera
def glint_az(f):
    if f >= 88: return -165 + 150*ss((f - 82)/13)
    k = np.array([q[0] for q in GLP], float); v = np.array([q[1] for q in GLP], float); m = np.gradient(v, k); i = min(max(int(np.searchsorted(k, f, side="right")) - 1, 0), len(k) - 2); h = k[i+1] - k[i]; u = (f - k[i])/h; return float((2*u**3 - 3*u**2 + 1)*v[i] + (u**3 - 2*u**2 + u)*h*m[i] + (-2*u**3 + 3*u**2)*v[i+1] + (u**3 - u**2)*h*m[i+1]) - 360
for f in range(65, 97):
    x = math.radians(glint_az(f)); w = 1 - ss((f - 82)/6); GL_L.location = (1.25*math.cos(x), 1.25*math.sin(x), .40 - .14*w); GL_L.rotation_euler = (Vector(T0) - GL_L.location).to_track_quat("-Z", "Y").to_euler("XYZ", GL_L.rotation_euler); GL_L.keyframe_insert("location", frame=f); GL_L.keyframe_insert("rotation_euler", frame=f); GL_L.data.size_y = 1.3 + .7*w; GL_L.data.keyframe_insert("size_y", frame=f)       # tall and low while it has the chrome band to light
    if f <= 88: GL_L.data.energy = K*(11 + (GL_W - 11)*w)*ss((f - 65)/3); GL_L.data.keyframe_insert("energy", frame=f)
linear_(GL_L); linear_(GL_L.data)
# the travelling edge also lights the helmet: one thin ring for every sweep, close round the shell
def ring(i):
    n, mr, th = 160, 8, .0016; me = bpy.data.meshes.new(f"RING{i}"); u = np.linspace(0, 2*np.pi, n, endpoint=False); w = np.linspace(0, 2*np.pi, mr, endpoint=False); c = np.stack([np.cos(u)*.205, np.zeros(n), np.sin(u)*.215], 1); d = np.stack([np.cos(u), np.zeros(n), np.sin(u)], 1); V = (c[:, None] + th*(d[:, None]*np.cos(w)[None, :, None] + np.array([0, 1, 0])*np.sin(w)[None, :, None])).reshape(-1, 3); F = [(q*mr + r, ((q + 1) % n)*mr + r, ((q + 1) % n)*mr + (r + 1) % mr, q*mr + (r + 1) % mr) for q in range(n) for r in range(mr)]; me.from_pydata(V.tolist(), [], F)
    m = bpy.data.materials.new(f"RING{i}"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); o = nt.nodes.new("ShaderNodeOutputMaterial"); e = nt.nodes.new("ShaderNodeEmission"); e.inputs[0].default_value = (*GLOW, 1); e.inputs[1].default_value = float(a.get("ring", 5)); nt.links.new(e.outputs[0], o.inputs[0]); me.materials.append(m); ob = bpy.data.objects.new(f"RING{i}", me); sc.collection.objects.link(ob); ob.parent = RIG; ob.visible_camera = False; ob.visible_shadow = False; ob.rotation_euler = (math.atan(-TILT)*-1, 0, 0)
    for f in range(int(SWEEPS[i][0]), int(SWEEPS[i][1]) + 2): ob.location = (0, sweep(i, f), .21); ob.keyframe_insert("location", frame=f)
    for c in curves_of(ob):
        for p in c.keyframe_points: p.interpolation = "LINEAR"
    hide(ob, math.ceil(SWEEPS[i][0]), int(SWEEPS[i][1]))
if float(a.get("ring", 5)) > 0: [ring(i) for i in range(6)]
# ---- the macro has its own lamps, fixed to the helmet (nose +Y, its right side +X); they come up while the camera dives
TB = (.115, .02, .215); MB = dict(on=(LOCK - 7, LAST), parent=RIGB, fade=(LOCK - 7, LOCK, 0, 1))
lamp("M_RAKE", (.62, .92, .66), TB, .09, .09, 6*K, (1, .95, .88), 1, 1, **MB)
near = lambda p, az, el, r: Vector(p) + r*Vector((math.cos(math.radians(az))*math.cos(math.radians(el)), math.sin(math.radians(az))*math.cos(math.radians(el)), math.sin(math.radians(el))))
FLK = (.125, -.008, .206)                                           # two small hard lamps travel just beside the mirror direction: their image in the clear coat stays hidden behind the visor arm, single flakes fire. They flash on the clicks
for n, az, el, t in (("M_SPARK1", 21, 4, 112), ("M_SPARK2", 23, -5, 116)):
    s_ = lamp(n, near(FLK, 50 + az, el, .9), FLK, .06, .06, 1, (1, .96, .90), 1, 1, **MB)
    for f in range(LOCK - 7, LAST + 2): s_.location = near(FLK, 50 - 20*ss((f - 108)/13) + az, el, .9); s_.rotation_euler = (Vector(FLK) - s_.location).to_track_quat("-Z", "Y").to_euler(); s_.keyframe_insert("location", frame=f); s_.keyframe_insert("rotation_euler", frame=f); s_.data.energy = float(a.get("spark", 1.2))*K*(.05 + .95*ss((f - 103)/9))*(1 + 1.5*flash(f, t, 2.0)); s_.data.keyframe_insert("energy", frame=f)
mc = lamp("M_CARD", (1.05, 1.15, .12), TB, 1.0, .9, 2.3*K, (1, .97, .93), 1.7, 1.7, **MB)
for f in range(LOCK - 7, LAST + 2): mc.location = near(TB, 50.4 - 11*ss((f - 100)/24), -3.6, 1.47); mc.rotation_euler = (Vector(TB) - mc.location).to_track_quat("-Z", "Y").to_euler(); mc.keyframe_insert("location", frame=f); mc.keyframe_insert("rotation_euler", frame=f)        # its reflection wanders along the band
lamp("M_TOP", (.45, -.10, 1.15), TB, 1.6, .14, 5*K, (1, 1, 1), 1, 1, **MB); lamp("M_BACK", (.30, -1.1, .55), TB, .07, 1.2, 8*K, COOL, 1, 1, **MB); lamp("M_FRONT", (-.15, 1.35, .35), (0, .1, .21), 1.2, .5, 9*K, WARM, 1.3, 1.3, **MB)
for o in parts: hide(o, 22 if o.name.startswith("DRV_antifog") else 1, SWITCH - 1)
for o in partsB: hide(o, SWITCH, LAST)
for o in partsB:                                                    # the wrench gives the pivot its last two clicks
    if o.name == "MACRO_visor_axis_R":
        q = pivot(o, centre(o))
        for f, g in ((LOCK - 5, -44), (102, -44), (103, -20), (104, -22), (105, -22), (106, 2), (107, 0), (LAST, 0)): q.rotation_euler = (math.radians(g), 0, 0); q.keyframe_insert("rotation_euler", frame=f)
        linear(q)
# ================================================================ cameras. The studio stands still, the helmet turns, the camera moves a little against it. World: the camera looks along +Y
def cam(n, sensor=36): d = bpy.data.cameras.new(n); o = bpy.data.objects.new(n, d); sc.collection.objects.link(o); d.sensor_width = sensor; d.clip_start = .005; d.clip_end = 50; d.dof.use_dof = True; d.dof.aperture_blades = 0; return o
def interp(K_, f):
    k = np.array([q[0] for q in K_], float); V = np.array([q[1:] for q in K_], float); i = int(np.clip(np.searchsorted(k, f, side="right") - 1, 0, len(k) - 2)); h = k[i+1] - k[i]; u = (f - k[i])/h; T_ = np.zeros_like(V); T_[1:-1] = (V[2:] - V[:-2])/(k[2:] - k[:-2])[:, None]; T_[0], T_[-1] = (V[1] - V[0])/(k[1] - k[0]), (V[-1] - V[-2])/(k[-1] - k[-2])
    return (2*u**3 - 3*u**2 + 1)*V[i] + (u**3 - 2*u**2 + u)*h*T_[i] + (-2*u**3 + 3*u**2)*V[i+1] + (u**3 - u**2)*h*T_[i+1]
# ---- what a macro lens always finds: specks and a few fibres lying on the clear coat
def lint():
    rng = np.random.default_rng(8); T_, N_, A_ = [], [], []
    for o in partsB:
        if o.name[6:] not in ("helmet_shell", "visor_axis_R", "visor_tearoff", "visor_sticker"): continue
        me = o.data; me.calc_loop_triangles(); v = np.empty(len(me.vertices)*3); me.vertices.foreach_get("co", v); v = v.reshape(-1, 3); t = np.empty(len(me.loop_triangles)*3, int); me.loop_triangles.foreach_get("vertices", t); t = v[t.reshape(-1, 3)]; c = t.mean(1); n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); ar = np.linalg.norm(n, axis=1)/2; n /= 2*ar[:, None] + 1e-15; out = (n*(c - [0, .013, .21])).sum(1); n[out < 0] *= -1; k = (c[:, 0] > .02) & (c[:, 1] > -.075) & (c[:, 2] > .165) & (c[:, 2] < .285); T_.append(t[k]); N_.append(n[k]); A_.append(ar[k])
    T_, N_, A_ = np.concatenate(T_), np.concatenate(N_), np.concatenate(A_)
    def pick(m): i = rng.choice(len(A_), m, p=A_/A_.sum()); r = np.sort(rng.random((m, 2)), 1); w = np.stack([r[:, 0], r[:, 1] - r[:, 0], 1 - r[:, 1]], 1); return (T_[i]*w[:, :, None]).sum(1), N_[i]
    m = bpy.data.materials.new("LINT"); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (.42, .39, .35, 1); b.inputs["Roughness"].default_value = .8; area = A_.sum()*1e4; print("dust on", round(area), "cm2")
    n = int(area*float(a.get("dust", 7))); p, nn = pick(n); r = .000012 + .000034*rng.random(n)**3; ico = np.array([(0, 0, 1), (.94, 0, .33), (-.47, .82, .33), (-.47, -.82, .33), (.47, .82, -.33), (-.94, 0, -.33), (.47, -.82, -.33), (0, 0, -1)]); fc = np.array([(0, 1, 2), (0, 2, 3), (0, 3, 1), (1, 4, 2), (2, 5, 3), (3, 6, 1), (1, 6, 4), (2, 4, 5), (3, 5, 6), (7, 4, 6), (7, 5, 4), (7, 6, 5)]); V = p[:, None] + nn[:, None]*r[:, None, None]*.6 + ico[None]*(r[:, None]*rng.uniform(.6, 1.4, (n, 8)))[:, :, None]; F = (fc[None] + np.arange(n)[:, None, None]*8).reshape(-1, 3); me = bpy.data.meshes.new("DUST"); me.from_pydata(V.reshape(-1, 3).tolist(), [], F.tolist()); me.materials.append(m); o1 = bpy.data.objects.new("MACRO_DUST", me)
    n = int(a.get("fibres", 70)); p, nn = pick(n); cu = bpy.data.hair_curves.new("LINT"); cu.add_curves([14]*n); Q = []
    for i in range(n):
        t1 = np.cross(nn[i], rng.normal(size=3)); t1 /= np.linalg.norm(t1); t2 = np.cross(nn[i], t1); L_ = rng.uniform(.0004, .0021); ang = np.cumsum(rng.normal(0, .22, 14) + rng.normal(0, .13)); q = np.cumsum((np.cos(ang)[:, None]*t1 + np.sin(ang)[:, None]*t2)*L_/14, 0); lift = .00001 + .00010*rng.random()*np.sin(np.linspace(0, np.pi, 14)); Q.append(p[i] + q - q.mean(0) + nn[i]*lift[:, None])
    cu.attributes["position"].data.foreach_set("vector", np.concatenate(Q).reshape(-1).astype(np.float32)); ra = cu.attributes.get("radius") or cu.attributes.new("radius", "FLOAT", "POINT"); ra.data.foreach_set("value", np.repeat(rng.uniform(.0000045, .000008, n), 14).astype(np.float32)); cu.materials.append(m); o2 = bpy.data.objects.new("MACRO_LINT", cu)
    for o in (o1, o2): sc.collection.objects.link(o); o.parent = RIGB; hide(o, SWITCH, LAST)
if float(a.get("dust", 7)) > 0: lint()
from mathutils.bvhtree import BVHTree
def bvh(names):
    V, F = [], []
    for o in partsB:
        if o.name[6:] in names: b = len(V); V += [v.co.copy() for v in o.data.vertices]; F += [tuple(b + i for i in p.vertices) for p in o.data.polygons]
    return BVHTree.FromPolygons(V, F)
SKIN = bvh(("helmet_shell", "visor_glass", "visor_axis_R", "visor_stop_R")); CAM = cam("CAM_HELMET"); CAM.data.lens = 100; sc.camera = CAM
#       frame  turn of the helmet (deg; 0 = its nose at the camera, + = we see its right side), camera azimuth, height, distance, aim x, aim z, f-stop
WIDE = [(1, 38, -5, .15, 3.10, .036, .178, 11.0), (14, 42, -4, .145, 2.88, .030, .184, 10.0), (25, 47, -3, .14, 2.22, .008, .206, 8.0), (37, 51, -2, .13, 1.94, .000, .212, 7.1), (49, 54, -1, .12, 1.86, -.002, .212, 6.3), (73, 61, 1, .11, 2.02, .000, .209, 5.6), (88, 67, 3, .11, 2.06, .000, .208, 5.6), (LOCK, 70, 4, .11, 2.04, .000, .208, 5.6)]
# the macro, seen from the helmet: y and z of the point the camera looks at (first the pivot screw, last the flake between gold line and chrome edge), azimuth of the camera (deg from straight right, - = from behind), elevation, distance, f-stop
MACRO = [(LOCK - 9, .0225, .2340, -25, 9, .310, 2.8), (LOCK, .0195, .2305, -28, 10, .310, 2.8), (106, .0125, .2230, -31, 11, .306, 2.8), (112, .0025, .2115, -33, 12, .298, 2.8), (LAST, -.0075, .2010, -35, 13, .286, 2.8)]
def macro(f):
    q = interp(MACRO, f); h = SKIN.ray_cast(Vector((.4, q[0], q[1])), Vector((-1, 0, 0)))[0]; az, el = math.radians(q[2]), math.radians(q[3]); t = Vector((.1175, q[0], q[1])); d = Vector((math.cos(az)*math.cos(el), math.sin(az)*math.cos(el), math.sin(el))); return t, d, q[4], (t + d*q[4] - Vector((h.x if h else .118, q[0], q[1]))).dot(d), q[5]
FR = np.arange(LOCK - 9, LAST + 2); FO = np.array([macro(f)[3] for f in FR]); G5 = np.exp(-.5*(np.arange(-6, 7)/2.2)**2); FO = np.convolve(np.pad(FO, 6, mode="edge"), G5/G5.sum(), "valid")                                 # the focus puller does not jump from screw to paint
mixl = lambda x, y, w: math.exp(math.log(x)*(1 - w) + math.log(y)*w)
# air under the lower rim: while the helmet fills the picture the camera stays a little further back (share of the distance) and aims a little lower (m). Solved so that at least 4 % of the height stays free below the lining and 5 % above the crown from 30 to 66; exactly nothing up to 25 and from 80 on
AIR = [(25, 0, 0), (29, .0076, -.00392), (33, .0254, -.00984), (38, .0540, -.01239), (44, .0800, -.01171), (50, .0810, -.01098), (56, .0630, -.01016), (62, .0377, -.00925), (68, .0153, -.00634), (74, .0028, -.00181), (80, 0, 0)]
def flat_ends(K_):                                                  # smooth cubic through the keys (no jump in speed or acceleration), standing still at both ends
    k = np.array([q[0] for q in K_], float); V = np.array([q[1:] for q in K_], float); h = np.diff(k); n = len(k); A_ = np.eye(n); B_ = np.zeros_like(V)
    for i in range(1, n - 1): A_[i, i-1:i+2] = h[i], 2*(h[i-1] + h[i]), h[i-1]; B_[i] = 3*(h[i]*(V[i] - V[i-1])/h[i-1] + h[i-1]*(V[i+1] - V[i])/h[i])
    T_ = np.linalg.solve(A_, B_)
    def at(x):
        if not k[0] < x < k[-1]: return np.zeros(V.shape[1])
        i = min(int(np.searchsorted(k, x, side="right")) - 1, n - 2); u = (x - k[i])/h[i]; return (2*u**3 - 3*u**2 + 1)*V[i] + (u**3 - 2*u**2 + u)*h[i]*T_[i] + (-2*u**3 + 3*u**2)*V[i+1] + (u**3 - u**2)*h[i]*T_[i+1]
    return at
air = flat_ends(AIR)
for f in range(0, LAST + 2):
    q = interp(WIDE, min(f, LOCK)); g_ = air(f); q[3] *= 1 + g_[0]; q[5] += g_[1]; turn = math.radians(180 + q[0] + .08*max(0, f - LOCK));                 # never quite still: with data kept between frames Cycles lights a picture without any motion wrongly if it follows one with motion
    az = math.radians(q[1]); t = Vector((q[4], 0, q[5])); p = t + Vector((math.sin(az)*q[3], -math.cos(az)*q[3], q[2]*q[3]/1.5)); d = (p - t).normalized(); D = (p - t).length; fo, fs = D - .105, q[6]
    for r in (RIG, RIGB): r.rotation_euler = (0, 0, turn); r.keyframe_insert("rotation_euler", frame=f)
    if f < 36: RIG.location = Matrix.Rotation(turn, 3, "Z") @ (kick(f) if f < 35 else Vector()); RIG.keyframe_insert("location", frame=f)
    if f >= LOCK - 9:                                               # the dive: aim first, then distance, so the screw stays in the picture all the way in
        tm, dm, Dm, _, fm = macro(f); T_ = Matrix.Rotation(turn, 3, "Z"); w, wt = ss5((f - LOCK + 9)/10.5), ss5((f - LOCK + 9)/7.5); tm, dm = T_ @ tm, T_ @ dm; t = t.lerp(tm, wt); d = d.slerp(dm, w) if w < 1 else dm; D = mixl(D, Dm, w); fo = mixl(fo, float(FO[f - FR[0]]), w); fs = mixl(fs, fm, w); p = t + d*D
    CAM.location = p; e = (p - t).to_track_quat("Z", "Y").to_euler("XYZ", CAM.rotation_euler) if f else (p - t).to_track_quat("Z", "Y").to_euler(); CAM.rotation_euler = e; CAM.keyframe_insert("location", frame=f); CAM.keyframe_insert("rotation_euler", frame=f); CAM.data.dof.focus_distance = fo; CAM.data.dof.aperture_fstop = fs; CAM.data.dof.keyframe_insert("focus_distance", frame=f); CAM.data.dof.keyframe_insert("aperture_fstop", frame=f)
for o in (RIG, RIGB, CAM, CAM.data):
    for c in curves_of(o):
        for p in c.keyframe_points: p.interpolation = "LINEAR"
# ================================================================ render settings
L.gpu(128); sc.render.resolution_x, sc.render.resolution_y = 3840, 1636; sc.render.use_motion_blur = True; sc.render.motion_blur_shutter = .5; [(setattr(sc.render, "motion_blur_shutter", v), sc.render.keyframe_insert("motion_blur_shutter", frame=f)) for f, v in ((1, .5), (LOCK - 5, .5), (LOCK, .15), (LAST, .15))]; sc.cycles.adaptive_threshold = .015; sc.cycles.transparent_max_bounces = 24; sc.cycles.blur_glossy = .3; sc.cycles_curves.shape = "RIBBONS"; sc.view_settings.view_transform = "Standard"
im = sc.render.image_settings; im.media_type = "MULTI_LAYER_IMAGE"; im.file_format = "OPEN_EXR_MULTILAYER"; im.color_depth = "16"; im.exr_codec = "DWAA"
if a.get("pack", "0") == "1": bpy.ops.file.pack_all()
p = os.path.join(R, a["save"]); os.makedirs(os.path.dirname(p), exist_ok=True); bpy.ops.wm.save_as_mainfile(filepath=p, compress=True); print("SAVED", p)
