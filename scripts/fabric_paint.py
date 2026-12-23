"""Matte cloth for the driver. fabric_paint.apply(objs): edits DRV_Suit, DRV_Glove*, DRV_Epaulette*, DRV_Flange, DRV_Webbing, DRV_Balaclava, HANS pads and tethers in place, by material name, so it works on every later bake.
Keeps the original colour, seam-height and mask maps. Adds: almost pure diffuse reflection (rough Oren-Nayar, tiny specular, a trace of fibre fuzz), scanned weave at true scale, washed creases, paler ridges."""
import bpy, os, json, numpy as np
R = os.path.expanduser("~/ring"); O = R + "/out/fabric/"
# tuned against the real garment: Alpinestars' own photos of the GP Tech v4 and the F1 film's suits. A fine, smooth, matte shell with a soft wide falloff; no visible weave at film distance, no crinkle: folds belong to the simulation, puckers to the seams
SPEC = {   # name prefix: weave, weave shade, weave relief, crease relief (mm), crease shade, specular, roughness, sheen, seam relief gain, value
 "DRV_Suit": dict(w="shell", ws=.02, wn=.05, cr=.0, cs=.0, cav=1.0, ao=(.045, .36), sp=.07, ro=.86, sh=.015, seam=.85, val=.80), "DRV_Epaulette": dict(w="shell", ws=.55, wn=.55, cr=.06, cs=.02, sp=.06, ro=.86, sh=.010, seam=1.6, val=1.05), "DRV_Flange": dict(w="shell", ws=.9, wn=.7, cr=.08, cs=.03, sp=.16, ro=.82, sh=.05, seam=1.3, val=1.0),
 "DRV_Glove": dict(w="knit", ws=.30, wn=.30, cr=0, cs=0, cav=1.55, ao=(.011, .16), floor=(.030, .030, .033), sp=.07, ro=.90, sh=.012, seam=1.35, val=1.06), "DRV_Webbing": dict(w=None, ws=0, wn=0, cr=0, cs=0, sp=.22, ro=.70, sh=.05, seam=1.2, val=.92), "DRV_Balaclava": dict(w="knit", ws=.9, wn=1.0, cr=.7, cs=.12, cav=1.5, ao=(.03, .4), tint=(.150, .152, .165), sp=.12, ro=.92, sh=.10, seam=1, val=1.0),
 "DRV_HansPad": dict(w="shell", ws=.8, wn=.8, cr=0, cs=0, sp=.16, ro=.85, sh=.05, seam=1, val=1.0), "DRV_Tether": dict(w=None, ws=0, wn=0, cr=0, cs=0, sp=.2, ro=.72, sh=.03, seam=1.2, val=.95, grey=.055), "DRV_Lining": dict(w="knit", ws=.8, wn=.9, cr=0, cs=0, sp=.12, ro=.92, sh=.05, seam=1, val=1.0)}
def img(n):
    i = bpy.data.images.get("FAB_" + n)
    if not i: i = bpy.data.images.load(O + n); i.name = "FAB_" + n; i.colorspace_settings.name = "Non-Color"
    return i
def uv_metres(o):                                                # real size of one UV unit, median over faces
    me = o.data; uv = me.uv_layers.get("UV") or (me.uv_layers[0] if me.uv_layers else None)
    if not uv: return None
    nl = len(me.loops); U = np.empty(nl*2, np.float32); uv.data.foreach_get("uv", U); U = U.reshape(-1, 2); V = np.empty(len(me.vertices)*3, np.float32); me.vertices.foreach_get("co", V); V = V.reshape(-1, 3); vi = np.empty(nl, np.int32); me.loops.foreach_get("vertex_index", vi); st = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("loop_start", st)
    a, b = st, st + 1; d3 = np.linalg.norm(V[vi[a]] - V[vi[b]], axis=1); d2 = np.linalg.norm(U[a] - U[b], axis=1); k = d2 > 1e-7; return float(np.median(d3[k]/d2[k]))
def apply(objs, strength=1.0, colourway="recolour"):
    fj = json.load(open(O + "fabric.json")); fj["mm"]["shell"] = 90; done = {}
    for i in list(bpy.data.images):                               # colourway: swap the original colour maps for the recoloured ones, by file name
        f = O + colourway + "/" + i.name.split(".png")[0] + ".png"
        if i.name.endswith("_color.png") and os.path.exists(f):
            if i.packed_file: i.unpack(method="REMOVE")
            i.source = "FILE"; i.filepath = f; i.reload(); i.colorspace_settings.name = "sRGB"; print("COLOURWAY", i.name, tuple(i.size))
        g = O + "src/" + i.name.split(".png")[0] + ".png"        # seam height and masks: always the newest from the builder
        if i.name.startswith("suit_") and i.name.split(".png")[0] in ("suit_height", "suit_mask") and os.path.exists(g):
            cs = i.colorspace_settings.name
            if i.packed_file: i.unpack(method="REMOVE")
            i.source = "FILE"; i.filepath = g; i.reload(); i.colorspace_settings.name = cs; print("SEAMS", i.name, tuple(i.size), cs)
    users = {}
    for o in objs:
        if o.type != "MESH": continue
        for s in o.material_slots:
            if s.material: users.setdefault(s.material.name, o)
    for name, o in users.items():
        key = next((k for k in SPEC if name.startswith(k)), None)
        if not key: continue
        p = dict(SPEC[key]); m = bpy.data.materials[name]
        if "navy" in colourway: p["val"] = {"DRV_Suit": 1.32, "DRV_Glove": 1.30, "DRV_Epaulette": 1.10}.get(key, p["val"]); p["sh"] = .06 if key in ("DRV_Suit", "DRV_Epaulette") else p["sh"]
        if "navy" in colourway and key == "DRV_Suit": p.update(ws=.10, wn=.22, cr=.13, cs=.05, cav=1.35)          # cloth, not rubber: a trace of weave, small pulls between the big folds, deeper valleys
        if "navy" in colourway and key == "DRV_Glove": g_ = float(os.environ.get("GLOVEK", "1")); p.update(cr=.42*g_, cs=.10*g_, floor=(.038, .042, .054), val=1.45, ws=.36, wn=.42)          # a worn glove: skin-tight cloth pulls into small creases over the knuckles; fingers light enough to be read one by one
        if "navy" in colourway and key == "DRV_Suit": p.update(cr=.20, cs=.075)
        nt = m.node_tree; N, K = nt.nodes.new, nt.links.new; b = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not b or m.get("fabric_done"): continue
        I = b.inputs; um = uv_metres(o); src = I["Base Color"].links[0].from_socket if I["Base Color"].is_linked else None; nin = I["Normal"].links[0].from_socket if I["Normal"].is_linked else None
        def math(op, x, y=None, clamp=False):
            n = N("ShaderNodeMath"); n.operation = op; n.use_clamp = clamp
            for i, v in enumerate((x, y)):
                if v is None: continue
                K(v, n.inputs[i]) if hasattr(v, "is_output") else setattr(n.inputs[i], "default_value", v)
            return n.outputs[0]
        def tex(file, metres, rot=0.0, coord=None):
            t = N("ShaderNodeTexImage"); t.image = img(file); mp = N("ShaderNodeMapping"); mp.inputs["Rotation"].default_value[2] = rot
            if um: uvn = N("ShaderNodeUVMap"); uvn.uv_map = "UV"; K(uvn.outputs[0], mp.inputs[0]); s_ = um/metres
            else: an = N("ShaderNodeAttribute"); an.attribute_name = "rest"; K(an.outputs["Vector"], mp.inputs[0]); s_ = 1/metres; t.projection = "BOX"; t.projection_blend = .25
            mp.inputs["Scale"].default_value = (s_, s_, s_); K(mp.outputs[0], t.inputs[0]); return t.outputs[0]
        # print (silicone logos) mask, if the builder supplied one: green channel
        mk = next((n for n in nt.nodes if n.type == "TEX_IMAGE" and n.image and "mask" in n.image.name), None); pr = None
        if mk: sc = N("ShaderNodeSeparateColor"); K(mk.outputs[0], sc.inputs[0]); pr = sc.outputs["Green"]
        col = src
        if src is None: rgb = N("ShaderNodeRGB"); rgb.outputs[0].default_value = I["Base Color"].default_value; col = rgb.outputs[0]
        shade = None
        if p["w"]:
            w = tex(p["w"] + "_shade.png", fj["mm"][p["w"]]/1000); shade = math("ADD", math("MULTIPLY", math("SUBTRACT", w, .5), 2*p["ws"]), 1.0)
        if p["cs"]:
            r = tex("crease_ridge.png", fj["crease_m"], .3); q = math("ADD", math("MULTIPLY", math("SUBTRACT", r, .5), 2*p["cs"]), 1.0); shade = math("MULTIPLY", shade, q) if shade else q
        if shade:
            if pr: shade = math("ADD", math("MULTIPLY", math("SUBTRACT", shade, 1.0), math("SUBTRACT", 1.0, math("MULTIPLY", pr, .8))), 1.0)
            vm = N("ShaderNodeVectorMath"); vm.operation = "SCALE"; K(col, vm.inputs[0]); K(shade, vm.inputs["Scale"]); col = vm.outputs[0]
        if p.get("cav"):                                          # folds: valleys a little deeper, crests a little cleaner than the light alone makes them
            gp = N("ShaderNodeNewGeometry"); mr = N("ShaderNodeMapRange"); mr.inputs[1].default_value = .455; mr.inputs[2].default_value = .545; mr.inputs[3].default_value = 1 - .42*p["cav"]; mr.inputs[4].default_value = 1 + .16*p["cav"]; K(gp.outputs["Pointiness"], mr.inputs[0]); vc = N("ShaderNodeVectorMath"); vc.operation = "SCALE"; K(col, vc.inputs[0]); K(mr.outputs[0], vc.inputs["Scale"]); col = vc.outputs[0]
        if p.get("ao"):                                           # contact shade the small bright cabin light alone does not give: grooves between fingers, bottoms of folds
            an = N("ShaderNodeAmbientOcclusion"); an.samples = 5; an.only_local = True; an.inputs["Distance"].default_value = p["ao"][0]; ma = N("ShaderNodeMapRange"); ma.inputs[1].default_value = .30; ma.inputs[2].default_value = .92; ma.inputs[3].default_value = p["ao"][1]; ma.inputs[4].default_value = 1.0; K(an.outputs["AO"], ma.inputs[0]); va = N("ShaderNodeVectorMath"); va.operation = "SCALE"; K(col, va.inputs[0]); K(ma.outputs[0], va.inputs["Scale"]); col = va.outputs[0]
        if p.get("grey"):                                         # any colour -> black webbing with its own light and dark threads
            bw = N("ShaderNodeRGBToBW"); K(col, bw.inputs[0]); sc_ = N("ShaderNodeVectorMath"); sc_.operation = "SCALE"; sc_.inputs[0].default_value = (p["grey"]*3.2,)*3; K(bw.outputs[0], sc_.inputs["Scale"]); ad = N("ShaderNodeVectorMath"); ad.operation = "ADD"; K(sc_.outputs[0], ad.inputs[0]); ad.inputs[1].default_value = (.010, .010, .011); col = ad.outputs[0]
        for k_, op in (("tint", "MULTIPLY"), ("floor", "MAXIMUM")):
            if p.get(k_): vt = N("ShaderNodeVectorMath"); vt.operation = op; K(col, vt.inputs[0]); vt.inputs[1].default_value = p[k_]; col = vt.outputs[0]
        hs = N("ShaderNodeHueSaturation");  hs.inputs["Value"].default_value = p["val"]; K(col, hs.inputs["Color"]); K(hs.outputs[0], I["Base Color"])
        for k in ("Roughness", "Specular IOR Level"):
            for l in list(I[k].links): nt.links.remove(l)
        if pr: K(math("SUBTRACT", p["ro"], math("MULTIPLY", pr, .30)), I["Roughness"]); K(math("ADD", p["sp"], math("MULTIPLY", pr, .16)), I["Specular IOR Level"])
        else: I["Roughness"].default_value = p["ro"]; I["Specular IOR Level"].default_value = p["sp"]
        for bn in [n for n in nt.nodes if n.type == "BUMP"]:      # the original own relief: seams, piping, quilting
            bn.inputs["Distance"].default_value *= p["seam"]
        if "Diffuse Roughness" in I: I["Diffuse Roughness"].default_value = 1.0
        I["Sheen Weight"].default_value = p["sh"]; I["Sheen Roughness"].default_value = .5; I["Coat Weight"].default_value = 0; I["Anisotropic"].default_value = 0; I["Subsurface Weight"].default_value = 0
        n_ = nin
        def bump(h, dist_mm, st, below):
            bp = N("ShaderNodeBump"); bp.inputs["Strength"].default_value = st*strength; bp.inputs["Distance"].default_value = dist_mm/1000; K(h, bp.inputs["Height"])
            if below: K(below, bp.inputs["Normal"])
            return bp.outputs[0]
        if p["cr"]: n_ = bump(tex("crease_height.png", fj["crease_m"], .3), p["cr"]*fj["crease_range_mm"], 1.0, n_)
        if p["wn"]: n_ = bump(tex(p["w"] + "_shade.png", fj["mm"][p["w"]]/1000), .16*p["wn"], 1.0, n_)
        if n_: K(n_, I["Normal"])
        m["fabric_done"] = 1; done[name] = None if um is None else round(um, 2)
    for nm, add, coat in (("DRV_HansCarbon", .10, .30), ("DRV_HansGuide", .22, None), ("DRV_AluX", .20, None), ("DRV_Alu", .20, None), ("DRV_SteelX", .20, None), ("DRV_Steel", .16, None)):      # nothing on the belts may glitter like foil
        m = bpy.data.materials.get(nm); b = m and next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not b or m.get("satin_done"): continue
        nt = m.node_tree; I = b.inputs["Roughness"]
        if I.is_linked: q = nt.nodes.new("ShaderNodeMath"); q.operation = "ADD"; q.use_clamp = True; nt.links.new(I.links[0].from_socket, q.inputs[0]); q.inputs[1].default_value = add; nt.links.new(q.outputs[0], I)
        else: I.default_value = min(1, I.default_value + add)
        if coat is not None:
            [nt.links.remove(l) for l in list(b.inputs["Coat Roughness"].links)]; b.inputs["Coat Roughness"].default_value = coat
            for bn in [n for n in nt.nodes if n.type == "BUMP"]: bn.inputs["Strength"].default_value *= .25
        m["satin_done"] = 1
    print("FABRIC", done); return done
