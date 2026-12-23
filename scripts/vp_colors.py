"""Viewport colour of every material = its real base colour (the mean of its picture where one is used), so that Solid view looks like the scene and not like plaster. import vp_colors; vp_colors.run()"""
import bpy, numpy as np
CACHE = {}
# chosen by hand: accent colour of each car, so that both can be told apart at once; alpha below 1 = see-through in Solid view
HAND = [("W_asphalt", (.150, .155, .170)), ("W_tyretracks", (.20, .20, .21, .25)), ("W_ground", (.165, .200, .062)), ("W_turf", (.150, .245, .055)), ("W_grass", (.190, .320, .080)), ("W_mid", (.330, .290, .120)), ("W_rutsoil", (.150, .095, .055)), ("W_clod", (.165, .105, .065)), ("FX_SOIL", (.165, .105, .065)), ("FX_GRASS", (.200, .330, .080)), ("FX_LEAF", (.50, .25, .08)), ("W_armco", (.48, .52, .56)), ("W_edge", (.52, .48, .44)), ("W_copperleaf", (.52, .235, .070)), ("W_beech", (.56, .31, .090)), ("W_bramble", (.175, .270, .070)), ("W_ivy", (.110, .240, .070)), ("W_trunk_beech", (.40, .38, .33)), ("W_trunk", (.250, .200, .150)), ("W_openbark", (.31, .26, .19)), ("W_slopebark", (.31, .26, .19)), ("W_palebark", (.40, .37, .31)), ("W_shrubbark", (.29, .23, .17)), ("W_cane", (.33, .24, .16)), ("W_litter", (.46, .245, .090)), ("W_dullleaf", (.36, .29, .13)), ("W_bracken", (.52, .30, .090)), ("W_spruce", (.085, .200, .095)), ("W_larch", (.56, .39, .10)), ("W_broom", (.20, .30, .09)), ("W_drygrass", (.50, .41, .19)), ("W_chainlink", (.45, .47, .50, .35)), ("W_galv", (.48, .50, .53)), ("W_fencepost", (.44, .46, .49)), ("W_wire", (.44, .46, .49)), ("W_cable", (.10, .10, .11)), ("W_mast", (.44, .46, .49)), ("W_hill", (.215, .275, .330)), ("W_redpaint", (.62, .035, .030)), ("W_contact", (0, 0, 0, .0)), ("W_stump", (.33, .24, .15)),
    ("R2_PAINT", (.70, .045, .040)), ("RL_NOSE", (.70, .045, .040)), ("EXT_Carpaint", (.70, .045, .040)), ("R2_CARBON", (.040, .042, .046)), ("RL_TYRE", (.032, .032, .034)), ("EX_TYRE", (.032, .032, .034)), ("EXT_Rim", (.060, .062, .068)), ("RL_VENT", (.05, .05, .055)), ("EX_PAINT", (.86, .84, .80)), ("ck_body_paint", (.86, .84, .80)), ("EX_CARBON", (.88, .255, .035)), ("EX_RIM", (.075, .078, .085)), ("EX_TAIL", (.60, .03, .03)), ("EX_CALIPER", (.70, .05, .04)), ("RL_CALIPER", (.70, .05, .04)), ("EX_NUT", (.88, .255, .035)), ("EX_LAMPGLASS", (.8, .85, .9, .25)),
    ("DRV_Suit", (.045, .085, .245)), ("DRV_Glove", (.60, .040, .045)), ("HP77_PAINT", (.88, .86, .82)), ("HP77_VISOR", (.90, .45, .08, .55)), ("HP77_TEAROFF", (.8, .85, .9, .10)), ("HP77_RUBBER", (.05, .05, .055)), ("HP77_STEEL", (.50, .51, .53)), ("HP77_LINING", (.08, .08, .085)), ("HP77_POLY", (.12, .12, .13)), ("HP77_PIVOT", (.30, .31, .33)), ("FXS_SOIL", (.165, .105, .065)), ("FXS_BLADE", (.200, .330, .080)), ("FXS_ROOT", (.42, .33, .20)), ("FXS_WATER", (.75, .85, .95, .45)), ("DRV_Skin", (.55, .33, .23)), ("DRV_Balaclava", (.70, .68, .64)), ("DRV_Webbing", (.62, .035, .035)), ("DRV_Hans", (.045, .047, .052)),
    ("ck_glass", (.70, .82, .90, .10)), ("ck_haze", (1, 1, 1, .0)), ("ck_dirt", (.30, .24, .17, .06)), ("ck_frit", (.02, .02, .02, .0)), ("ck_water", (.7, .8, .9, .10)), ("ck_splash", (.32, .22, .14, .5)), ("gl_splat", (.55, .48, .30, .5)), ("ck_glare", (0, 0, 0, .0)), ("ck_cover", (.6, .7, .8, .10)), ("ck_carbon", (.045, .047, .052)), ("ck_suede", (.070, .070, .075)), ("ck_leather", (.055, .056, .060)), ("ck_piping", (.80, .62, .10)), ("ck_stitch", (.80, .62, .10)), ("ck_cage_paint", (.52, .54, .56)), ("ck_start_red", (.62, .030, .025)), ("ck_plastic", (.075, .077, .083)), ("ck_key", (.095, .097, .105)), ("ck_alu", (.42, .43, .45)), ("ck_badge_gold", (.75, .52, .13)), ("ck_wrap", (.11, .11, .12)), ("ck_carpet", (.05, .05, .055)), ("ck_headliner", (.09, .09, .095)), ("SCAN", (.3, .7, 1.0))]
def mean(im):
    if im.name in CACHE: return CACHE[im.name]
    try:
        q = im.copy(); q.scale(16, 16); p = np.empty(16*16*4, np.float32); q.pixels.foreach_get(p); p = p.reshape(-1, 4); a = np.clip(p[:, 3:4], 0, 1); w = a if a.sum() > 4 else np.ones_like(a); c = (p[:, :3]*w).sum(0)/w.sum(); bpy.data.images.remove(q)
        if im.colorspace_settings.name.lower().startswith("srgb") and not im.is_float: c = np.where(c <= .04045, c/12.92, ((c + .055)/1.055)**2.4)
        CACHE[im.name] = tuple(float(v) for v in np.clip(c, 0, 1))
    except Exception as e: CACHE[im.name] = None
    return CACHE[im.name]
def find(s, depth=0):                                               # the colour that arrives at a socket: a picture, a ramp, a mix, a plain value
    if depth > 14: return None
    if not s.is_linked: v = getattr(s, "default_value", None); return tuple(v[:3]) if v is not None and hasattr(v, "__len__") and len(v) >= 3 else None
    n = s.links[0].from_node
    if n.type == "TEX_IMAGE" and n.image: return mean(n.image)
    if n.type == "VALTORGB": e = n.color_ramp.elements; return tuple(np.mean([x.color[:3] for x in e], 0))
    if n.type == "GROUP":
        o = next((q for q in n.node_tree.nodes if q.type == "GROUP_OUTPUT"), None); i = next((q for q in o.inputs if q.name == s.links[0].from_socket.name), None) if o else None; r = find(i, depth + 1) if i else None
        if r: return r
    I = [q for q in n.inputs if q.enabled and q.type == "RGBA"]
    if n.type in ("MIX", "MIX_RGB"):
        r = [find(q, depth + 1) for q in I[:2]]; r = [q for q in r if q]
        if len(r) == 2 and getattr(n, "blend_type", "MIX") == "MULTIPLY": return tuple(np.clip(np.multiply(*r), 0, 1)*1.0)
        return tuple(np.mean(r, 0)) if r else None
    for q in I:
        r = find(q, depth + 1)
        if r: return r
    return None
def run(gain=1.35, floor=.012):
    k = 0
    for m in bpy.data.materials:
        if not m.node_tree: continue
        h = next((v for q, v in HAND if m.name.removeprefix("MACRO_").startswith(q)), None)
        if h: m.diffuse_color = (*h[:3], h[3] if len(h) > 3 else 1.0); m.roughness = .5; m.metallic = 0; k += 1; continue
        if any(q in m.name.lower() for q in ("glass", "clear", "void")) and "rim" not in m.name.lower(): m.diffuse_color = (.65, .75, .82, .12); k += 1; continue
        b = [q for q in m.node_tree.nodes if q.type in ("BSDF_PRINCIPLED", "BSDF_DIFFUSE")]; c = None
        for q in b:
            c = find(q.inputs["Base Color"] if q.type == "BSDF_PRINCIPLED" else q.inputs["Color"])
            if c: break
        if not c:
            e = next((q for q in m.node_tree.nodes if q.type == "EMISSION"), None); c = find(e.inputs["Color"]) if e else None
        if not c: continue
        P = next((q for q in b if q.type == "BSDF_PRINCIPLED"), None); m.diffuse_color = (*[float(min(1, max(floor, v*gain))) for v in c], 1.0); k += 1
        if P and not P.inputs["Roughness"].is_linked: m.roughness = P.inputs["Roughness"].default_value
        if P and not P.inputs["Metallic"].is_linked: m.metallic = min(.6, P.inputs["Metallic"].default_value)
    print("VIEWCOLORS", k, "of", len(bpy.data.materials), flush=True)
