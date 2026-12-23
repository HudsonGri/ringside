"""Assemble the shot. blender -b --factory-startup -P assemble.py -- [out=scenes/shot.blend] [world=1] [driver=1] [hdri=name] [rot=deg]
Uses out/{cockpit,driver,world,lead}.blend when present, otherwise stand-ins, so lighting work never waits."""
import bpy, sys, os, math, numpy as np
sys.path.insert(0, os.path.expanduser("~/ring/scripts")); import lib_ring as L
from mathutils import Vector, Matrix, Euler
def gaussian_filter1d(v, sg): k = np.exp(-.5*(np.arange(-4*sg, 4*sg + 1)/sg)**2); k /= k.sum(); return np.convolve(np.pad(np.asarray(v, float), 4*sg, "edge"), k, "valid")
a = dict(q.split("=", 1) for q in (sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else []) if "=" in q)
R = L.R; OUT = a.get("out", R + "/scenes/shot.blend"); HDRI = a.get("hdri", "kloppenheim_01_puresky"); ROT = float(a.get("rot", 92)); EV = float(a.get("ev", 0))
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
A = dict(np.load(R + "/out/anim.npz")); NF = int(round(A["t"][-1] * float(A["fps"]))); SUB = int(A["sub"])
sc.render.fps = 25; sc.frame_start, sc.frame_end = 1, NF
def part(k):                                                     # which file: KFILE=path, else the newest revision (rev=1: the film delivered first)
    p = a.get(k + "file", "")
    if p: return p if os.path.isabs(p) else R + "/" + p
    for q in ((f"{R}/out/{k}_r4.blend", f"{R}/out/{k}_r3.blend", f"{R}/out/{k}_r2.blend") if a.get("rev", "2") != "1" else ()):
        if os.path.exists(q): return q
    return f"{R}/out/{k}.blend"
have = {k: os.path.exists(part(k)) and a.get(k, "1") != "0" for k in ("cockpit", "driver", "world", "lead")}; print("PARTS", {k: os.path.basename(part(k)) for k in have if have[k]})
def coll(name, blend):
    with bpy.data.libraries.load(blend, link=False) as (s_, d_): d_.collections = [c for c in s_.collections if c == name]
    c = d_.collections[0]; sc.collection.children.link(c); return c
def tops(c): return [o for o in c.all_objects if o.parent is None or o.parent.name not in c.all_objects]
ego = bpy.data.objects.new("EGO", None); sc.collection.objects.link(ego); ego.rotation_mode = "YXZ"
if have["cockpit"]: [setattr(o, "parent", ego) for o in tops(coll("COCKPIT", part("cockpit")))]
else:
    with bpy.data.libraries.load(R + "/scenes/ego_base.blend") as (s_, d_): d_.objects = s_.objects
    for o in d_.objects:
        if o: sc.collection.objects.link(o)
        if o and o.type == "MESH" and any(m and "Glass" in m.name for m in o.data.materials): o.hide_render = True
    bpy.data.objects["EGO_ROOT"].parent = ego
if have["driver"]:
    [setattr(o, "parent", ego) for o in tops(coll("DRIVER", part("driver")))]
    mp_ = a.get("helmet", next((q for q in (R + "/out/helmet", *(sorted((d.path for d in os.scandir(R + "/helmet_wip/maps")), key=os.path.getmtime, reverse=True) if os.path.isdir(R + "/helmet_wip/maps") else [])) if os.path.isdir(q) and os.listdir(q)), ""))
    if a.get("names", "1") == "0" and os.path.exists(R + "/out/helmet_neutral/4096/hp77_base.png"): mp_ = R + "/out/helmet_neutral"
    if mp_ and mp_ != "0":
        import helmet_paint, fabric_paint
        if a.get("fabric", "1") != "0": fabric_paint.apply([o for o in bpy.data.objects if o.name.startswith("DRV_")], float(a.get("fabrelief", 1)), a.get("suit", "navy_final"))
        helmet_paint.apply([o for o in bpy.data.objects if o.name.startswith("DRV_")], maps=mp_, visor_kind=a.get("visor", "fire")); print("HELMET", mp_, a.get("visor", "fire"))
    vr_ = bpy.data.objects.get("DRV_RIG_VISOR")
    if vr_ and not (vr_.animation_data and vr_.animation_data.action) and vr_.rotation_euler[0] > float(a.get("visorgap", .105)): print("VISOR", round(math.degrees(vr_.rotation_euler[0]), 1), "->", round(math.degrees(float(a.get("visorgap", .105))), 1), "deg"); vr_.rotation_euler[0] = float(a.get("visorgap", .105))      # cracked by two fingers, as they race
if have["lead"]: coll("LEAD", part("lead"))
if have["world"]:
    coll("WORLD", part("world"))
    if "GRASS_RUTS" in bpy.data.objects: RUTS = bpy.data.objects["GRASS_RUTS"]                      # turf tears only behind the Porsche's rear axle (keyed below)
else:                                                           # stand-in road + verge straight from the survey
    from world_api import Track
    T = Track(); S = np.arange(3300, 4450, .5); D = np.array([-60, -30, -14, -7, -3.85, -3.7, 0, 3.7, 3.85, 7, 14, 30, 60.]); V = np.stack([T.frame(S, d)[0] - [0, 0, 0 if abs(d) < 4 else .06] for d in D], 1); n, m = len(S), len(D)
    F = [(i*m+j, i*m+j+1, (i+1)*m+j+1, (i+1)*m+j) for i in range(n-1) for j in range(m-1)]; me = bpy.data.meshes.new("road"); me.from_pydata(V.reshape(-1, 3).tolist(), [], F); ob = bpy.data.objects.new("STANDIN_ROAD", me); sc.collection.objects.link(ob)
    for nme, c, r in (("grass", (.05, .07, .02), .9), ("asph", (.045, .045, .048), .38), ("line", (.6, .6, .58), .5)):
        mt = bpy.data.materials.new(nme); mt.use_nodes = True; b = mt.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (*c, 1); b.inputs["Roughness"].default_value = r; me.materials.append(mt)
    for i, p in enumerate(me.polygons): j = i % (m-1); p.material_index = 2 if j in (4, 7) else (1 if j in (5, 6) else 0)
# ---------- animation: sub-frame keys, linear between 200 Hz samples
fr = 1 + A["t"] * 25.0
def key(ob, path, idx, v, step=1):
    ad = ob.animation_data or ob.animation_data_create(); act = ad.action or bpy.data.actions.new(ob.name + "_act"); ad.action = act
    fc = act.fcurve_ensure_for_datablock(ob, path, index=idx) if hasattr(act, "fcurve_ensure_for_datablock") else act.fcurves.new(path, index=idx)
    f_, v_ = fr[::step], np.asarray(v, float)[::step]; fc.keyframe_points.add(len(f_)); co = np.empty(2*len(f_)); co[0::2] = f_; co[1::2] = v_; fc.keyframe_points.foreach_set("co", co); fc.keyframe_points.foreach_set("interpolation", np.ones(len(f_), int)); fc.update()
def pose(ob, x, y, z, pitch_up, roll_r, yaw):
    ob.rotation_mode = "YXZ"
    for i, v in enumerate((x, y, z)): key(ob, "location", i, v)
    for i, v in enumerate((pitch_up, roll_r, yaw)): key(ob, "rotation_euler", i, v)
E = {k[4:]: v for k, v in A.items() if k.startswith("ego_")}; P = {k[5:]: v for k, v in A.items() if k.startswith("lead_")}
pose(ego, E["x"], E["y"], E["z"] + E["heave"], E["grade"] - E["pitch"], E["bank"] + E["roll"], E["yaw"])
if have["lead"]:
    lr, lb = bpy.data.objects["LEAD_ROOT"], bpy.data.objects["LEAD_BODY"]; pose(lr, P["x"], P["y"], P["wz"], P["wgrade"], P["wbank"], P["yaw"])
    pose(lb, 0*P["x"], 0*P["x"], P["z"] + P["heave"] - P["wz"], P["grade"] - P["pitch"] - P["wgrade"], P["bank"] + P["roll"] - P["wbank"], 0*P["x"])
    st = 2.45*P["k"] + .004*P["ay"] - .95*gaussian_filter1d(P.get("slide_yaw", 0*P["k"]), 9)                    # path steer plus opposite lock in the slide
    for k in ("FL", "FR", "RL", "RR"):
        w = bpy.data.objects["LEAD_WHEEL_" + k]; w.rotation_mode = "XYZ"; key(w, "rotation_euler", 0, -P["spin"])       # spin about the axle first, then steer
        if k[0] == "F": key(w, "rotation_euler", 2, st)
    vl = sc.view_layers[0]; vl["lead_tail"] = 1.6; vl["lead_brake3"] = 0.0; br = np.clip((P["brake"] - .05) / .06, 0, 1)
    vl["lead_rain"] = 1.0; key(sc, 'view_layers["%s"]["lead_rain"]' % vl.name, 0, (((A["t"]*4.0) % 1.0) < .5).astype(float), SUB)          # rain light: blinks four times a second
    key(sc, 'view_layers["%s"]["lead_tail"]' % vl.name, -1 if False else 0, .55 + 1.5*br, SUB); key(sc, 'view_layers["%s"]["lead_brake3"]' % vl.name, 0, 1.6*br, SUB)
if have["world"] and "GRASS_RUTS" in bpy.data.objects: RUTS["rut_s"] = 0.0; key(RUTS, '["rut_s"]', 0, A["lead_s"] - 1.226, SUB)
if have["world"] and "TYRE_TRACKS" in bpy.data.objects: key(bpy.data.objects["TYRE_TRACKS"], '["track_t"]', 0, A["t"] - (.0135 if a.get("ext", "0") == "1" else 0), SUB)                    # swept water, rubber and mud appear behind each wheel
piv = bpy.data.objects.get("STEER_PIVOT")
if piv: piv.rotation_mode = "XYZ"; piv["steer_axis"] = 1; key(piv, "rotation_euler", 1, -np.radians(A["steer"]))
if piv and os.path.exists(R + "/out/wheel_shake.npy"):           # the rim trembles with the hands that hold it
    ws_ = np.load(R + "/out/wheel_shake.npy"); f_ = np.clip(A["t"]*25, 0, len(ws_) - 1); [key(piv, "location", i_, piv.location[i_] + np.interp(f_, np.arange(len(ws_)), ws_[:, i_])) for i_ in range(3)]; print("WHEEL SHAKE mm", (1000*np.abs(ws_).max(0)).round(2))
# ---------- camera on the cage, with measured mount shake (0.7 px rms at 1920)
def lag(u, f=6.5, z=.38, dt=1/200):                              # the mount is a stiff spring: it leans against every g and rings a little
    w = 2*math.pi*f; o = np.empty_like(u); o[0] = u[0]; v = 0.0
    for i in range(1, len(u)): v += (w*w*(u[i] - o[i-1]) - 2*z*w*v)*dt; o[i] = o[i-1] + v*dt
    return o
cam = L.hero_camera(parent=ego); cam.rotation_mode = "XYZ"; px = 1/791.0; vb = np.stack([(lambda s_: s_*(np.std(v_)/max(np.std(s_), 1e-9)))(gaussian_filter1d(v_, 3)) for v_ in A["vib"]]); amp = float(a.get("shake", 2.5)); gl = float(a.get("lean", 1.0)); gx, gy, gz = (lag(np.asarray(E[k], float)) for k in ("ax", "ay", "az")); deg = math.radians
lean_r = (deg(.17)*gx - deg(.05)*gz, -deg(.15)*gy, -deg(.11)*gy); lean_p = (-.0032*gy, -.0036*gx, -.0026*gz)
for i, (base, k) in enumerate(zip(L.CAM["euler"], (.80, .45, .66))): key(cam, "rotation_euler", i, math.radians(base) + vb[i]*k*px*amp + gl*lean_r[i])
for i, k in enumerate((.00018, .00015, .00022)): key(cam, "location", i, L.CAM["pos"][i] + vb[3+i]*k*amp + gl*lean_p[i])
if have["cockpit"]:
    import cockpit_anim; cockpit_anim.animate(R + "/out/telemetry.csv", buzz=float(a.get("buzz", 1.0)))
    if os.path.exists(R + "/out/screens/gopro_lag/f_0425.jpg"):   # the lag is baked into the files, so film frames 1-3 have a picture too
        for m_ in bpy.data.materials:
            for n_ in (m_.node_tree.nodes if m_.node_tree else []):
                if n_.type == "TEX_IMAGE" and n_.image and "gopro_feed" in n_.image.filepath: n_.image.source = "SEQUENCE"; n_.image.filepath = R + "/out/screens/gopro_lag/f_0001.jpg"; u_ = n_.image_user; u_.frame_start, u_.frame_offset, u_.frame_duration, u_.use_auto_refresh = 1, 0, 425, True; print("GOPRO", m_.name)
def darken(name, k):                                            # multiply a material's base colour without touching the source file
    m = bpy.data.materials.get(name)
    if not m: print("no material", name); return
    nt = m.node_tree; b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"); s_ = b.inputs["Base Color"]
    if s_.is_linked:
        x = nt.nodes.new("ShaderNodeMix"); x.data_type = "RGBA"; x.blend_type = "MULTIPLY"; x.inputs[0].default_value = 1; x.inputs[7].default_value = (k, k, k, 1); nt.links.new(s_.links[0].from_socket, x.inputs[6]); nt.links.new(x.outputs[2], s_)
    else: s_.default_value = [c*k for c in s_.default_value[:3]] + [1]
cs_ = bpy.data.materials.get("ck_carbon_seat"); b_ = cs_ and next((n_ for n_ in cs_.node_tree.nodes if n_.type == "BSDF_PRINCIPLED"), None)
if b_ and b_.inputs["Base Color"].is_linked:                    # the twill may only be sensed: in raking light it turned into corduroy
    nt_ = cs_.node_tree; x_ = nt_.nodes.new("ShaderNodeMix"); x_.data_type = "RGBA"; x_.inputs[0].default_value = float(a.get("twill", .22)); nt_.links.new(b_.inputs["Base Color"].links[0].from_socket, x_.inputs[6]); x_.inputs[7].default_value = (.0148, .0150, .0156, 1); nt_.links.new(x_.outputs[2], b_.inputs["Base Color"])
if have["cockpit"] and a.get("names", "1") == "0":
    import bmesh
    for q in [q for q in bpy.data.objects if q.name.startswith("SEAT_") and q.name.endswith("_print")]:
        bm = bmesh.new(); bm.from_mesh(q.data); bm.verts.ensure_lookup_table(); seen = set(); isl = []
        for v in bm.verts:
            if v.index in seen: continue
            st, g_ = [v], []; seen.add(v.index)
            while st:
                w_ = st.pop(); g_.append(w_)
                for e_ in w_.link_edges:
                    o_ = e_.other_vert(w_)
                    if o_.index not in seen: seen.add(o_.index); st.append(o_)
            isl.append(g_)
        bm.free(); q.hide_render = True; print("NAMES hidden", q.name)
m_ = bpy.data.materials.get("ck_leather_top")
if m_ and m_.use_nodes and a.get("ridge", "1") != "0":            # the crease along the dash top (car x .232 m) catches the sun and stood mirrored in the windscreen as a pale strip across the Porsche: darker leather there
    nt_ = m_.node_tree; b_ = next(n for n in nt_.nodes if n.type == "BSDF_PRINCIPLED"); tc_ = nt_.nodes.new("ShaderNodeTexCoord"); tc_.object = bpy.data.objects["EGO"]; sx_ = nt_.nodes.new("ShaderNodeSeparateXYZ"); nt_.links.new(tc_.outputs["Object"], sx_.inputs[0])
    s_ = nt_.nodes.new("ShaderNodeMath"); s_.operation = "SUBTRACT"; s_.inputs[1].default_value = .232; nt_.links.new(sx_.outputs[0], s_.inputs[0]); q_ = nt_.nodes.new("ShaderNodeMath"); q_.operation = "ABSOLUTE"; nt_.links.new(s_.outputs[0], q_.inputs[0])
    mr_ = nt_.nodes.new("ShaderNodeMapRange"); mr_.interpolation_type = "SMOOTHSTEP"; mr_.inputs[1].default_value = .006; mr_.inputs[2].default_value = .030; mr_.inputs[3].default_value = float(a.get("ridgek", .22)); mr_.inputs[4].default_value = 1; nt_.links.new(q_.outputs[0], mr_.inputs[0])
    mx_ = nt_.nodes.new("ShaderNodeMix"); mx_.data_type = "RGBA"; mx_.blend_type = "MULTIPLY"; mx_.inputs[0].default_value = 1; c_ = b_.inputs["Base Color"]
    if c_.is_linked: nt_.links.new(c_.links[0].from_socket, mx_.inputs[6])
    else: mx_.inputs[6].default_value = c_.default_value
    cc2_ = nt_.nodes.new("ShaderNodeCombineColor"); [nt_.links.new(mr_.outputs[0], cc2_.inputs[i]) for i in range(3)]; nt_.links.new(cc2_.outputs[0], mx_.inputs[7]); nt_.links.new(mx_.outputs[2], c_)
m_ = bpy.data.materials.get("ck_legend")
if m_ and m_.use_nodes:                                           # key legends a fifth weaker: at f/5.6 they are crisp enough
    nt_ = m_.node_tree
    for b_ in [n for n in nt_.nodes if n.type == "BSDF_PRINCIPLED"]:
        e_ = b_.inputs["Emission Strength"]
        if e_.is_linked: mm_ = nt_.nodes.new("ShaderNodeMath"); mm_.operation = "MULTIPLY"; mm_.inputs[1].default_value = .52; nt_.links.new(e_.links[0].from_socket, mm_.inputs[0]); nt_.links.new(mm_.outputs[0], e_)
        else: e_.default_value *= .52
for m_ in [m for m in bpy.data.materials if m.name.startswith("ck_glass_side") and m.use_nodes]:          # door glass: tinted, a little cooler. Clear, the verge beside us looked like another film than the one through the dirty windscreen
    for b_ in [n for n in m_.node_tree.nodes if n.type == "BSDF_TRANSPARENT" and not n.inputs[0].is_linked]:
        c_, k_ = b_.inputs[0].default_value, float(a.get("sideglass", .68)); b_.inputs[0].default_value = (c_[0]*k_*.94, c_[1]*k_*.97, c_[2]*k_*1.08, 1)
for m_ in [m for m in bpy.data.materials if m.name.startswith("EXT_Mechanics_aluminium") and m.use_nodes]:          # the 911's exhaust: dark heat-stained titanium. Polished it caught the sky as a white stub between the tips
    for b_ in [n for n in m_.node_tree.nodes if n.type == "BSDF_PRINCIPLED"]:
        for k_, v_ in (("Base Color", (.085, .078, .072, 1)), ("Roughness", .52)):
            for l_ in list(b_.inputs[k_].links): m_.node_tree.links.remove(l_)
            b_.inputs[k_].default_value = v_
for m_ in [m for m in bpy.data.materials if m.use_nodes]:          # the timer under the mirror and the centre screen are two devices: .2 s apart, not equal to the hundredth
    for n_ in [n for n in m_.node_tree.nodes if n.type == "TEX_IMAGE" and n.image and "timerb_" in n.image.filepath]: u_ = n_.image_user; u_.frame_start = 1; u_.frame_duration = NF - 5; u_.frame_offset = 5; print("TIMER leads by 5 frames")
m_ = bpy.data.materials.get("ck_start_red")
if m_ and a.get("startred", "1") != "0":                          # start cover: clear red with a hint of gloss instead of a milky pink face
    nt_ = m_.node_tree; b_ = next(n for n in nt_.nodes if n.type == "BSDF_PRINCIPLED")
    if b_.inputs["Coat Weight"].is_linked: mm_ = nt_.nodes.new("ShaderNodeMath"); mm_.operation = "MULTIPLY"; mm_.inputs[1].default_value = .45; nt_.links.new(b_.inputs["Coat Weight"].links[0].from_socket, mm_.inputs[0]); nt_.links.new(mm_.outputs[0], b_.inputs["Coat Weight"])
    else: b_.inputs["Coat Weight"].default_value *= .45
    b_.inputs["Specular IOR Level"].default_value = .12
    if b_.inputs["Base Color"].is_linked: mx_ = nt_.nodes.new("ShaderNodeMix"); mx_.data_type = "RGBA"; mx_.blend_type = "MULTIPLY"; mx_.inputs[0].default_value = 1; nt_.links.new(b_.inputs["Base Color"].links[0].from_socket, mx_.inputs[6]); mx_.inputs[7].default_value = (1.5, .82, .82, 1); nt_.links.new(mx_.outputs[2], b_.inputs["Base Color"])
if have["lead"] and "R2_ALU" in bpy.data.materials: darken("R2_ALU", float(a.get("neck", .60)))          # the tips of the wing supports stood against the sky like white teeth
if have["cockpit"]:
    darken("ck_leather_top", float(a.get("dash", .62)))            # black leather on top of the dash: in open shade it stood as light as the road
    g_ = bpy.data.materials.get("ck_glass_wind")
    if g_: 
        wn = next((n_ for n_ in g_.node_tree.nodes if n_.label == "WIND_REFL" or n_.name == "WIND_REFL"), None)
        for lb_n, k_a, dv in (("WIND_REFL", "windrefl", 1.25), ("WIND_FILM", "film", .42), ("WIND_GLOW", "glow", .36)):
            q_ = next((n_ for n_ in g_.node_tree.nodes if lb_n in (n_.label, n_.name)), None)
            if q_: q_.outputs[0].default_value = float(a.get(k_a, dv))
        if wn: pass
        else: print("no WIND_REFL node yet")
# ---------- memory guard: a trailing Subdivision modifier is handed to Cycles, which dices it absurdly fine through this lens (suit: 16.4 GB instead of 3.5). Keep Blender in charge of it
for o in bpy.data.objects:
    if o.type != "MESH" or not o.modifiers or o.modifiers[-1].type != "SUBSURF": continue
    if len(o.data.polygons) > 60000: o.modifiers[-1].show_render = False
    else: tm = o.modifiers.new("guard", "TRIANGULATE"); tm.min_vertices = 5
if os.path.exists(R + "/out/fx.blend") and a.get("fx", "1") != "0":
    coll("FX", R + "/out/fx.blend"); v_ = bpy.data.volumes["FX_DUST"]; v_.filepath = R + "/out/dust/" + os.path.basename(v_.filepath)          # absolute, so the sequence survives the append
    fo_ = bpy.data.objects.get("FX_DUST")                         # outside its own frames a sequence keeps the last picture it had: with frames rendered out of order (cloud) dust of a later moment stood on the road at 272 and 274
    if fo_:
        for f_, h_ in ((1, True), (v_.frame_start, False), (v_.frame_start + v_.frame_duration, True)): fo_.hide_render = h_; fo_.keyframe_insert("hide_render", frame=f_)
        print("DUST visible", v_.frame_start, "to", v_.frame_start + v_.frame_duration - 1)
        nt_ = fo_.data.materials[0].node_tree; pv_ = next(n for n in nt_.nodes if n.type == "PRINCIPLED_VOLUME"); dn_ = pv_.inputs["Density"]
        if dn_.is_linked:                                         # the cloud grows over ten frames instead of standing there after two
            mu_ = nt_.nodes.new("ShaderNodeMath"); mu_.name = "DUST_GROW"; mu_.operation = "MULTIPLY"; nt_.links.new(dn_.links[0].from_socket, mu_.inputs[0]); nt_.links.new(mu_.outputs[0], dn_)
            for f_, g_ in ((275, .30), (278, .38), (281, .60), (284, .84), (288, 1.0), (325, 1.0), (339, .0)): mu_.inputs[1].default_value = g_; mu_.inputs[1].keyframe_insert("default_value", frame=f_)
            print("DUST grows")
        ek_ = float(a.get("earth", .50))                          # damp earth, not sand: the verge is wet too
        for r_ in [n for n in fo_.data.materials[0].node_tree.nodes if n.type == "VALTORGB"]:
            for e_, c_ in zip(r_.color_ramp.elements, ((.86, .70, .52), (.50, .345, .215))): e_.color = (c_[0]*ek_*1.05, c_[1]*ek_, c_[2]*ek_*.92, 1)
SPR = next((R + "/out/" + q for q in ("spray_r3", "spray_r2") if os.path.exists(R + "/out/" + q + "/meta.json") and a.get("rev", "2") != "1"), R + "/out/spray"); print("SPRAY", SPR)
if have["lead"] and os.path.exists(SPR + "/meta.json") and a.get("spray", "1") != "0":                 # tyre mist, carried in the Porsche's frame
    import json; j_ = json.load(open(SPR + "/meta.json")); v_ = bpy.data.volumes.new("SPRAY"); v_.filepath = SPR + "/s_0001.vdb"; v_.is_sequence = True; v_.frame_start = 1; v_.frame_duration = j_["frames"]; v_.frame_offset = 0; v_.sequence_mode = "CLIP"
    sm = bpy.data.materials.new("SPRAY"); sm.use_nodes = True; nt_ = sm.node_tree; nt_.nodes.clear(); o_ = nt_.nodes.new("ShaderNodeOutputMaterial"); p_ = nt_.nodes.new("ShaderNodeVolumePrincipled"); p_.inputs["Color"].default_value = (.93, .95, .97, 1); p_.inputs["Density"].default_value = float(a.get("sprayd", .032)); p_.inputs["Anisotropy"].default_value = .62; nt_.links.new(p_.outputs[0], o_.inputs["Volume"]); v_.materials.append(sm)
    vo = bpy.data.objects.new("SPRAY", v_); sc.collection.objects.link(vo); vo.parent = bpy.data.objects["LEAD_ROOT"]; vo.location = [q + j_["vx"]/2 for q in j_["lo"]]
# ---------- direct low sun breaking through the trees from the right (the forest has natural gaps on this bearing)
kd = bpy.data.lights.new("KEYSUN", "SUN"); kd.energy = float(a.get("key", 9.0)); kd.angle = math.radians(float(a.get("keysize", .9))); kd.color = (1.0, .80, .58); ko = bpy.data.objects.new("KEYSUN", kd); sc.collection.objects.link(ko); ko.hide_render = kd.energy <= 0; ko.lightgroup = "key"
kz, ke = math.radians(float(a.get("keyaz", -48))), math.radians(float(a.get("keyel", 17))); ko.rotation_euler = Vector((math.cos(kz)*math.cos(ke), math.sin(kz)*math.cos(ke), math.sin(ke))).to_track_quat("Z", "Y").to_euler()
# ---------- the cabin's own low sun. The real 17 degree sun never reaches the helmet (ray-traced), so cockpit and driver get a lower one, steered through the shot.
# It is a small emissive disc travelling with the car 9 m off its right side; the forest-edge mask lives in its emission (looked up where each ray would cross the tree line), already smeared by one shutter of travel.
# Shadow linking did the same job at 5-7 times the render time.
if float(a.get("cabin", 8)) > 0 and os.path.exists(R + "/out/gobo.json") and (have["cockpit"] or have["driver"]):
    import json; CD = float(a.get("cdist", 9.0)); TL = 4.0; CR = CD*math.tan(math.radians(.62)); EA = float(a.get("cabin", 8)); AIM = Vector((-.30, .12, .92))
    CH = np.array([(0, 38, 24), (1.3, 52, 20), (2.6, 57, 24), (3.7, 45, 29), (4.9, 33, 26), (6.2, 48, 22), (7.3, 60, 24), (8.4, 50, 28), (9.5, 36, 24), (11.0, 40, 25), (12.2, 55, 21), (13.0, 62, 25), (14.2, 52, 23), (15.6, 42, 25), (17, 36, 22)], float)      # time, degrees right of ahead, degrees up. From ahead, through the windscreen: our lens sits behind the driver's right shoulder, so light from the side was light from the camera and flattened every form; now it models them and the pillar's shadow sweeps across him
    t_ = A["t"]; hs = gaussian_filter1d(np.unwrap(E["yaw"]), 90); swing = np.degrees(np.unwrap(E["yaw"]) - hs)               # quick yaw still swings the beam through the car
    az_c = np.radians(gaussian_filter1d(np.interp(t_, CH[:, 0], CH[:, 1]), 70) + swing + float(a.get("caz", 0))); el_c = np.radians(gaussian_filter1d(np.interp(t_, CH[:, 0], CH[:, 2]), 70) - .8*np.degrees(E["roll"]) + float(a.get("cel", 0)))
    dl = np.stack([np.sin(az_c)*np.cos(el_c), np.cos(az_c)*np.cos(el_c), np.sin(el_c)], 1); nn = 24; me = bpy.data.meshes.new("CABINSUN"); me.from_pydata([(CR*math.cos(2*math.pi*i/nn), CR*math.sin(2*math.pi*i/nn), 0) for i in range(nn)], [], [list(range(nn))])
    co = bpy.data.objects.new("CABINSUN", me); sc.collection.objects.link(co); co.parent = ego; co.rotation_mode = "QUATERNION"; co.lightgroup = "cabin"; [setattr(co, k_, False) for k_ in ("visible_camera", "visible_shadow", "visible_volume_scatter", "visible_diffuse")]
    Q = []; q0 = None
    for v in dl[::SUB]: q = Vector(-v).to_track_quat("Z", "Y"); q = -q if q0 is not None and q.dot(q0) < 0 else q; Q.append(tuple(q)); q0 = q               # front face towards the car
    Q = np.array(Q); [key(co, "rotation_quaternion", i, np.repeat(Q[:, i], SUB)[:len(t_)], SUB) for i in range(4)]; [key(co, "location", i, AIM[i] + dl[:, i]*CD, SUB) for i in range(3)]
    gj = json.load(open(R + "/out/gobo.json")); cm = bpy.data.materials.new("CABINSUN"); cm.use_nodes = True; me.materials.append(cm); cm.cycles.emission_sampling = "FRONT"; nt = cm.node_tree; nt.nodes.clear(); N, K = nt.nodes.new, nt.links.new
    def val(name, v): vn = N("ShaderNodeValue"); vn.name = name; key(nt, 'nodes["%s"].outputs[0].default_value' % name, 0, v, SUB); return vn.outputs[0]
    def mth(op, x, y): m_ = N("ShaderNodeMath"); m_.operation = op; [K(q, m_.inputs[i]) if hasattr(q, "is_output") else setattr(m_.inputs[i], "default_value", q) for i, q in enumerate((x, y))]; return m_.outputs[0]
    # a ray leaves the disc towards the cabin along Incoming; TL metres on it crosses the tree line
    ge = N("ShaderNodeNewGeometry"); hd = np.unwrap(E["yaw"]); fx_, fy_ = val("FX", -np.sin(hd)), val("FY", np.cos(hd)); sx = N("ShaderNodeSeparateXYZ"); K(ge.outputs["Incoming"], sx.inputs[0])
    along = mth("MULTIPLY", mth("ADD", mth("MULTIPLY", sx.outputs[0], fx_), mth("MULTIPLY", sx.outputs[1], fy_)), TL); smid = val("S", A["ego_s"] + AIM[1] + dl[:, 1]*CD); zmid = val("Z", AIM[2] + dl[:, 2]*CD)
    u_ = mth("DIVIDE", mth("SUBTRACT", mth("ADD", smid, along), gj["S0"]), gj["S1"] - gj["S0"]); v_ = mth("DIVIDE", mth("SUBTRACT", mth("ADD", mth("MULTIPLY", sx.outputs[2], TL), zmid), gj["V0"]), gj["V1"] - gj["V0"])
    cx = N("ShaderNodeCombineXYZ"); K(u_, cx.inputs[0]); K(v_, cx.inputs[1]); ti = N("ShaderNodeTexImage"); ti.image = bpy.data.images.load(R + ("/out/gobo_soft.png" if os.path.exists(R + "/out/gobo_soft.png") else "/out/gobo_mb.png")); ti.image.colorspace_settings.name = "Non-Color"; ti.extension = "EXTEND"; K(cx.outputs[0], ti.inputs[0])
    em = N("ShaderNodeEmission"); em.inputs[0].default_value = (1.0, .865, .70, 1); K(mth("MULTIPLY", ti.outputs[0], EA*CD*CD/(math.pi*CR*CR)), em.inputs[1]); ou = N("ShaderNodeOutputMaterial"); K(em.outputs[0], ou.inputs[0])
    lr_ = bpy.data.collections.new("LL_CABIN"); lx_ = bpy.data.collections.new("LL_NOT_CABIN")
    for c_ in [bpy.data.collections[k_] for k_ in ("COCKPIT", "DRIVER") if k_ in bpy.data.collections]: lr_.children.link(c_); lx_.children.link(c_)
    for q in lx_.collection_children: q.light_linking.link_state = "EXCLUDE"
    for q in [q for q in bpy.data.objects if "visor_glass" in q.name or "visor_tearoff" in q.name]: lr_.objects.link(q)      # a sheet of gold in the sun clips to a glowing plate: the visor mirrors the cabin and the windscreen instead
    for q in lr_.collection_objects: q.light_linking.link_state = "EXCLUDE"
    co.light_linking.receiver_collection = lr_; ko.light_linking.receiver_collection = lx_
# ---------- windscreen fill: a small soft panel's worth of sky on the driver only, no reflections of its own
if have["driver"] and float(a.get("fill", 3.8)) > 0:
    fd = bpy.data.lights.new("FILL", "AREA"); fd.shape = "RECTANGLE"; fd.size, fd.size_y = 1.15, .40; fd.energy = float(a.get("fill", 3.8)); fd.color = (.90, .955, 1.0); fo = bpy.data.objects.new("FILL", fd); sc.collection.objects.link(fo); fo.parent = ego; fo.location = (.10, 1.02, 1.02); fo.rotation_euler = (Vector((.10, 1.02, 1.02)) - Vector((-.30, .12, .55))).to_track_quat("Z", "Y").to_euler(); fo.lightgroup = "fill"
    if os.path.exists(R + "/out/gobo_mb.png"):                   # it breathes with the forest: less sky under closed trees, flicker between trunks
        import json; gi_ = bpy.data.images.load(R + "/out/gobo_mb.png"); gi_.colorspace_settings.name = "Non-Color"; gj_ = json.load(open(R + "/out/gobo.json")); W_, H_ = gi_.size; px_ = np.empty(W_*H_*4, np.float32); gi_.pixels.foreach_get(px_); row = px_.reshape(H_, W_, 4)[int(H_*6/30):int(H_*11/30), :, 0].mean(0); bpy.data.images.remove(gi_)
        lt = np.interp(A["ego_s"] + 4, np.linspace(gj_["S0"], gj_["S1"], W_), row); lt = gaussian_filter1d(lt, 9)*.62 + gaussian_filter1d(lt, 45)*.38; key(fd, "energy", 0, fd.energy*(.36 + 1.02*lt), SUB); print("FILL", round(float(fd.energy), 2), "x", (.36 + 1.02*lt).min().round(2), "..", (.36 + 1.02*lt).max().round(2))
    fo.visible_glossy = False; fo.visible_camera = False; fo.visible_transmission = False
    ld_ = bpy.data.collections.new("LL_DRIVER"); ld_.children.link(bpy.data.collections["DRIVER"]); fo.light_linking.receiver_collection = ld_
# ---------- daylight through the two side windows, on everything in the cabin: gives seat shells, cage tubes and belts a soft edge, so nothing next to the lit suit is a black hole
ldx = bpy.data.collections.new("LL_DAY_NOT")                      # mirrors, visor and cover glasses must not show the panels
for q in [q for q in bpy.data.objects if q.type == "MESH" and any(k_ in q.name.lower() for k_ in ("mirror_glass", "mirror_mirror", "visor_glass", "gp_glass", "gp_front", "screen_", "glass_wind"))]: ldx.objects.link(q)
for q in ldx.collection_objects: q.light_linking.link_state = "EXCLUDE"
ldr_ = bpy.data.collections.new("LL_DAYR_NOT"); [ldr_.objects.link(q) for q in ldx.objects]; (ldr_.children.link(bpy.data.collections["DRIVER"]) if have["driver"] else None)      # the right-hand panel sits on the camera's side: on the driver it reads as a lamp next to the lens
for q in list(ldr_.collection_objects) + list(ldr_.collection_children): q.light_linking.link_state = "EXCLUDE"
for nm_, pos_, aim_, sz_, w_ in (("DAY_L", (-.90, -.10, 1.12), (-.30, -.42, .58), (.80, .20), float(a.get("dayl", 6))), ("DAY_R", (.96, -.28, 1.12), (-.12, -.22, .52), (.85, .22), float(a.get("dayr", 2.6)))):
    if w_ <= 0 or not (have["cockpit"] or have["driver"]): continue
    dl_ = bpy.data.lights.new(nm_, "AREA"); dl_.shape = "RECTANGLE"; dl_.size, dl_.size_y = sz_; dl_.energy = w_; dl_.color = (.88, .945, 1.0); dl_.spread = math.radians(150); do_ = bpy.data.objects.new(nm_, dl_); sc.collection.objects.link(do_); do_.parent = ego; do_.location = pos_; do_.rotation_euler = (Vector(pos_) - Vector(aim_)).to_track_quat("Z", "Y").to_euler(); do_.lightgroup = "day"; do_.light_linking.receiver_collection = (ldr_ if nm_ == "DAY_R" else ldx); do_.visible_camera = False; do_.visible_volume_scatter = False; do_.visible_glossy = False
    if "lt" in globals(): key(dl_, "energy", 0, w_*(.36 + 1.02*lt), SUB)
# ---------- what comes in through the rear glass behind the camera: reaches only the seat backs, the cage, belts and leads in the foreground, never the suit (that would be a lamp beside the lens)
if have["cockpit"] and float(a.get("rear", 1.8)) > 0:
    rc_ = bpy.data.collections.new("LL_REAR"); n_r = 0
    for q in bpy.data.objects:
        if q.type in ("MESH", "CURVE") and (q.name.startswith(("SEAT_", "CAGE_", "BELT_", "NET", "LOOM", "EXT_", "KICK", "PDM", "DRV_Belt_sho", "DRV_Lead", "DRV_Hans", "DRV_Slide"))): rc_.objects.link(q); n_r += 1
    for nm_, pos_, aim_, sz_, w_ in (("REAR_L", (-.62, -1.05, 1.02), (-.42, -.20, .55), (.42, .26), float(a.get("rear", 1.8))), ("REAR_R", (.55, -1.00, 1.00), (.42, -.15, .50), (.42, .26), .55*float(a.get("rear", 1.8)))):
        rl_ = bpy.data.lights.new(nm_, "AREA"); rl_.shape = "RECTANGLE"; rl_.size, rl_.size_y = sz_; rl_.energy = w_; rl_.color = (.84, .93, 1.0); ro_ = bpy.data.objects.new(nm_, rl_); sc.collection.objects.link(ro_); ro_.parent = ego; ro_.location = pos_; ro_.rotation_euler = (Vector(pos_) - Vector(aim_)).to_track_quat("Z", "Y").to_euler(); ro_.lightgroup = "day"; ro_.visible_camera = False; ro_.visible_volume_scatter = False; ro_.visible_glossy = False; ro_.light_linking.receiver_collection = rc_
        if "lt" in globals(): key(rl_, "energy", 0, w_*(.55 + .80*lt), SUB)
    dc_ = bpy.data.lights.new("DAY_C", "AREA"); dc_.shape = "RECTANGLE"; dc_.size, dc_.size_y = .70, .40; dc_.energy = float(a.get("dayc", 2.6)); dc_.color = (.88, .945, 1.0); dc_.spread = math.radians(160); dj_ = bpy.data.objects.new("DAY_C", dc_); sc.collection.objects.link(dj_); dj_.parent = ego; dj_.location = (.25, -.45, 1.09); dj_.rotation_euler = (Vector((.25, -.45, 1.09)) - Vector((-.19, -.12, .80))).to_track_quat("Z", "Y").to_euler(); dj_.lightgroup = "day"; dj_.visible_camera = False; dj_.visible_volume_scatter = False; dj_.visible_glossy = False      # place found by the cockpit with rays: sees the visible side of both seat shells
    cc_ = bpy.data.collections.new("LL_SEATS"); [cc_.objects.link(q) for q in bpy.data.objects if q.type in ("MESH", "CURVE") and q.name.startswith(("SEAT_", "PAD", "INTERCOM", "COIL", "DRV_Lead"))]; dj_.light_linking.receiver_collection = cc_
    if "lt" in globals(): key(dc_, "energy", 0, dc_.energy*(.36 + 1.02*lt), SUB)
    dg2_ = bpy.data.lights.new("DAY_C_G", "AREA"); dg2_.shape = "RECTANGLE"; dg2_.size, dg2_.size_y = 1.10, .30; dg2_.energy = float(a.get("dayc", 2.6))*float(a.get("seatgloss", .10)); dg2_.color = (.80, .91, 1.0); dg2_.spread = math.radians(160); dgo_ = bpy.data.objects.new("DAY_C_G", dg2_); sc.collection.objects.link(dgo_); dgo_.parent = ego; dgo_.rotation_euler = dj_.rotation_euler; dgo_.location = dj_.location + dj_.rotation_euler.to_matrix() @ Vector((0, 0, .002)); dgo_.lightgroup = "day"; dgo_.visible_camera = False; dgo_.visible_volume_scatter = False; dgo_.visible_diffuse = False; dgo_.light_linking.receiver_collection = cc_            # the lacquer shows only a hint of it. It stands 2 mm behind DAY_C: in one plane a ray hits either of the two, and which one changed from frame to frame (seat strip dark and a pale patch on the shell for whole stretches)
    bd_ = next((q for q in bpy.data.objects if q.name.startswith("WHEEL_BADGE")), None)
    if bd_ and float(a.get("hub", 2.4)) > 0:                     # roof light falling on the wheel: badge, facets and spokes read in the shade too
        bpy.context.view_layer.update(); h_ = ego.matrix_world.inverted() @ bd_.matrix_world.translation; hc_ = bpy.data.collections.new("LL_WHEEL"); [hc_.objects.link(q) for q in bpy.data.objects if q.type in ("MESH", "CURVE") and q.name.startswith(("WHEEL_", "PADDLE"))]
        hl_ = bpy.data.lights.new("HUB", "AREA"); hl_.shape = "RECTANGLE"; hl_.size, hl_.size_y = .34, .20; hl_.energy = float(a.get("hub", 2.4)); hl_.color = (.90, .95, 1.0); ho_ = bpy.data.objects.new("HUB", hl_); sc.collection.objects.link(ho_); ho_.parent = ego; ho_.location = h_ + Vector((.27, -.10, .36)); ho_.rotation_euler = (ho_.location - h_).to_track_quat("Z", "Y").to_euler(); ho_.lightgroup = "day"; ho_.visible_camera = False; ho_.visible_volume_scatter = False; ho_.light_linking.receiver_collection = hc_
        if "lt" in globals(): key(hl_, "energy", 0, hl_.energy*(.55 + .75*lt), SUB)
        print("HUB light on", len(hc_.objects), "wheel parts at", [round(v, 2) for v in h_])
    print("REAR light on", n_r, "parts, DAY_C on", len(cc_.objects))
# ---------- "sun": a bright, soft break in the cloud straight down the road corridor
SE = float(a.get("sun", 2.4)); sd = bpy.data.lights.new("SUN", "SUN"); sd.energy = SE; sd.angle = math.radians(float(a.get("sunsize", 34))); sd.color = (1.0, .955, .90); so = bpy.data.objects.new("SUN", sd); sc.collection.objects.link(so); so.hide_render = SE <= 0
az_, el_ = math.radians(float(a.get("sunaz", 58))), math.radians(float(a.get("sunel", 28))); so.rotation_euler = Vector((math.cos(az_)*math.cos(el_), math.sin(az_)*math.cos(el_), math.sin(el_))).to_track_quat("Z", "Y").to_euler(); sd.lightgroup if False else None; so.lightgroup = "sun"
# ---------- sky
w = bpy.data.worlds.new("SKY"); sc.world = w; w.use_nodes = True; nt = w.node_tree; bg = nt.nodes["Background"]; env = nt.nodes.new("ShaderNodeTexEnvironment"); env.image = bpy.data.images.load(f"{R}/assets/hdri/{HDRI}_4k.exr"); mp = nt.nodes.new("ShaderNodeMapping"); tc = nt.nodes.new("ShaderNodeTexCoord"); mp.inputs["Rotation"].default_value[2] = math.radians(ROT)
nt.links.new(tc.outputs["Generated"], mp.inputs[0]); nt.links.new(mp.outputs[0], env.inputs[0]); nt.links.new(env.outputs[0], bg.inputs[0]); bg.inputs[1].default_value = float(a.get("sky", .742)); w.cycles.sampling_method = "MANUAL"; w.cycles.sample_map_resolution = 2048; w.lightgroup = "sky"
for n_ in ("sky", "sun", "key", "cabin", "fill", "day", "screens", "lamps"): sc.view_layers[0].lightgroups.add(name=n_)
if have["lead"] and SE > 0:                                      # the wide soft sun mirrored in the Porsche's rear window as a white sheet: its light stays, its mirror image drops to a fifth
    nl_ = bpy.data.collections.new("LL_NOT_LEAD"); nl_.children.link(bpy.data.collections["LEAD"])
    [nl_.objects.link(q) for q in bpy.data.objects if q.name.startswith("GLASS_")]                                   # and its 34 degree disc must not stand mirrored in our own glass (a pale moon in the sky)
    for q in list(nl_.collection_children) + list(nl_.collection_objects): q.light_linking.link_state = "EXCLUDE"
    so.light_linking.receiver_collection = nl_; ol_ = bpy.data.collections.new("LL_LEAD"); ol_.children.link(bpy.data.collections["LEAD"])
    for nm_, f_, dif_ in (("SUN_LEAD_D", 1.0, True), ("SUN_LEAD_G", float(a.get("leadgloss", .20)), False)):
        d_ = sd.copy(); d_.name = nm_; d_.energy = SE*f_; o_ = bpy.data.objects.new(nm_, d_); sc.collection.objects.link(o_); o_.rotation_euler = so.rotation_euler; o_.lightgroup = "sun"; o_.visible_glossy = not dif_; o_.visible_diffuse = dif_; o_.light_linking.receiver_collection = ol_
if a.get("ext", "0") == "1" and os.path.exists(R + "/" + a.get("extfile", "out/ego_ext.blend")):      # our own race car from outside: reel only, the film never loads it
    import ego_ext; ego_ext.attach(coll("EGO_EXT", R + "/" + a.get("extfile", "out/ego_ext.blend")), ego, A, key, sc, SUB); print("EGO_EXT on")
L.gpu(int(a.get("spp", 256))); sc.render.use_motion_blur = True; sc.render.motion_blur_shutter = .5; sc.render.motion_blur_position = "CENTER"
# ---------- the camera: full-frame VENICE 2 class sensor behind a 10 mm f/5.6 class ultra-wide (as the car cameras on F1 were matched to VENICE 2 with Voigtlander glass)
cam.data.lens = 10; cam.data.dof.use_dof = True; cam.data.dof.focus_distance = float(a.get("focus", .95)); cam.data.dof.aperture_fstop = float(a.get("fstop", 5.6)); cam.data.dof.aperture_blades = 10; cam.data.dof.aperture_rotation = .3
sc.render.motion_blur_shutter = float(a.get("shutter", .54)); sc.cycles.rolling_shutter_type = "TOP"; sc.cycles.rolling_shutter_duration = .81                      # 180 degree exposure per line (20 ms) + about 5 ms read-out down the frame
for o in [ego, cam] + ([bpy.data.objects["LEAD_ROOT"]] if have["lead"] else []): pass
try:
    import cockpit_glass as cg_
    if hasattr(cg_, "water"): print("WATER", cg_.water(float(a.get("water", 1))))
except Exception as e_: print("WATER failed", repr(e_)[:300])
try:                                                             # the dirt on the windscreen gets the cabin's moving sun for itself
    import cockpit_glass; print("DIRT SUN", cockpit_glass.dirt_sun())
except Exception as e_: print("DIRT SUN failed", repr(e_)[:300])
sc.render.film_transparent = False; sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"; sc.view_settings.exposure = EV
bpy.ops.wm.save_as_mainfile(filepath=OUT, compress=False); print("ASSEMBLED", have, "frames", NF, OUT)
