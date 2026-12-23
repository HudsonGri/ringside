"""The world seen from outside the car (reel). install() in an assembled scene; from the command line: blender -b scenes/R5.blend -P scripts/reel_world.py -P scripts/reel_test.py -- ...
The shot's soft break in the cloud (lamp SUN) is made for a lens one metre above the road; seen from a drone it stands mirrored in the wet road as a white sheet. So the world gets its light unchanged, but the lamp's mirror image only at GLOSS."""
import bpy, sys, os, json
GLOSS = .07
def detail(graze=.50):
    """surfaces that the film camera only sees from the road: chain-link from above, meadows from the air, stems above ten metres, painted lines under a white sky. Baked into out/world_reel.blend (reel_bake.py); does nothing there"""
    if any(m.get("reel") for m in bpy.data.materials): print("REEL WORLD: world_reel.blend, surfaces are baked in"); return
    def tex(t, sc_, det, ro, k=None, coord="Generated"):
        n = t.nodes.new("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = sc_; n.inputs["Detail"].default_value = det; n.inputs["Roughness"].default_value = ro
        c = t.nodes.new("ShaderNodeNewGeometry").outputs["Position"] if coord == "World" else t.nodes.new("ShaderNodeTexCoord").outputs["Object"]
        if k: mp = t.nodes.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = k; t.links.new(c, mp.inputs[0]); c = mp.outputs[0]
        t.links.new(c, n.inputs["Vector"]); return n.outputs["Fac"]
    def ramp(t, v, a, b, c, d): r = t.nodes.new("ShaderNodeMapRange"); [setattr(r.inputs[i + 1], "default_value", x) for i, x in enumerate((a, b, c, d))]; t.links.new(v, r.inputs[0]); return r.outputs[0]
    def mix(t, f, a, b, mode="MIX"):
        m = t.nodes.new("ShaderNodeMix"); m.data_type = "RGBA"; m.blend_type = mode
        for i, v in ((0, f), (6, a), (7, b)): t.links.new(v, m.inputs[i]) if hasattr(v, "node") else setattr(m.inputs[i], "default_value", v if i == 0 else (*v, 1))
        return m.outputs[2]
    done = []
    for o in bpy.data.objects:      # pale boles: the bark mesh ends at 10.5 m, above it the strand was dark
        if o.name.startswith("darkpole_3") and o.type == "CURVES" and o.data.materials and o.data.materials[0].name == "W_slopebark":
            c_ = o.data.materials[0].copy(); c_.name = "W_palebark"; o.data.materials[0] = c_
            for q in c_.node_tree.nodes:
                if q.type == "MIX" and q.data_type == "RGBA" and abs(q.inputs[6].default_value[0] - .078) < 2e-3: q.inputs[6].default_value = (.215, .204, .178, 1); done.append("W_palebark")
    for m in list(bpy.data.materials):
        t = m.node_tree
        if not t: continue
        if m.name == "W_chainlink":
            for q in t.nodes:
                if q.type == "MATH" and q.operation == "MINIMUM" and abs(q.inputs[1].default_value - .125) < 1e-3: q.inputs[1].default_value = .035; done.append(m.name)
        for b in [q for q in t.nodes if q.type == "BSDF_PRINCIPLED" and q.inputs["Base Color"].is_linked and (m.name == "W_mid" or m.name in ("W_beech", "W_openbark", "W_slopebark", "W_palebark", "W_ground"))]:
            src = b.inputs["Base Color"].links[0].from_socket
            if m.name == "W_mid":      # meadows and clearings: tufts, old straw, wet hollows, tracks
                c = mix(t, .62, src, mix(t, ramp(t, tex(t, .06, 8, .68, None, "World"), .36, .64, 0., 1.), (.052, .056, .018), (.118, .092, .040))); c = mix(t, ramp(t, tex(t, .19, 8, .70, None, "World"), .49, .63, 0., .80), c, (.150, .112, .052)); c = mix(t, ramp(t, tex(t, .035, 6, .62, None, "World"), .52, .66, 0., .70), c, (.030, .033, .013)); c = mix(t, 1., c, ramp(t, tex(t, .24, 9, .74, None, "World"), .33, .67, .46, 1.50), "MULTIPLY"); c = mix(t, 1., c, ramp(t, tex(t, .75, 9, .76, None, "World"), .30, .70, .42, 1.55), "MULTIPLY"); c = mix(t, 1., c, ramp(t, tex(t, 1., 7, .72, (1.1, 5.5, 1.), "World"), .32, .68, .60, 1.38), "MULTIPLY"); c = mix(t, 1., c, ramp(t, tex(t, 4.6, 6, .78, None, "World"), .32, .68, .55, 1.42), "MULTIPLY")
            elif m.name == "W_ground":      # the verge seen as an area: worn, wet, leaves trodden in; less saturated
                h = t.nodes.new("ShaderNodeHueSaturation"); h.inputs["Hue"].default_value = .478; h.inputs["Saturation"].default_value = .74; h.inputs["Value"].default_value = .84; t.links.new(src, h.inputs["Color"]); c = mix(t, 1., mix(t, .16, h.outputs[0], (.085, .076, .030)), ramp(t, tex(t, .42, 8, .70, None, "World"), .30, .70, .62, 1.30), "MULTIPLY"); c = mix(t, ramp(t, tex(t, 1.5, 7, .70, None, "World"), .52, .68, 0., .55), c, (.060, .046, .022))
            else: c = mix(t, 1., src, ramp(t, tex(t, 1., 9, .74, (13., 13., 2.6)), .30, .70, .50, 1.42), "MULTIPLY"); c = mix(t, ramp(t, tex(t, 1., 5, .6, (1.7, 1.7, .55)), .50, .66, 0., .55), c, (.052, .060, .026)); c = mix(t, ramp(t, tex(t, 1., 4, .6, (6., 6., .5)), .60, .74, 0., .60), c, (.030, .027, .022))      # fissures, algae on the weather side, run-off
            t.links.new(c, b.inputs["Base Color"]); done.append(m.name)
    for m in bpy.data.materials:      # painted lines and letters mirror less than the water round them, so they stay readable against the light
        t = m.node_tree
        if not t or not m.name.startswith(("W_asphalt", "W_tyretracks")): continue
        P = next((q for q in t.nodes if q.type == "TEX_IMAGE" and q.image and "road_paint" in q.image.name), None); X = [q for q in t.nodes if q.type == "MIX_SHADER" and q.inputs[1].is_linked and q.inputs[1].links[0].from_node.type == "BSDF_DIFFUSE" and q.inputs[2].is_linked and q.inputs[2].links[0].from_node.type == "BSDF_PRINCIPLED" and q.inputs[0].is_linked]
        if not P or not X: print("REEL WORLD: no paint mix in", m.name); continue
        x = X[0]; f = x.inputs[0].links[0].from_socket; k = ramp(t, P.outputs["Alpha"], .12, .60, 1., .05); u = t.nodes.new("ShaderNodeMath"); u.operation = "MULTIPLY"; t.links.new(f, u.inputs[0]); t.links.new(k, u.inputs[1]); out = u.outputs[0]
        if graze < 1:      # looking back against the light at a very flat angle the film turned into one white sheet: half the mirror there, all of it from fourteen degrees upwards
            ge = t.nodes.new("ShaderNodeNewGeometry"); dt = t.nodes.new("ShaderNodeVectorMath"); dt.operation = "DOT_PRODUCT"; t.links.new(ge.outputs["True Normal"], dt.inputs[0]); t.links.new(ge.outputs["Incoming"], dt.inputs[1]); w = t.nodes.new("ShaderNodeMath"); w.operation = "MULTIPLY"; t.links.new(out, w.inputs[0]); t.links.new(ramp(t, dt.outputs["Value"], .10, .24, graze, 1.), w.inputs[1]); out = w.outputs[0]
        t.links.new(out, x.inputs[0]); done.append(m.name + " lines")
    for m in bpy.data.materials:
        if m.name in done: m["reel"] = 1
    print("REEL WORLD detail:", sorted(set(done)))
def mist():
    """wide, soft mist for cameras outside, behind both cars (reel_spray.py)"""
    R = os.path.expanduser("~/ring"); v = bpy.data.objects.get("SPRAY")
    if not v or not os.path.exists(R + "/out/spray_reel/meta.json"): return
    for nm, d, par in (("SPRAY", "spray_reel", "LEAD_ROOT"), ("SPRAY_EGO", "spray_reel_ego", "EGO")):
        if not os.path.exists(f"{R}/out/{d}/meta.json") or par not in bpy.data.objects: continue
        j = json.load(open(f"{R}/out/{d}/meta.json")); o = bpy.data.objects.get(nm)
        if not o: o = bpy.data.objects.new(nm, bpy.data.volumes.new(nm)); bpy.context.scene.collection.objects.link(o); [o.data.materials.append(m) for m in v.data.materials]; o.parent = bpy.data.objects[par]
        q = o.data; q.filepath = f"{R}/out/{d}/s_0001.vdb"; q.is_sequence = True; q.frame_start = 1; q.frame_duration = j["frames"]; q.frame_offset = 0; q.sequence_mode = "CLIP"; o.location = [c + j["vx"] / 2 for c in j["lo"]]; print("REEL WORLD mist:", nm, d)
def install(gloss=GLOSS, graze=.50):
    so = bpy.data.objects.get("SUN")
    if not so or "SUN_WORLD_D" in bpy.data.objects or "WORLD" not in bpy.data.collections: return False
    detail(graze); mist(); sc = bpy.context.scene; W = bpy.data.collections["WORLD"]; rc = so.light_linking.receiver_collection
    if rc is None: rc = bpy.data.collections.new("LL_NOT_WORLD"); so.light_linking.receiver_collection = rc
    if W.name not in rc.children: rc.children.link(W)
    for c_, q in zip(rc.children, rc.collection_children):
        if c_ == W: q.light_linking.link_state = "EXCLUDE"
    ow = bpy.data.collections.new("LL_WORLD"); ow.children.link(W)
    for nm, f, dif in (("SUN_WORLD_D", 1., True), ("SUN_WORLD_G", gloss, False)):
        d = so.data.copy(); d.name = nm; d.energy = so.data.energy * f; o = bpy.data.objects.new(nm, d); sc.collection.objects.link(o); o.rotation_euler = so.rotation_euler; o.lightgroup = so.lightgroup; o.visible_glossy = not dif; o.visible_diffuse = dif; o.light_linking.receiver_collection = ow
    sc.cycles.use_light_tree = False      # the light tree picks the low sun so rarely among 15 lamps that its light arrives as a few fireflies, and the denoiser throws half of the picture's light away as soon as the camera moves. Off: same time, all of the sun
    print("REEL WORLD: gap lamp mirrored at", gloss, "| light tree off"); return True
if __name__ == "__main__": a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--") + 1:] if "=" in q) if "--" in sys.argv else {}; install(float(a.get("gapgloss", GLOSS)))
