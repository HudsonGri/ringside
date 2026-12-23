"""Making-of passes from the finished shot.  blender -b scenes/shot.blend -P breakdown.py -- mode=clay|wire|plate frames=a-b outdir= [scale=.6667] [spp=48]
clay  cabin and driver in one grey material, real light and real motion, no world      wire  the same with the mesh drawn on
plate the outside alone, as the camera would see it with the car taken away      sun  the finished scene with nothing but the sun lamps lit"""
import bpy, sys, os, math
a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--") + 1:] if "=" in q); R = os.path.expanduser("~/ring"); sc = bpy.context.scene; mode = a.get("mode", "clay"); C = bpy.data.collections; vl = sc.view_layers[0]
def lc(root, name):
    if root.collection.name == name: return root
    for c in root.children:
        q = lc(c, name)
        if q: return q
def off(name): q = lc(vl.layer_collection, name); (setattr(q, "exclude", True) if q else None)
if mode == "plate":
    for n in ("COCKPIT", "DRIVER"): off(n)
    for n in ("CABINSUN", "FILL"): bpy.data.objects[n].hide_render = True
elif mode == "sun":
    n_ = 0
    for o in bpy.data.objects:
        if o.type == "LIGHT" and not o.name.startswith(("SUN", "KEYSUN", "CABINSUN")): o.animation_data_clear(); o.hide_render = True; n_ += 1
    wt = sc.world.node_tree; wt.animation_data_clear(); sc.world.animation_data_clear()
    for b in [q for q in wt.nodes if q.type == "BACKGROUND"]:
        for l in list(b.inputs["Strength"].links): wt.links.remove(l)
        b.inputs["Strength"].default_value = 0
    print("sun only, lamps off", n_)
else:
    off("WORLD"); off("FX"); [setattr(bpy.data.objects[n], "hide_render", True) for n in ("SPRAY", "CONTACT_SHADOW") if n in bpy.data.objects]
    m = bpy.data.materials.new("CLAY"); m.use_nodes = True; nt = m.node_tree; b = nt.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (.36, .35, .34, 1); b.inputs["Roughness"].default_value = .62
    if mode == "wire":
        w = nt.nodes.new("ShaderNodeWireframe"); w.use_pixel_size = True; w.inputs[0].default_value = .55; mx = nt.nodes.new("ShaderNodeMix"); mx.data_type = "RGBA"; mx.inputs[6].default_value = (.36, .35, .34, 1); mx.inputs[7].default_value = (.004, .012, .02, 1); nt.links.new(w.outputs[0], mx.inputs[0]); nt.links.new(mx.outputs[2], b.inputs["Base Color"])
    CLEAR = ("glass", "splat", "clear", "dust_film", "tearoff", "visor", "cabinsun", "fibre", "void"); hidden = 0
    for n in ("COCKPIT", "DRIVER", "LEAD"):
        for o in [q for q in list(C[n].all_objects) if q is not None]:
            if o.type not in ("MESH", "CURVE") or not o.material_slots: continue
            k = [any(c in (s.material.name.lower() if s.material else "") for c in CLEAR) for s in o.material_slots]
            if all(k) and "mirror" not in o.name.lower(): o.hide_render = True; hidden += 1; continue
            for s, q in zip(o.material_slots, k):
                if not q: s.material = m
    w = sc.world.node_tree.nodes["Background"]; print("clay, hidden", hidden)
sc.render.filepath = ""; f0, f1 = (int(v) for v in a["frames"].split("-")); out = os.path.join(R, a["outdir"]); os.makedirs(out, exist_ok=True); sc.render.resolution_x, sc.render.resolution_y = 1920, 818; sc.render.resolution_percentage = int(round(100*float(a.get("scale", .66667)))); sc.cycles.samples = int(a.get("spp", 48)); sc.cycles.use_denoising = True; sc.cycles.adaptive_threshold = .04
sc.render.image_settings.media_type = "MULTI_LAYER_IMAGE"; sc.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"; sc.render.image_settings.color_depth = "16"; sc.render.use_persistent_data = True
sys.path.insert(0, R + "/scripts"); import lib_ring as L; L.gpu(sc.cycles.samples)
for f in range(f0, f1 + 1, int(a.get("step", 1))):
    p = f"{out}/f_{f:04d}.exr"
    if os.path.exists(p) and os.path.getsize(p) > 1000: continue
    sc.frame_set(f); sc.render.filepath = p; bpy.ops.render.render(write_still=True); print("BREAK", mode, f, flush=True)
