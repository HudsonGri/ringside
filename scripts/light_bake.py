"""Paint of both cars as plain pictures, for the Solid view of the light file. blender -b --factory-startup X.blend -P light_bake.py -- OUTDIR
Bakes the finished base colour (livery, decals, mud) of the painted parts; writes ego.png, lead.png, nose.png, road.<UDIM>.png (raw paint) and uv.npz (new layouts)."""
import bpy, sys, os, time, numpy as np
O = sys.argv[-1]; os.makedirs(O, exist_ok=True); T0 = time.time(); say = lambda *x: print("BK %5.1f" % (time.time() - T0), *x, flush=True); sc = bpy.context.scene; sc.frame_set(290)
i = bpy.data.images["baked_road_paint.1001.png"]
for p in i.packed_files: n = os.path.basename(p.filepath.replace("\\", "/")); open(O + "/raw_" + n, "wb").write(p.packed_file.data)
say("road tiles", [os.path.basename(p.filepath) for p in i.packed_files][:3], len(i.packed_files))
def users(mn): return [o for o in bpy.data.objects if o.type == "MESH" and o.name in sc.objects and any(s.material and s.material.name == mn for s in o.material_slots)]
for cn in ("LEAD", "EGO_EXT"):
    C = {}
    for o in bpy.data.collections[cn].all_objects:
        if o.type == "MESH":
            for s in o.material_slots: C[s.material.name] = C.get(s.material.name, 0) + len(o.data.polygons) if s.material else 0
    say(cn, sorted(C.items(), key=lambda q: -q[1])[:22])
JOB = [("ego", ("EX_PAINT", "EX_CARBON"), "VIEW", 6144, 6144), ("lead", ("R2_PAINT",), "LIV", 5888, 6552), ("nose", ("RL_NOSE",), "VIEW", 2048, 2048)]
sel = {n: sorted({o for m in ms for o in users(m)}, key=lambda o: o.name) for n, ms, *_ in JOB}; keep = set()
for L in sel.values():
    for o in L:
        q = o
        while q: keep.add(q); q = q.parent
for o in list(bpy.data.objects):
    if o not in keep: bpy.data.objects.remove(o)
say("kept", len(keep)); sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = 4; sc.cycles.use_denoising = False; sc.cycles.use_adaptive_sampling = False; b = sc.render.bake; b.margin = 8; b.use_clear = True; b.use_selected_to_active = False; b.target = "IMAGE_TEXTURES"; UV = {}; done = {}
def emit(m, im):
    t = m.node_tree; out = next((n for n in t.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None) or next(n for n in t.nodes if n.type == "OUTPUT_MATERIAL"); q = [out]; seen = set(); pr = None
    while q and not pr:
        n = q.pop(0)
        if n.name in seen: continue
        seen.add(n.name)
        if n.type in ("BSDF_PRINCIPLED", "BSDF_DIFFUSE", "BSDF_GLOSSY", "EMISSION"): pr = n; break
        q += [l.from_node for s in n.inputs for l in s.links if s.type == "SHADER"]
    e = t.nodes.new("ShaderNodeEmission"); s = pr and (pr.inputs.get("Base Color") or pr.inputs.get("Color"))
    if s and s.is_linked: t.links.new(s.links[0].from_socket, e.inputs[0])
    elif s: e.inputs[0].default_value = s.default_value
    t.links.new(e.outputs[0], out.inputs[0]); x = t.nodes.new("ShaderNodeTexImage"); x.image = im; t.nodes.active = x; x.select = True
for n, ms, uv, w, h in JOB:
    L = sel[n]; im = bpy.data.images.new(n, w, h, alpha=False)
    for m in {s.material for o in L for s in o.material_slots if s.material}: emit(m, im)
    bpy.ops.object.select_all(action="DESELECT")
    for o in L: o.hide_set(False); o.hide_viewport = o.hide_render = False; o.select_set(True)
    bpy.context.view_layer.objects.active = L[0]
    if uv == "VIEW":
        for o in L: q = o.data.uv_layers.get("VIEW") or o.data.uv_layers.new(name="VIEW"); o.data.uv_layers.active = o.data.uv_layers["VIEW"]
        bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.reveal(); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=.0015, area_weight=.3); bpy.ops.object.mode_set(mode="OBJECT")
        for o in L: a = np.empty(len(o.data.loops)*2, np.float32); o.data.uv_layers["VIEW"].data.foreach_get("uv", a); UV[o.name] = a
    say(n, "parts", len(L), "scales", sorted({round(o.matrix_world.to_scale().x, 4) for o in L}))
    bpy.ops.object.bake(type="EMIT", uv_layer=uv); im.filepath_raw = f"{O}/{n}.png"; im.file_format = "PNG"; im.save(); say("baked", n)
np.savez_compressed(O + "/uv.npz", **UV); print("BK done")
