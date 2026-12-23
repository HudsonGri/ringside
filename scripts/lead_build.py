"""991 GT3 RS -> car frame (+Y forward), film materials, wheel pivots, lamp circuits. Saves out/lead.blend (collection LEAD)."""
import bpy, sys, os, math, glob
sys.path.insert(0, os.path.expanduser("~/ring/scripts")); import lib_ring as L
from mathutils import Vector, Matrix
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glob.glob(L.R + "/assets/cars/p911gt3/*.glb")[0])
sc = bpy.context.scene; bpy.context.view_layer.update()
ms = [o for o in sc.objects if o.type == "MESH"]
Rz = Matrix.Rotation(math.pi, 4, "Z")
for o in ms:
    if o.data.users > 1: o.data = o.data.copy()
    mw = Rz @ o.matrix_world; o.parent = None; o.data.transform(mw); o.matrix_world = Matrix.Identity(4)
for o in [o for o in sc.objects if o.type != "MESH"]: bpy.data.objects.remove(o)
def mname(o): return o.material_slots[0].material.name if o.material_slots and o.material_slots[0].material else ""
def cen(o):
    import numpy as np
    a = np.empty(len(o.data.vertices) * 3, dtype=np.float32); o.data.vertices.foreach_get("co", a); a = a.reshape(-1, 3); return Vector(((a.min(0) + a.max(0)) / 2).tolist())
def size(o):
    import numpy as np
    a = np.empty(len(o.data.vertices) * 3, dtype=np.float32); o.data.vertices.foreach_get("co", a); a = a.reshape(-1, 3); return float((a.max(0) - a.min(0)).max())
tyres = [o for o in ms if mname(o).startswith("EXT_Tyre")]
zmin = min(v.co.z for o in tyres for v in o.data.vertices)
yc = sorted(cen(o).y for o in tyres); mid = (yc[0] + yc[-1]) / 2
S = Matrix.Translation(Vector((0, -mid, -zmin)))
for o in ms: o.data.transform(S); o.data.update()
col = bpy.data.collections.new("LEAD"); sc.collection.children.link(col)
root = bpy.data.objects.new("LEAD_ROOT", None); col.objects.link(root)
body = bpy.data.objects.new("LEAD_BODY", None); col.objects.link(body); body.parent = root     # suspension moves this
piv = {}
for t in tyres:
    c = cen(t); k = ("F" if c.y > 0 else "R") + ("R" if c.x > 0 else "L")
    if k not in piv:
        e = bpy.data.objects.new("LEAD_WHEEL_" + k, None); e.location = c; col.objects.link(e); e.parent = root; piv[k] = e
print("tyres", [(t.name, [round(x, 2) for x in cen(t)], round(size(t), 2)) for t in tyres])
print("wheels", {k: [round(x, 3) for x in e.location] for k, e in piv.items()}, "wheelbase", piv["FL"].location.y - piv["RL"].location.y)
SPIN = ("EXT_Tyre", "EXT_Rim", "EXT_Disc")
for o in ms:
    for c in list(o.users_collection): c.objects.unlink(o)
    col.objects.link(o); n = mname(o); c = cen(o)
    if n.startswith(SPIN) and size(o) < 0.8:
        k = min(piv, key=lambda q: (piv[q].location - c).length); o.data.transform(Matrix.Translation(-piv[k].location)); o.parent = piv[k]
    else: o.parent = body
    for p in o.data.polygons: p.use_smooth = True
# ---------- materials
def principled(m, **k):
    m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); b = nt.nodes.new("ShaderNodeBsdfPrincipled"); nt.links.new(b.outputs[0], out.inputs[0])
    for a, v in k.items(): b.inputs[a.replace("_", " ")].default_value = v
    return nt, b
def grime(nt, b, base, rough, amount=1.0):
    """road film: heavier low down and on the tail, broken up by noise; lifts roughness, kills coat"""
    N = nt.nodes.new; K = nt.links.new
    g = N("ShaderNodeNewGeometry"); tc = N("ShaderNodeTexCoord"); s = N("ShaderNodeSeparateXYZ"); K(tc.outputs["Object"], s.inputs[0])
    lo = N("ShaderNodeMapRange"); lo.inputs[1].default_value = 1.05; lo.inputs[2].default_value = 0.12; K(s.outputs["Z"], lo.inputs[0])
    n1 = N("ShaderNodeTexNoise"); n1.inputs["Scale"].default_value = 5; n1.inputs["Detail"].default_value = 9; n1.inputs["Roughness"].default_value = .62; mp = N("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (1, 1, .35); K(tc.outputs["Object"], mp.inputs[0]); K(mp.outputs[0], n1.inputs["Vector"])
    n2 = N("ShaderNodeTexNoise"); n2.inputs["Scale"].default_value = 160; n2.inputs["Detail"].default_value = 3; K(tc.outputs["Object"], n2.inputs["Vector"])
    a = N("ShaderNodeMath"); a.operation = "MULTIPLY"; K(lo.outputs[0], a.inputs[0]); K(n1.outputs[0], a.inputs[1])
    c = N("ShaderNodeMath"); c.operation = "MULTIPLY_ADD"; K(a.outputs[0], c.inputs[0]); c.inputs[1].default_value = 1.15 * amount; c.inputs[2].default_value = .03
    sp = N("ShaderNodeMapRange"); sp.inputs[1].default_value = .56; sp.inputs[2].default_value = .72; sp.inputs[4].default_value = .35 * amount; K(n2.outputs[0], sp.inputs[0])
    sm = N("ShaderNodeMath"); sm.operation = "MULTIPLY"; K(sp.outputs[0], sm.inputs[0]); K(lo.outputs[0], sm.inputs[1])
    f = N("ShaderNodeMath"); f.operation = "ADD"; f.use_clamp = True; K(c.outputs[0], f.inputs[0]); K(sm.outputs[0], f.inputs[1])
    mx = N("ShaderNodeMix"); mx.data_type = "RGBA"; mx.inputs[6].default_value = (*base, 1); mx.inputs[7].default_value = (.085, .072, .058, 1); K(f.outputs[0], mx.inputs[0]); K(mx.outputs[2], b.inputs["Base Color"])
    r = N("ShaderNodeMapRange"); r.inputs[3].default_value = rough; r.inputs[4].default_value = .78; K(f.outputs[0], r.inputs[0]); K(r.outputs[0], b.inputs["Roughness"])
    q = N("ShaderNodeMapRange"); q.inputs[3].default_value = b.inputs["Coat Weight"].default_value; q.inputs[4].default_value = 0.05; K(f.outputs[0], q.inputs[0]); K(q.outputs[0], b.inputs["Coat Weight"])
def M(prefix): return [m for m in bpy.data.materials if m.name.startswith(prefix)]
for m in M("EXT_Carpaint."):
    nt, b = principled(m, Coat_Weight=1.0, Coat_Roughness=.045, Coat_IOR=1.5, Specular_IOR_Level=.35); grime(nt, b, (.60, .088, .002), .32, .55)
for p, base, r, coat in (("EXT_Carpaint_Plastic", (.018, .018, .019), .42, 0), ("EXT_Carpaint_Aluminium", (.02, .02, .021), .35, .3), ("EXT_grid", (.012,)*3, .6, 0), ("EXT_Mechanics_Flat", (.025, .024, .023), .7, 0)):
    for m in M(p): nt, b = principled(m, Coat_Weight=coat); grime(nt, b, base, r, 1.0)
for m in M("EXT_Mechanics_aluminium"): nt, b = principled(m, Metallic=1.0, Base_Color=(.38, .34, .30, 1), Roughness=.28)
for m in M("EXT_Rim"): nt, b = principled(m, Metallic=.6, Coat_Weight=.3); grime(nt, b, (.035, .035, .037), .38, .8)
for m in M("EXT_Disc"): principled(m, Metallic=1.0, Base_Color=(.33, .32, .31, 1), Roughness=.3)
for m in M("EXT_Tyre"): nt, b = principled(m); grime(nt, b, (.022, .021, .021), .8, .6)
for m in M("Brake_Caliper"): principled(m, Base_Color=(.75, .52, .03, 1), Roughness=.35, Coat_Weight=.5)
def glass(m, tint, rough=.02, body=0.0, ior=1.5):
    m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); N = nt.nodes.new; K = nt.links.new
    o = N("ShaderNodeOutputMaterial"); t = N("ShaderNodeBsdfTransparent"); t.inputs[0].default_value = (*tint, 1); g = N("ShaderNodeBsdfGlossy"); g.inputs["Roughness"].default_value = rough
    f = N("ShaderNodeFresnel"); f.inputs[0].default_value = ior; x = N("ShaderNodeMixShader"); K(f.outputs[0], x.inputs[0]); K(t.outputs[0], x.inputs[1]); K(g.outputs[0], x.inputs[2]); K(x.outputs[0], o.inputs[0])
for m in M("EXT_Glass_Windows.") + M("INT_Windows") + M("DAMAGE_GLASS"): glass(m, (.10, .11, .11), .035, ior=1.30)
for m in M("EXT_Glass_Windows_black"): principled(m, Base_Color=(.01, .01, .011, 1), Roughness=.08)
for m in M("EXT_Glass_light_EXT"): glass(m, (.62, .10, .10))
def lampmat(name, attr, base=(.20, .003, .003)):
    m = bpy.data.materials.new(name); nt, b = principled(m, Base_Color=(*base, 1), Roughness=.22, Coat_Weight=1.0)
    if attr:
        v = nt.nodes.new("ShaderNodeAttribute"); v.attribute_type = "VIEW_LAYER"; v.attribute_name = attr; b.inputs["Emission Color"].default_value = (1, .010, .003, 1); N, K = nt.nodes.new, nt.links.new; tc = N("ShaderNodeTexCoord"); sx = N("ShaderNodeSeparateXYZ"); K(tc.outputs["Object"], sx.inputs[0]); q = [N("ShaderNodeMath") for _ in range(5)]      # thin LED lines in a dark red housing instead of a glowing slab
        q[0].operation = "MULTIPLY"; K(sx.outputs[2], q[0].inputs[0]); q[0].inputs[1].default_value = 1/.0235; q[1].operation = "FRACT"; K(q[0].outputs[0], q[1].inputs[0]); q[2].operation = "GREATER_THAN"; K(q[1].outputs[0], q[2].inputs[0]); q[2].inputs[1].default_value = .70; q[3].operation = "MULTIPLY_ADD"; K(q[2].outputs[0], q[3].inputs[0]); q[3].inputs[1].default_value = 1.5; q[3].inputs[2].default_value = .085; q[4].operation = "MULTIPLY"; K(q[3].outputs[0], q[4].inputs[0]); K(v.outputs["Fac"], q[4].inputs[1]); K(q[4].outputs[0], b.inputs["Emission Strength"])
    return m
LT, LB, LR = lampmat("LAMP_TAIL", "lead_tail"), lampmat("LAMP_BRAKE3", "lead_brake3"), lampmat("LAMP_REFLECTOR", None, (.16, .004, .003))
for o in ms:
    n = mname(o)
    if n.startswith("EXT_Glass_Light_INT"): o.material_slots[0].material = LT
    elif n.startswith("EXT_Flat_Light"):
        c = cen(o); o.material_slots[0].material = LR if (c.y > 0 or c.z < .5) else (LB if abs(c.x) < .2 else LT); print("flat lamp", o.name, [round(x, 2) for x in c], o.material_slots[0].material.name)
for m in M("EXT_Front_Light"): principled(m, Base_Color=(.6, .6, .62, 1), Metallic=.7, Roughness=.2)
for m in M("INT_"):
    if m.name.startswith("INT_Windows"): continue
    c = (.02, .02, .021, 1)
    if "Rollbar" in m.name or "Skin_White" in m.name: c = (.5, .06, .006, 1)
    principled(m, Base_Color=c, Roughness=.75)
sc.view_layers[0]["lead_tail"] = 1.6; sc.view_layers[0]["lead_brake3"] = 0.0
# ---------- number plate (invented: numbers never start with 0)
pp = L.R + "/tmp/plate.png"
pm = bpy.data.materials.new("LEAD_PLATE"); nt, b = principled(pm, Roughness=.35); ti = nt.nodes.new("ShaderNodeTexImage"); ti.image = bpy.data.images.load(pp); nt.links.new(ti.outputs[0], b.inputs["Base Color"])
dg = bpy.context.evaluated_depsgraph_get(); bpy.context.view_layer.update()
hit, loc, nor, *_ = sc.ray_cast(bpy.context.evaluated_depsgraph_get(), Vector((0, -5, .52)), Vector((0, 1, 0)))
me = bpy.data.meshes.new("plate"); w, h = .26, .055; me.from_pydata([(-w, 0, -h), (w, 0, -h), (w, 0, h), (-w, 0, h)], [], [(0, 1, 2, 3)]); uv = me.uv_layers.new(); [setattr(uv.data[i], "uv", q) for i, q in enumerate(((0, 0), (1, 0), (1, 1), (0, 1)))]
po = bpy.data.objects.new("LEAD_PLATE", me); me.materials.append(pm); col.objects.link(po); po.parent = body; po.location = loc + Vector((0, -.012, 0)); po.rotation_euler = (math.radians(-6), 0, 0)
sol = po.modifiers.new("s", "SOLIDIFY"); sol.thickness = .004
print("plate at", loc, "faces", sum(len(o.data.polygons) for o in ms))
bpy.ops.file.pack_all(); os.makedirs(L.R + "/out", exist_ok=True); bpy.ops.wm.save_as_mainfile(filepath=L.R + "/out/lead.blend")
# ---------- look test
L.gpu(192); w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; nt = w.node_tree; g = nt.nodes.new("ShaderNodeTexGradient"); bg = nt.nodes["Background"]
sky = nt.nodes.new("ShaderNodeSeparateXYZ"); tc = nt.nodes.new("ShaderNodeTexCoord"); nt.links.new(tc.outputs["Generated"], sky.inputs[0]); cr = nt.nodes.new("ShaderNodeValToRGB"); cr.color_ramp.elements[0].position = .0; cr.color_ramp.elements[0].color = (.02, .024, .02, 1); cr.color_ramp.elements[1].position = .35; cr.color_ramp.elements[1].color = (.8, .86, .92, 1); nt.links.new(sky.outputs[2], cr.inputs[0]); nt.links.new(cr.outputs[0], bg.inputs[0])
bpy.ops.mesh.primitive_plane_add(size=80); gm = bpy.data.materials.new("gm"); principled(gm, Base_Color=(.035, .035, .037, 1), Roughness=.32); bpy.context.object.data.materials.append(gm)
cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); sc.collection.objects.link(cam); sc.camera = cam; sc.render.image_settings.file_format = "JPEG"; sc.render.resolution_x, sc.render.resolution_y = 1400, 700
for n, p, t, l in (("rear", (0, -6.5, 1.1), (0, 0, .62), 50), ("rq", (-2.6, -4.6, 1.2), (-.1, -.8, .6), 40)):
    cam.location = p; cam.rotation_euler = (Vector(t) - Vector(p)).to_track_quat("-Z", "Y").to_euler(); cam.data.lens = l
    sc.render.filepath = L.R + f"/renders/prev/lead2_{n}.jpg"; bpy.ops.render.render(write_still=True)
