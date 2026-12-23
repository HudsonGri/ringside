import bpy, sys, os, math, glob
sys.path.insert(0, os.path.expanduser("~/ring/scripts")); import lib_ring as L
from mathutils import Vector
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glob.glob(L.R + "/assets/cars/p911gt3/*.glb")[0])
sc = bpy.context.scene; bpy.context.view_layer.update()
mats = {}
for o in sc.objects:
    if o.type != "MESH": continue
    for s in o.material_slots:
        if s.material: mats.setdefault(s.material.name, [0, []]); mats[s.material.name][0] += len(o.data.polygons); mats[s.material.name][1].append(o.name)
for k, v in sorted(mats.items(), key=lambda t: -t[1][0]):
    b = next((n for n in bpy.data.materials[k].node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if bpy.data.materials[k].use_nodes else None
    print("MAT", k, v[0], [round(x, 2) for x in b.inputs["Base Color"].default_value[:3]] if b else None, "r", round(b.inputs["Roughness"].default_value, 2) if b else None, v[1][:4])
L.gpu(96); w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (.75, .82, .9, 1)
cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); sc.collection.objects.link(cam); sc.camera = cam; sc.render.resolution_x, sc.render.resolution_y = 1400, 800
for n, p, t, l in (("rear", (0, 6.5, 1.1), (0, 0, .62), 50), ("rq", (2.6, 4.6, 1.2), (.1, .8, .6), 40), ("low", (.6, 3.6, .5), (0, 1.8, .5), 35)):
    cam.location = p; cam.rotation_euler = (Vector(t) - Vector(p)).to_track_quat("-Z", "Y").to_euler(); cam.data.lens = l
    sc.render.filepath = L.R + f"/renders/prev/lead_{n}.jpg"; sc.render.image_settings.file_format = "JPEG"; bpy.ops.render.render(write_still=True)
