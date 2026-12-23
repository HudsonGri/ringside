import bpy, sys, os
sys.path.insert(0, os.path.expanduser("~/ring/scripts")); import lib_ring as L
sc = L.gpu(96); L.hero_camera()
for o in sc.objects:
    if o.type == "MESH" and any(m and any(k in m.name for k in ("Glass", "Lens")) for m in o.data.materials): o.hide_render = True
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[1].default_value = 1
clay = bpy.data.materials.new("clay"); clay.use_nodes = True; clay.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.6, .6, .6, 1)
bpy.context.view_layer.material_override = clay
li = bpy.data.objects.new("l", bpy.data.lights.new("l", "POINT")); li.data.energy = 12; li.data.shadow_soft_size = .15; li.location = (0.1, .1, 1.0); sc.collection.objects.link(li)
sc.render.filepath = os.path.expanduser("~/ring/renders/prev/camcheck.png"); bpy.ops.render.render(write_still=True)
