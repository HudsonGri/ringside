"""Bare glove in colours per bone. blender -b --factory-startup -P glove2_show.py -- npz=tmp/g2_rest.npz out=renders/r2/show.png [pose=tmp/x.npz key=R_v] [bar=1]  views: driver side, inside, behind, below; one picture"""
import bpy, sys, os, numpy as np, math
from mathutils import Vector
a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--")+1:] if "=" in q); R = os.path.expanduser("~/ring/"); D = np.load(R + a.get("npz", "tmp/g2_rest.npz")); V = D["v"]; F = D["f"]; W = D["W"]; B = [str(b) for b in D["bones"]]
if "pose" in a: V = np.load(R + a["pose"])[a.get("key", "grip")]
C = {"hand": (.55, .55, .55), "fore": (.3, .3, .32), "index": (.85, .2, .15), "middle": (.9, .6, .1), "ring": (.2, .65, .2), "little": (.15, .4, .85), "thumb": (.7, .2, .75)}; cb = np.array([C[b.rstrip("0123456789")] for b in B])*np.array([1 if not b[-1].isdigit() else (.65 + .17*int(b[-1])) for b in B])[:, None]; col = np.c_[W @ cb, np.ones(len(V))]
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; me = bpy.data.meshes.new("g"); me.from_pydata(V.astype(float).tolist(), [], F.tolist()); at = me.color_attributes.new("c", "FLOAT_COLOR", "POINT"); at.data.foreach_set("color", col.astype(np.float32).ravel()); me.polygons.foreach_set("use_smooth", np.ones(len(F), bool)); o = bpy.data.objects.new("g", me); sc.collection.objects.link(o)
m = bpy.data.materials.new("m"); m.use_nodes = True; n = m.node_tree; b = n.nodes["Principled BSDF"]; b.inputs["Roughness"].default_value = .7; ca = n.nodes.new("ShaderNodeVertexColor"); ca.layer_name = "c"; n.links.new(ca.outputs[0], b.inputs["Base Color"]); me.materials.append(m)
if a.get("bar") == "1":
    bpy.ops.mesh.primitive_torus_add(major_radius=.1493, minor_radius=float(a.get("barr", .0205)), major_segments=200, minor_segments=40, location=(0, 0, -.0052)); t = bpy.context.object; mb = bpy.data.materials.new("b"); mb.use_nodes = True; mb.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.03, .03, .03, 1); t.data.materials.append(mb)
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (.6, .65, .7, 1); w.node_tree.nodes["Background"].inputs[1].default_value = .7
l = bpy.data.lights.new("s", "SUN"); l.energy = 2.5; l.angle = .3; lo = bpy.data.objects.new("s", l); sc.collection.objects.link(lo)
c = bpy.data.cameras.new("c"); c.type = "ORTHO"; c.ortho_scale = float(a.get("size", .115)); co = bpy.data.objects.new("c", c); sc.collection.objects.link(co); sc.camera = co; sc.render.resolution_x = sc.render.resolution_y = 640
sys.path.insert(0, R + "scripts"); import lib_ring as L; L.gpu(24)
ctr = Vector((.150, .012, .000)); O = []
for i, (nm, d) in enumerate(dict(driver=(0, 0, 1), inside=(-1, .1, .25), above=(-.2, 1, .5), front=(0, 0, -1), below=(-.3, -1, .3), low_in=(-.8, -.6, .7)).items()):
    d = Vector(d).normalized(); co.location = ctr + d*.5; co.rotation_euler = d.to_track_quat("Z", "Y").to_euler(); lo.rotation_euler = (d + Vector((.4, .5, .2))).to_track_quat("Z", "Y").to_euler(); sc.render.filepath = R + f"tmp/show_{i}.png"; bpy.ops.render.render(write_still=True); O.append((nm, sc.render.filepath))
open(R + "tmp/show.txt", "w").write("\n".join(f"{n} {p}" for n, p in O))
