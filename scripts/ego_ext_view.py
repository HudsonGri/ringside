"""look-dev: blender -b --factory-startup -P ego_ext_view.py -- tag=v1 views=f,r,s,t [frame=100] [spp=64] [ev=.6] [file=out/ego_ext.blend]"""
import bpy, sys, os, math
sys.path.insert(0, os.path.expanduser("~/ring/scripts")); import lib_ring as L
from mathutils import Vector
a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--")+1:] if "=" in q); bpy.ops.wm.open_mainfile(filepath=L.R + "/" + a.get("file", "out/ego_ext.blend")); sc = bpy.context.scene; D = bpy.data
with D.libraries.load(L.R + "/reel_car/src.blend") as (s, d): d.objects = [n for n in s.objects if n in ("GLASS_WINDSCREEN", "GLASS_DOORS", "GLASS_REAR", "Mirror_Mirror_0")]
for o in d.objects: sc.collection.objects.link(o)
sc.frame_set(int(a.get("frame", 100))); L.gpu(int(a.get("spp", 64))); w = D.worlds.new("w"); sc.world = w; w.use_nodes = True; nt = w.node_tree; env = nt.nodes.new("ShaderNodeTexEnvironment"); env.image = D.images.load(L.R + "/assets/hdri/kloppenheim_01_puresky_4k.exr"); nt.links.new(env.outputs[0], nt.nodes["Background"].inputs[0]); nt.nodes["Background"].inputs[1].default_value = .8
bpy.ops.mesh.primitive_plane_add(size=80); gm = D.materials.new("gm"); gm.use_nodes = True; b = gm.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (.045, .045, .047, 1); b.inputs["Roughness"].default_value = .30; bpy.context.object.data.materials.append(gm)
cam = D.objects.new("c", D.cameras.new("c")); sc.collection.objects.link(cam); sc.camera = cam; im = sc.render.image_settings; im.file_format = "JPEG"; im.quality = 92; sc.render.resolution_x, sc.render.resolution_y = map(int, a.get("res", "1500,800").split(",")); sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"; sc.view_settings.exposure = float(a.get("ev", .6))
V = {"f": ((-3.6, 5.6, 1.5), (-.05, .5, .48), 45), "r": ((-3.8, -5.8, 1.6), (0, -.6, .52), 45), "s": ((-8.5, .05, .85), (0, .05, .58), 60), "t": ((0, -.01, 9), (0, 0, .5), 62), "fr": ((3.4, 5.2, 1.25), (.05, .8, .48), 45), "rear": ((0, -7, .9), (0, -1, .6), 65), "front": ((0, 7, 1.0), (0, 1, .5), 65), "wheel": ((-2.6, 2.2, .55), (-.95, 1.35, .33), 50), "wheelr": ((-2.7, -2.4, .6), (-.95, -1.35, .36), 50), "bonnet": ((-.6, 3.6, 1.5), (0, 1.4, .72), 40), "drone": ((0, -7.5, 5.0), (0, 0, .5), 45), "s9": ((.15, 2.05, 1.02), (-.25, .4, .86), 30), "patch": ((-2.05, 1.75, .16), (-.98, 1.35, .13), 50), "arch": ((1.9, .35, .55), (.95, 1.25, .40), 42), "behind": ((0, -9.0, 9.0), (0, .3, .3), 50), "tail": ((-1.3, -4.4, 1.0), (-.1, -2.1, .55), 48)}
for n in a.get("views", "f,r").split(","):
    p, t, l = V[n]; cam.location = p; cam.rotation_euler = (Vector(t) - Vector(p)).to_track_quat("-Z", "Y").to_euler(); cam.data.lens = l
    if n == "t": cam.rotation_euler = (0, 0, math.pi/2)
    sc.render.filepath = L.R + f"/reel_car/prev/{a['tag']}_{n}.jpg"; bpy.ops.render.render(write_still=True)
