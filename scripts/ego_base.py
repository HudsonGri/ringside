"""Import the Aventador, convert to car frame: metres, +Y forward, +X right, Z up, origin = ground, mid-wheelbase. Saves scenes/ego_base.blend"""
import bpy, math, os
from mathutils import Matrix, Vector
R = os.path.expanduser("~/ring")
bpy.ops.wm.read_factory_settings(use_empty=True)
import glob
bpy.ops.import_scene.gltf(filepath=glob.glob(R + "/assets/cars/avt_blackcube_int/*.glb")[0])
sc = bpy.context.scene
ms = [o for o in sc.objects if o.type == "MESH"]
for o in ms:
    mw = o.matrix_world.copy(); o.parent = None; o.data.transform(mw); o.matrix_world = Matrix.Identity(4)
for o in [o for o in sc.objects if o.type != "MESH"]: bpy.data.objects.remove(o)
# wheel centres from tyres
t = [v.co for o in ms if o.name.startswith("Tires_Tires_0") for v in o.data.vertices]
yf = [c.y for c in t if c.y < 0]; yr = [c.y for c in t if c.y > 0]
cf, cr = (min(yf) + max(yf)) / 2, (min(yr) + max(yr)) / 2
print("wheel centres y", cf, cr, "wheelbase raw", cr - cf)
S = 2.70 / (cr - cf); zmin = min(c.z for c in t)
M = Matrix.Rotation(math.pi, 4, "Z") @ Matrix.Scale(S, 4) @ Matrix.Translation(Vector((0, -(cf + cr) / 2, -zmin)))
for o in ms: o.data.transform(M); o.data.update()
mn = Vector((1e9,)*3); mx = Vector((-1e9,)*3)
for o in ms:
    for v in o.data.vertices: mn = Vector(map(min, mn, v.co)); mx = Vector(map(max, mx, v.co))
print("scale", S, "bbox", mn, mx, "L", mx.y - mn.y, "W", mx.x - mn.x, "H", mx.z - mn.z)
root = bpy.data.objects.new("EGO_ROOT", None); sc.collection.objects.link(root)
for o in ms: o.parent = root
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=R + "/scenes/ego_base.blend")
