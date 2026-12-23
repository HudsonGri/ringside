"""Close-up bench for the cockpit: hero lens, driver in the seat, low sun through the passenger window, crops at any magnification.
blender -b --factory-startup FILE.blend -P cockpit_bench.py -- OUTPREFIX "name:x0,y0,x1,y1@k;free:x,y,z>tx,ty,tz@lens" [spp=96] [frame=47] [driver=1] [sun=5.5] [saz=88] [sel=17] [ev=2.2] [anim=0] [hide=PREFIX,PREFIX]
px are hero pixels (1920x818), k = magnification. saz: degrees right of straight ahead."""
import bpy, sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lib_ring as L
from mathutils import Vector
a = sys.argv[sys.argv.index("--") + 1:]; out, views = a[0], a[1].split(";"); k = dict(q.split("=", 1) for q in a[2:]); R = L.R; sc = bpy.context.scene; g = lambda n, d: type(d)(k.get(n, d))
if g("driver", 1) and os.path.exists(R + "/out/driver.blend"):
    L.append(R + "/out/driver.blend", collections=["DRIVER"])
if g("anim", 0): import cockpit_anim; cockpit_anim.animate(R + "/out/telemetry.csv", steer=True)
for p in [q for q in k.get("hide", "").split(",") if q]:
    for o in sc.objects: o.hide_render = o.hide_render or o.name.startswith(p)
sc.frame_set(g("frame", 47)); L.gpu(g("spp", 96)); sc.render.use_motion_blur = bool(g("mb", 0))
me = bpy.data.meshes.new("gnd"); S = 300; me.from_pydata([(-S, -S, 0), (S, -S, 0), (S, S, 0), (-S, S, 0)], [], [(0, 1, 2, 3)]); o = bpy.data.objects.new("gnd", me); sc.collection.objects.link(o); m = bpy.data.materials.new("gnd"); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (.055, .056, .055, 1); b.inputs["Roughness"].default_value = .7; me.materials.append(m)
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; nt = w.node_tree; e = nt.nodes.new("ShaderNodeTexEnvironment"); hd = f"{R}/assets/hdri/{k.get('hdri', 'kloppenheim_01_puresky')}_4k.exr"
if os.path.exists(hd): e.image = bpy.data.images.load(hd); mp = nt.nodes.new("ShaderNodeMapping"); tc = nt.nodes.new("ShaderNodeTexCoord"); mp.inputs["Rotation"].default_value[2] = math.radians(g("rot", 92.0)); nt.links.new(tc.outputs["Generated"], mp.inputs[0]); nt.links.new(mp.outputs[0], e.inputs[0]); nt.links.new(e.outputs[0], nt.nodes["Background"].inputs[0])
nt.nodes["Background"].inputs[1].default_value = g("sky", .74)
if g("sun", 5.5) > 0:
    d = bpy.data.lights.new("SUN", "SUN"); d.energy = g("sun", 5.5); d.angle = math.radians(g("sunsize", 1.2)); d.color = (1.0, .90, .76); s = bpy.data.objects.new("SUN", d); sc.collection.objects.link(s); az, el = math.radians(g("saz", 88.0)), math.radians(g("sel", 17.0)); s.rotation_euler = Vector((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el))).to_track_quat("Z", "Y").to_euler()
sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"; sc.view_settings.exposure = g("ev", 2.2); im = sc.render.image_settings; im.file_format = "PNG"
cam = L.hero_camera(parent=bpy.data.objects.get("EGO_ROOT"))
for v in views:
    n, r = v.split(":", 1); r, z = r.split("@"); z = float(z); sc.render.use_border = sc.render.use_crop_to_border = False
    if n.startswith("free"):
        p, t = r.split(">"); dc = bpy.data.cameras.new(n); co = bpy.data.objects.new(n, dc); sc.collection.objects.link(co); co.location = Vector(map(float, p.split(","))); co.rotation_euler = (Vector(map(float, t.split(","))) - co.location).to_track_quat("-Z", "Y").to_euler(); dc.lens = z; dc.clip_start = .003; sc.camera = co; sc.render.resolution_x, sc.render.resolution_y = 1200, 800
    else:
        x0, y0, x1, y1 = map(float, r.split(",")); sc.camera = cam; sc.render.resolution_x, sc.render.resolution_y = round(1920 * z), round(818 * z)
        if (x0, y0, x1, y1) != (0, 0, 1920, 818): sc.render.use_border = sc.render.use_crop_to_border = True; sc.render.border_min_x, sc.render.border_max_x, sc.render.border_min_y, sc.render.border_max_y = x0 / 1920, x1 / 1920, 1 - y1 / 818, 1 - y0 / 818
    sc.render.filepath = f"{out}_{n}.png"; bpy.ops.render.render(write_still=True); print("BENCH", sc.render.filepath, flush=True)
