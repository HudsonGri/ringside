"""Test renders of a cockpit build. blender -b FILE -P cockpit_view.py -- OUTPREFIX mode[clay|mat] views(comma) [spp] [scale] [device cpu|gpu] [frame]
views: hero | name:px0,py0,px1,py1 crop of the hero frame at 100% written as name (border render) | free:x,y,z>tx,ty,tz@lens"""
import bpy, sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lib_ring as L
from mathutils import Vector
a = sys.argv[sys.argv.index("--") + 1:]; out, mode, views = a[0], a[1], a[2].split(";"); spp = int(a[3]) if len(a) > 3 else 48; rs = float(a[4]) if len(a) > 4 else 1.0; dev = a[5] if len(a) > 5 else "cpu"; fr = int(a[6]) if len(a) > 6 else 175
sc = bpy.context.scene; sc.frame_set(fr)
if dev == "gpu": L.gpu(spp)
else:
    sc.render.engine = "CYCLES"; c = sc.cycles; c.device = "CPU"; c.samples = spp; c.use_denoising = True; c.denoiser = "OPENIMAGEDENOISE"; c.max_bounces = 8; c.transparent_max_bounces = 16; c.caustics_reflective = c.caustics_refractive = False; c.use_adaptive_sampling = True; c.adaptive_threshold = .03
w = bpy.data.worlds.new("VIEW_WORLD"); sc.world = w; w.use_nodes = True; nt = w.node_tree; bg = nt.nodes["Background"]
hd = os.path.expanduser("~/ring/cockpit_wip/tex/test.hdr"); hd = hd if os.path.exists(hd) else os.path.expanduser("~/ring/tmp/test.hdr")
if os.path.exists(hd) and mode == "mat":
    e = nt.nodes.new("ShaderNodeTexEnvironment"); e.image = bpy.data.images.load(hd); mp = nt.nodes.new("ShaderNodeMapping"); tc = nt.nodes.new("ShaderNodeTexCoord"); nt.links.new(tc.outputs["Generated"], mp.inputs[0]); mp.inputs["Rotation"].default_value[2] = math.radians(float(os.environ.get("HDR_ROT", "0"))); nt.links.new(mp.outputs[0], e.inputs[0]); nt.links.new(e.outputs[0], bg.inputs[0]); bg.inputs[1].default_value = float(os.environ.get("HDR_GAIN", "1.0"))
else: bg.inputs[0].default_value = (.80, .87, .95, 1); bg.inputs[1].default_value = 1.0
if mode == "clay":
    clay = bpy.data.materials.new("clay"); clay.use_nodes = True; clay.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.55, .55, .55, 1); clay.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = .55; bpy.context.view_layer.material_override = clay
    for o in sc.objects:
        if o.type == "MESH" and (o.name.startswith("GLASS") or any(m and any(k in m.name for k in ("Glass", "Lens", "glass_")) for m in o.data.materials)): o.hide_render = True
    li = bpy.data.objects.new("vl", bpy.data.lights.new("vl", "POINT")); li.data.energy = 5; li.data.shadow_soft_size = .12; li.location = (0.12, .05, 1.0); sc.collection.objects.link(li)
sc.view_settings.view_transform = "AgX"; sc.view_settings.exposure = float(os.environ.get("EXPOSURE", "0")); sc.view_settings.look = os.environ.get("LOOK", "None") if os.environ.get("LOOK") else "None"
cam = L.hero_camera(parent=bpy.data.objects.get("EGO_ROOT"), res_scale=rs); W, H = sc.render.resolution_x, sc.render.resolution_y
for v in views:
    sc.render.use_border = False; sc.camera = cam; sc.render.resolution_x, sc.render.resolution_y = W, H; nm = v.split(":")[0]
    if ":" in v and not v.startswith("free"):
        x0, y0, x1, y1 = map(float, v.split(":")[1].split(",")); sc.render.use_border = True; sc.render.use_crop_to_border = True; sc.render.border_min_x, sc.render.border_max_x = x0 / 1920, x1 / 1920; sc.render.border_min_y, sc.render.border_max_y = 1 - y1 / 818, 1 - y0 / 818
    elif v.startswith("free"):
        p, r = v.split(":")[1].split(">"); t, ln = r.split("@"); d = bpy.data.cameras.new("F"); o = bpy.data.objects.new("F", d); sc.collection.objects.link(o); o.location = Vector(map(float, p.split(","))); o.rotation_euler = (Vector(map(float, t.split(","))) - o.location).to_track_quat("-Z", "Y").to_euler(); d.lens = float(ln); d.clip_start = .005; sc.camera = o; sc.render.resolution_x, sc.render.resolution_y = round(1100 * rs), round(700 * rs); nm = "free" + str(views.index(v))
    sc.render.image_settings.file_format = "PNG"; sc.render.filepath = f"{out}_{nm}.png"; bpy.ops.render.render(write_still=True); print("WROTE", sc.render.filepath)
