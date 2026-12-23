"""Clay views of the right (or left) hand on the wheel. blender -b out/driver.blend -P r2_views.py -- out=renders/r2/x.png frame=136 side=R [swap=file.npz (R_v R_f L_v L_f car frame, metres)] [mat=clay|glove] [views=hero,eye,right,top,front]"""
import bpy, sys, os, math, numpy as np
sys.path.insert(0, os.path.expanduser("~/ring/scripts")); import lib_ring as L
from mathutils import Vector
a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--")+1:] if "=" in q); sc = bpy.context.scene; R = L.R; f = int(a.get("frame", 136)); side = a.get("side", "R")
with bpy.data.libraries.load(R + "/out/cockpit.blend", link=False) as (s_, d_): d_.objects = [n for n in s_.objects if n.startswith(("WHEEL_", "PADDLE", "STEER_PIVOT", "STALK", "COLUMN"))]
piv = None
for o in d_.objects:
    if o and o.name not in sc.collection.all_objects: sc.collection.objects.link(o)
    if o and o.name.startswith("STEER_PIVOT"): piv = o
T = np.genfromtxt(R + "/out/telemetry.csv", delimiter=",", names=True); st = float(T["steer_deg"][f-1])
if piv: piv.rotation_mode = "XYZ"; piv.rotation_euler[1] = -math.radians(st)
def mat(n, c, r=.6):
    m = bpy.data.materials.new(n); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (*c, 1); b.inputs["Roughness"].default_value = r; return m
mg, ms, mw = mat("cg", (.62, .60, .57)), mat("cs", (.22, .27, .42)), mat("cw", (.035, .035, .037), .5)
keep = {}
for o in list(sc.objects):
    n = o.name
    if o.type not in ("MESH", "CURVE"): continue
    k = "g" if n.startswith("DRV_Glove") else "s" if n.startswith("DRV_Suit") else "w" if n.startswith(("WHEEL_", "PADDLE", "STALK", "COLUMN")) else None
    if not k: o.hide_render = True; continue
    keep[n] = k
    if a.get("mat", "clay") == "clay" or k == "w": o.data.materials.clear(); o.data.materials.append({"g": mg, "s": ms, "w": mw}[k]); [setattr(p, "material_index", 0) for p in o.data.polygons]
print("KEEP", keep, "steer", st)
if "swap" in a:
    z = np.load(os.path.expanduser(a["swap"]))
    for s in "RL":
        if s + "_v" not in z: continue
        for o in [o for o in sc.objects if o.name == "DRV_Glove_" + s]: o.hide_render = True
        me = bpy.data.meshes.new("new" + s); me.from_pydata(z[s + "_v"].tolist(), [], z[s + "_f"].tolist()); me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool)); o = bpy.data.objects.new("new" + s, me); me.materials.append(mg); sc.collection.objects.link(o)
sc.frame_set(f); dg = bpy.context.evaluated_depsgraph_get()
go = bpy.data.objects.get("new" + side) or bpy.data.objects["DRV_Glove_" + side]; ev = go.evaluated_get(dg); m_ = ev.to_mesh(); co = np.empty(len(m_.vertices)*3); m_.vertices.foreach_get("co", co); co = co.reshape(-1, 3) @ np.array(ev.matrix_world)[:3, :3].T + np.array(ev.matrix_world)[:3, 3]; c = Vector(((co.min(0) + co.max(0))/2).tolist()); print("GLOVE box", co.min(0).round(3), co.max(0).round(3), len(co))
L.gpu(int(a.get("spp", 48))); w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (.55, .62, .72, 1); w.node_tree.nodes["Background"].inputs[1].default_value = .35
def lamp(n, p, e, s, col): l = bpy.data.lights.new(n, "AREA"); l.energy = e; l.size = s; l.color = col; o = bpy.data.objects.new(n, l); sc.collection.objects.link(o); o.location = p; o.rotation_euler = (o.location - c).to_track_quat("Z", "Y").to_euler()
lamp("k", c + Vector((.5, .35, .6)), 9, .25, (1, .95, .88)); lamp("f", c + Vector((-.7, -.4, .4)), 2.5, .5, (.85, .93, 1))
sc.view_settings.view_transform = "AgX"; sc.view_settings.exposure = .4; sc.render.film_transparent = False; sc.render.image_settings.file_format = "PNG"; outs = []
VW = dict(eye=(Vector((-.36, .12, .98)), 55), right=(c + Vector((.55, -.10, .06)), 60), top=(c + Vector((0, -.12, .60)), 60), front=(c + Vector((.18, .55, .22)), 60), left=(c + Vector((-.50, -.22, .10)), 60), cam=(Vector((.1686, -.1171, .9280)), 75))
for v in a.get("views", "hero,cam,eye,right,top,left").split(","):
    if v == "hero": cam = L.hero_camera(res_scale=1); x0, y0, x1, y1 = map(float, a.get("border", "800,280,1100,580").split(",")); r_ = sc.render; r_.resolution_x, r_.resolution_y = 1920*2, 818*2; r_.use_border = r_.use_crop_to_border = True; r_.border_min_x, r_.border_max_x, r_.border_min_y, r_.border_max_y = x0/1920, x1/1920, 1 - y1/818, 1 - y0/818
    else:
        p, le = VW[v]; cd = bpy.data.cameras.new(v); cam = bpy.data.objects.new(v, cd); sc.collection.objects.link(cam); cam.location = p; cd.lens = le if v in ("eye", "cam") else 50; cam.rotation_euler = (p - c).to_track_quat("Z", "Y").to_euler(); cd.clip_start = .01; r_ = sc.render; r_.use_border = False; r_.resolution_x = r_.resolution_y = 600
        if v not in ("eye", "cam"): cd.lens = 68
    sc.camera = cam; q = os.path.expanduser(a["out"]).replace(".png", f"_{v}.png"); sc.render.filepath = q; bpy.ops.render.render(write_still=True); outs.append(q)
print("VIEWS", outs)
