"""Render the centre console from the recovered viewpoint of the reference photo, for a side-by-side. blender -b FILE.blend -P cockpit_match.py -- POSE.json OUT.png [spp] [ev]"""
import bpy, sys, os, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lib_ring as L
from mathutils import Matrix, Vector as V
a = sys.argv[sys.argv.index("--") + 1:]; J = json.load(open(a[0])); sc = bpy.context.scene; R = Matrix(J["R"]).transposed(); K = Matrix(J["frame"]); C = V(J["C"]) / 1000      # photo camera: x right, y down, z forward
cam = Matrix.Identity(4); X, Y, Z = R.col[0], R.col[1], R.col[2]
for i in range(3): cam[i][0], cam[i][1], cam[i][2], cam[i][3] = X[i], -Y[i], -Z[i], C[i]
d = bpy.data.cameras.new("M"); o = bpy.data.objects.new("M", d); sc.collection.objects.link(o); o.parent = bpy.data.objects["EGO_ROOT"]; o.matrix_parent_inverse = Matrix.Identity(4); o.matrix_local = K @ cam; sc.camera = o; W, H = J["w"], J["h"]; k = 1100 / W; sc.render.resolution_x, sc.render.resolution_y = round(W * k), round(H * k); k = float(a[5]) if len(a) > 4 else k; sc.render.resolution_x, sc.render.resolution_y = round(W * k), round(H * k); d.sensor_fit = "HORIZONTAL"; d.sensor_width = 36; d.lens = J["f"] * 36 / W; d.shift_x = .5 - J["cx"] / W; d.shift_y = (J["cy"] - H / 2) / W; d.clip_start = C.length - .40
for q in sc.objects:
    if q.type == "MESH" and q.name.startswith(("SEAT", "CAGE", "zip", "NET", "BELT", "INTERCOM", "GLASS", "Body", "Door", "CABLE", "TIMER", "GP", "BOX", "HIT", "DUST", "Window", "MIRROR", "RADIO", "HEADER", "Engine", "SCREEN_TIMER")): q.hide_render = True
if len(a) > 4: x0, y0, x1, y1 = map(float, a[4].split(",")); sc.render.use_border = sc.render.use_crop_to_border = True; sc.render.border_min_x, sc.render.border_max_x, sc.render.border_min_y, sc.render.border_max_y = x0 / W, x1 / W, 1 - y1 / H, 1 - y0 / H      # crop in photo pixels, then zoom
L.gpu(int(a[2]) if len(a) > 2 else 192); w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (.55, .60, .68, 1); w.node_tree.nodes["Background"].inputs[1].default_value = .12
for p, s, e in (((-.34, .02, .40), .035, 3.0), ((.05, .30, .42), .03, 2.0), ((.02, -.46, .40), .035, 1.6), ((-.12, .36, .40), .025, 1.0), ((.30, -.20, .36), .025, 1.2)):      # show stand: a few small lamps overhead
    q = bpy.data.lights.new("A", "AREA"); q.energy = e; q.size = s; u = bpy.data.objects.new("A", q); sc.collection.objects.link(u); u.parent = o.parent; u.location = K @ V(p); u.rotation_euler = (K.translation - u.location).to_track_quat("-Z", "Y").to_euler()
sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"; sc.view_settings.exposure = float(a[3]) if len(a) > 3 else 1.6; sc.render.image_settings.file_format = "PNG"; sc.render.filepath = a[1]; sc.render.use_motion_blur = False; bpy.ops.render.render(write_still=True); print("MATCH", a[1])
