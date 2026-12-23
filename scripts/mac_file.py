"""The scene as one self-contained file.
blender -b scenes/E15.blend -P scripts/mac_file.py -- mode=one  out=DIR/NAME.blend      everything inside one file: driver, spray, drops and screens stand still at FRAME, the rest moves
blender -b scenes/E15.blend -P scripts/mac_file.py -- mode=full out=DIR/NAME.blend      the whole project: caches, volumes and screen pictures go to DIR/data (hard links), paths are relative"""
import bpy, sys, os, re, math, glob, numpy as np
from mathutils import Matrix, Vector
a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--") + 1:]); MODE, OUT, FRAME = a["mode"], os.path.expanduser(a["out"]), int(a.get("frame", 290)); R = os.path.expanduser("~/ring"); sys.path[:0] = [R + "/scripts", R + "/tmp/cloudlib"]; sc = bpy.context.scene
import vp_colors, vp_fix, reel_world, reel
ap = lambda p: os.path.realpath(bpy.path.abspath(p))
print("MF outside light", reel_world.install()); vp_colors.run(); vp_fix.cards(); vp_fix.gloves()
for o in bpy.data.objects:
    if o.name.startswith("NET"): o.hide_render = True; o.hide_viewport = True                       # the window net hangs a little outside the pane; only the film camera never sees that
sc.frame_set(FRAME)
# ---- views to jump to: cameras that ride along with our car
V = bpy.data.collections.new("VIEWS"); sc.collection.children.link(V); ego = bpy.data.objects.get("EGO") or bpy.data.objects["EGO_ROOT"]; lv, bd = reel.car("ego", FRAME, True), reel.car("ego", FRAME, False)
def cam(nm, m, lens, end=2000.0):
    d = bpy.data.cameras.new(nm); d.lens = lens; d.clip_start = .01; d.clip_end = end; d.passepartout_alpha = .6; o = bpy.data.objects.new(nm, d); V.objects.link(o); o.parent = ego; o.matrix_parent_inverse = ego.matrix_world.inverted(); o.matrix_world = m; o.display_type = "WIRE"; return o
def aim(f, e, t): e, t = Vector(e), Vector(t); return f @ Matrix.Translation(e) @ (e - t).to_track_quat("Z", "Y").to_matrix().to_4x4()
cam("View 2 overhead", lv @ Matrix(((0, 1, 0, 1.05), (-1, 0, 0, 4.5), (0, 0, 1, 17.2), (0, 0, 0, 1))), 28); cam("View 3 both cars", aim(lv, (-6.2, 13.6, 3.6), (.9, 4.6, .4)), 32); cam("View 4 driver from the bonnet", aim(bd, (-.335, 1.90, 1.125), (-.36, .15, .87)), 35); cam("View 5 hand and paddle", aim(bd, (.040, .640, .738), (-.219, .474, .752)), 40); cam("View 6 valley", aim(lv, (-120, -230, 190), (10, 40, 0)), 34, 30000)
# ---- external files
seq = [i for i in bpy.data.images if i.source == "SEQUENCE"]; cache = [(o, m) for o in bpy.data.objects for m in o.modifiers if m.type == "MESH_CACHE"]; dep = 0
if MODE == "one":
    for o in {o for o, _ in cache}:
        if o.data.users > 1: o.data = o.data.copy()
    keep = {o.name: [(m.name, m.show_viewport) for m in o.modifiers] for o, _ in cache}
    for o, _ in cache:
        for m in o.modifiers: m.show_viewport = m.type == "MESH_CACHE"
    dg = bpy.context.evaluated_depsgraph_get(); dg.update(); bad = []
    for o in {o for o, _ in cache}:
        e = o.evaluated_get(dg); me = e.to_mesh(); n = len(me.vertices)
        if n != len(o.data.vertices): bad.append((o.name, n, len(o.data.vertices))); e.to_mesh_clear(); continue
        c = np.empty(n*3, np.float32); me.vertices.foreach_get("co", c); e.to_mesh_clear(); o.data.vertices.foreach_set("co", c); o.data.update()
    for o, m in cache: o.modifiers.remove(m) if m.name in o.modifiers else None
    for o in {bpy.data.objects[n] for n in keep}:
        for nm, sv in keep[o.name]:
            if nm in o.modifiers: o.modifiers[nm].show_viewport = sv
    print("MF frozen", len(cache), "caches, not matching:", bad)
    for i in seq:
        f = re.sub(r"(\d+)(\.\w+)$", lambda q: str(FRAME).zfill(len(q[1])) + q[2], ap(i.filepath)); assert os.path.exists(f), f; i.source = "FILE"; i.filepath = f; i.reload(); i.pack()
    for v in bpy.data.volumes:
        f = re.sub(r"(\d+)(\.\w+)$", lambda q: str(FRAME).zfill(len(q[1])) + q[2], ap(v.filepath)); assert os.path.exists(f), f; v.is_sequence = False; v.filepath = f
    CAP = {"body.png": 8192, "gobo_soft.png": 8192, "glove": 4608}; big = 0
    for i in bpy.data.images:
        w, h = i.size
        if i.source not in ("FILE", "GENERATED") or not w: continue
        cap = next((c for q, c in CAP.items() if i.name.startswith(q)), 8192 if w > 5*h or h > 5*w else 4096)
        if max(w, h) > cap and i.is_float and not i.packed_file:    # 16 bit heights: Blender would store them as 200 MB of floats
            import subprocess; t = f"/tmp/mf_{i.name}"; subprocess.run([R + "/venv/bin/python", "-c", "import cv2, sys; q = cv2.imread(sys.argv[1], cv2.IMREAD_UNCHANGED); k = int(sys.argv[3])/max(q.shape[:2]); cv2.imwrite(sys.argv[2], cv2.resize(q, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)); print('MF 16 bit', q.dtype, q.shape)", ap(i.filepath), t, str(cap)], check=True); cspace = i.colorspace_settings.name; i.filepath = t; i.reload(); i.colorspace_settings.name = cspace; i.pack(); big += 1
        elif max(w, h) > cap: k = cap/max(w, h); i.scale(max(1, round(w*k)), max(1, round(h*k))); i.pack(); big += 1
        elif not i.packed_file: i.pack()
    try: bpy.ops.file.pack_all()
    except Exception as e: print("MF pack_all", str(e)[:200])
    print("MF pictures made smaller", big, "| volumes packed", [(v.name, bool(v.packed_file)) for v in bpy.data.volumes])
    left = [i.name for i in bpy.data.images if i.source == "FILE" and i.size[0] and not i.packed_file]; print("MF pictures still outside:", left)
else:
    D = os.path.dirname(OUT) + "/data"; os.makedirs(D, exist_ok=True); num = 0
    def take(f):                                                    # one file or a whole numbered sequence -> data/, returns the new relative path
        global num
        p = ap(f); rel = os.path.relpath(p, R + "/out"); t = D + "/" + rel; os.makedirs(os.path.dirname(t), exist_ok=True); g = [p]
        if f in SEQ: g = glob.glob(re.sub(r"\d+(\.\w+)$", r"*\1", p))
        for x in g:
            y = os.path.dirname(t) + "/" + os.path.basename(x)
            if not os.path.exists(y): os.link(x, y)
            num += 1
        return "//data/" + rel
    SEQ = {i.filepath for i in seq} | {v.filepath for v in bpy.data.volumes if v.is_sequence}
    for i in bpy.data.images:
        if i.source == "SEQUENCE": i.filepath = take(i.filepath)
        elif i.source == "FILE" and i.size[0] and not i.packed_file: i.pack()
    for v in bpy.data.volumes: v.filepath = take(v.filepath)
    for o, m in cache: m.filepath = take(m.filepath)
    print("MF files beside the scene", num)
# ---- how it looks when it opens
sc.render.engine = "CYCLES"; sc.cycles.denoiser = "OPENIMAGEDENOISE"; sc.cycles.preview_denoiser = "AUTO"; sc.cycles.preview_samples = 64; sc.cycles.use_preview_denoising = True; sc.cycles.preview_adaptive_threshold = .05; sc.cycles.device = "GPU"; vs = sc.view_settings; vs.view_transform = "AgX"; vs.look = "AgX - Medium High Contrast"; vs.exposure = 2.2; sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 1920, 818, 100; sc.render.filepath = "//"; sc.render.image_settings.media_type = "IMAGE"; sc.render.image_settings.file_format = "PNG"; sc.render.use_persistent_data = False; sc.frame_set(FRAME)
for s in bpy.data.screens:
    for ar in s.areas:
        if ar.type == "VIEW_3D":
            sp = ar.spaces.active; r3 = sp.region_3d; sp.clip_start = .02; sp.clip_end = 30000; h = sp.shading; h.type = "SOLID"; h.color_type = "MATERIAL"; h.light = "STUDIO"; h.show_cavity = True; h.cavity_type = "BOTH"; ov = sp.overlay; ov.show_floor = ov.show_axis_x = ov.show_axis_y = ov.show_relationship_lines = ov.show_extras = ov.show_bones = ov.show_cursor = ov.show_object_origins = False; ov.show_stats = True
            e, t = lv @ Vector((-6.2, 13.6, 3.6)), lv @ Vector((.9, 4.6, .4)); d = e - t; r3.view_perspective = "PERSP"; r3.view_rotation = d.to_track_quat("Z", "Y"); r3.view_location = t; r3.view_distance = d.length; sp.lens = 32
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import release_note; release_note.apply(MODE if MODE == "one" else "full")
for o in bpy.context.view_layer.objects: o.select_set(False)
try: bpy.context.preferences.filepaths.save_version = 0
except Exception: pass
os.makedirs(os.path.dirname(OUT), exist_ok=True); bpy.ops.wm.save_as_mainfile(filepath=OUT, compress=True, relative_remap=False); print("MF SAVED", OUT, os.path.getsize(OUT)//10**6, "MB", flush=True)
