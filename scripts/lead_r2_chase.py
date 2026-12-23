"""close views of the finished car in an assembled scene: blender -b scenes/T_porsche.blend -P lead_r2_chase.py -- frames=196 cam=chase,tail out=DIR [res=1920,1040] [ev=2.0] [spp=160]"""
import bpy, sys, os, time
sys.path.insert(0, os.path.expanduser("~/ring/scripts")); import lib_ring as L
from mathutils import Vector
a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--")+1:] if "=" in q); sc = bpy.context.scene; D = bpy.data; r = sc.render
CH = {"chase": ((-1.75, -7.4, 1.18), (-.10, -1.0, .66), 62), "tail": ((-.55, -4.9, .95), (-.05, -2.0, .60), 55), "quarter": ((-3.6, -6.2, 1.15), (-.15, -.9, .62), 52), "back": ((0, -9.5, 1.10), (0, -1, .70), 95), "left": ((-1.35, -4.2, .70), (-.62, -2.0, .45), 60), "right": ((1.7, -4.1, .85), (.62, -2.0, .48), 60), "glass": ((-.25, -5.2, 1.32), (0, -1.5, 1.05), 90), "side": ((-6.5, -2.6, 1.05), (-.5, -.3, .62), 50)}
L.gpu(int(a.get("spp", 160))); sc.cycles.adaptive_threshold = .02; cd = D.cameras.new("CHASE"); cam = D.objects.new("CHASE", cd); sc.collection.objects.link(cam); cam.parent = D.objects["LEAD_ROOT"]; sc.camera = cam; r.use_border = False; r.resolution_percentage = 100; r.resolution_x, r.resolution_y = map(int, a.get("res", "1920,1040").split(",")); im = r.image_settings; im.media_type = "IMAGE"; im.file_format = "JPEG"; im.quality = 94; sc.view_settings.exposure = float(a.get("ev", 2.0)); sc.cycles.rolling_shutter_type = "NONE"
if a.get("spray", "0") == "0":
    for q in D.objects:
        if q.name.startswith("SPRAY"): q.hide_render = True
od = a["out"]; os.makedirs(od, exist_ok=True)
for f in [int(q) for q in a["frames"].split(",")]:
    for cn in a["cam"].split(","): p, t_, l = CH[cn]; cam.location = p; cam.rotation_euler = (Vector(t_) - Vector(p)).to_track_quat("-Z", "Y").to_euler(); cd.lens = l; t = time.time(); sc.frame_set(f); r.use_file_extension = False; r.filepath = f"{od}/{a.get('tag', 'x')}_{cn}_{f:04d}.jpg"; bpy.ops.render.render(write_still=True); print(f"CHASE {cn} {f} {time.time()-t:.1f}s", flush=True)
