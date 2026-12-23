"""What the GoPro on the cage arm records: renders the shot from its own lens, for the picture on its rear screen (about 55 px wide in the film, so small and fast).
blender -b SHOT.blend -P cockpit_pov.py -- frames=1-425 [spp=24] [ev=1.4] [out=~/ring/out/gopro_pov]
SHOT: assemble.py -- driver=0 world=1 out=cockpit_wip/shot_pov.blend (about 14 GB without the driver)      then: cockpit_screens.py out/telemetry.csv out/screens --only gopro"""
import bpy, sys, os, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lib_ring as L
from mathutils import Vector as V, Matrix
a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--") + 1:]); sc = bpy.context.scene; out = os.path.expanduser(a.get("out", "~/ring/out/gopro_pov")); os.makedirs(out, exist_ok=True); root = bpy.data.objects["EGO_ROOT"]
hid = 0
for o in bpy.data.objects:      # the camera itself, the driver and everything behind the lens stay out of the way
    if o.name.startswith(("GP", "SCREEN_GOPRO", "SEAT", "CAGE", "zip", "INTERCOM", "NET")) or any("DRIVER" in c.name.upper() for c in o.users_collection): o.hide_render = True; hid += 1
c = bpy.data.cameras.new("POV"); c.lens_unit = "FOV"; c.angle = math.radians(104); c.clip_start = .02; c.clip_end = 6000; cam = bpy.data.objects.new("POV", c); sc.collection.objects.link(cam); cam.parent = root; z = V((.055, -1, .050)).normalized(); x = V((0, 0, 1)).cross(z).normalized(); y = z.cross(x); p = V((.399, .602, .891)) - z * .024 + x * .0198 * -1; cam.matrix_local = Matrix(((x.x, y.x, z.x, p.x), (x.y, y.y, z.y, p.y), (x.z, y.z, z.z, p.z), (0, 0, 0, 1))); sc.camera = cam
L.gpu(int(a.get("spp", 24))); sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 480, 320, 100; sc.render.use_border = False; sc.use_nodes = False; sc.render.use_compositing = False; sc.render.use_sequencer = False
for vl in sc.view_layers: vl.use = vl == sc.view_layers[0]
sc.render.use_persistent_data = True; sc.view_settings.view_transform = "AgX"; sc.view_settings.exposure = float(a.get("ev", 1.4)); sc.render.image_settings.media_type = "IMAGE" if hasattr(sc.render.image_settings, "media_type") else None; sc.render.image_settings.file_format = "JPEG"; sc.render.image_settings.quality = 93; print("POV hidden", hid, "colls", [q.name for q in sc.collection.children], flush=True)
fr = [f for q in a.get("frames", "1").split(",") for f in (range(int(q.split("-")[0]), int(q.split("-")[1]) + 1) if "-" in q else [int(q)])]
for f in fr:
    fp = f"{out}/p_{f:04d}.jpg"
    if os.path.exists(fp) and "force" not in a: continue
    t = time.time(); sc.frame_set(f); sc.render.filepath = fp; bpy.ops.render.render(write_still=True); print("POV", f, round(time.time() - t, 1), "s", flush=True)
