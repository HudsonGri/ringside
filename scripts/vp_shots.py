"""Real screenshots of the Blender window in 4K, one per job. Needs a display with a GPU behind it (tmp/setup_x.sh, tmp/vgl.sh on the box):
BLENDER_USER_CONFIG=~/ring/tmp/vpcfg DISPLAY=:10 vglrun -d :9 blender --enable-autoexec -p 0 0 3840 2160 scenes/X.blend --python scripts/vp_shots.py -- jobs.json OUTDIR
job: name, reel (shot of cloud/reel.py) + n, or frame; view "cam" or [eye, target, lens] with ref ego|lead|world; mode WIREFRAME|SOLID|MATERIAL|RENDERED (or a list of two: the viewport is split); sel (name starts to select), active, tab, hide, ev, look, spp, over (overlay switches), shade (shading switches)"""
import bpy, sys, os, json, time, math, subprocess
sys.path.insert(0, os.path.expanduser("~/ring/tmp/cloudlib"))
from mathutils import Vector
A = sys.argv[sys.argv.index("--") + 1:]; J = json.load(open(A[0])); OUT = os.path.expanduser(A[1]); os.makedirs(OUT, exist_ok=True); sc = bpy.context.scene; S = dict(i=0, st=0, t=0.0, idle=0, reel=None, split=False, sized=False)
def win(): return bpy.context.window_manager.windows[0]
def areas(k): return sorted([a for a in win().screen.areas if a.type == k], key=lambda a: a.x)
def gpu(): return int(subprocess.run("nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits", shell=True, capture_output=True, text=True).stdout.split()[0])
def layout():                                                       # a taller outliner, wide enough to read
    o = areas("OUTLINER")[0]; p = areas("PROPERTIES")[0]; old = o.as_pointer()
    R = lambda a: next(r for r in a.regions if r.type == "WINDOW")
    with bpy.context.temp_override(window=win(), screen=win().screen, area=p, region=R(p)): bpy.ops.screen.area_split(direction="HORIZONTAL", factor=.42)
    q = max(areas("PROPERTIES"), key=lambda a: a.y); q.type = "OUTLINER"
    with bpy.context.temp_override(window=win(), screen=win().screen, area=o, region=R(o)): bpy.ops.screen.area_close()
    print("VP areas", [(a.type, a.x, a.y, a.width, a.height) for a in win().screen.areas])
def frame_px(a, r3):                                                # the camera's frame in pixels of the window
    from bpy_extras.view3d_utils import location_3d_to_region_2d as L
    g = next(r for r in a.regions if r.type == "WINDOW"); r3.update(); M = sc.camera.matrix_world; P = [L(g, r3, M @ v) for v in sc.camera.data.view_frame(scene=sc)]; xs, ys = [p.x + g.x for p in P], [p.y + g.y for p in P]; return min(xs), max(xs), (min(ys) + max(ys))/2, g
def seam(x0, x1, yc):                                               # both halves of a split show the same picture, it runs on across the border
    for a in areas("VIEW_3D"):
        r3 = a.spaces.active.region_3d; r3.view_camera_offset = (0, 0); lo, hi = -30.0, 600.0
        for _ in range(30):
            r3.view_camera_zoom = (lo + hi)/2; u, v, y, g = frame_px(a, r3)
            if v - u < x1 - x0: lo = (lo + hi)/2
            else: hi = (lo + hi)/2
        for _ in range(4):
            u, v, y, g = frame_px(a, r3); r3.view_camera_offset = (r3.view_camera_offset[0] + .001, r3.view_camera_offset[1]); u2 = frame_px(a, r3)[0]; k = (u2 - u)/.001 or -1; ox = r3.view_camera_offset[0] - .001 + (x0 - u)/k; r3.view_camera_offset = (ox, r3.view_camera_offset[1] + .001); y2 = frame_px(a, r3)[2]; ky = (y2 - y)/.001 or -1; r3.view_camera_offset = (ox, r3.view_camera_offset[1] - .001 + (yc - y)/ky)
        print("VP seam", [round(q) for q in frame_px(a, r3)[:3]], "wanted", round(x0), round(x1), round(yc), flush=True)
def look_at(r3, eye, tgt, lens, sp):
    eye, tgt = Vector(eye), Vector(tgt); d = (eye - tgt); r3.view_perspective = "PERSP"; r3.view_rotation = d.to_track_quat("Z", "Y"); r3.view_location = tgt; r3.view_distance = d.length; sp.lens = lens
def apply(j):
    if j.get("reel"):
        import reel
        if S["reel"] != j["reel"]: reel.setup(sc, j["reel"], 1920); S["reel"] = j["reel"]
        reel.frame(sc, j["n"])
    elif "frame" in j: f = float(j["frame"]); sc.frame_set(int(f), subframe=f - int(f))
    for o in bpy.data.objects:
        if any(o.name.startswith(q) for q in j.get("hide", ())): o.hide_set(True) if o.name in bpy.context.view_layer.objects else None
        if any(o.name.startswith(q) for q in j.get("show", ())): o.hide_set(False) if o.name in bpy.context.view_layer.objects else None
    if "RENDERED" not in (j["mode"] if isinstance(j["mode"], list) else [j["mode"]]):      # light cards and panes stand in the way when nothing is rendered
        for o in bpy.context.view_layer.objects:
            if (o.type == "MESH" and not o.visible_camera) or (j.get("noglass", True) and any(q in o.name for q in ("GLASS_", "HAZE_", "DIRT_glass", "FRIT_", "WATER_glass", "SPLASH_glass", "BUG_", "CONTACT_SHADOW", "TYRE_TRACKS", "tearoff", "fence_sheet", "SPRAY", "FX_DUST"))): o.hide_set(True); S.setdefault("hid", []).append(o)
    elif S.get("hid"): [o.hide_set(False) for o in S.pop("hid")]
    if j.get("colors") and not S.get("col"): sys.path.insert(0, os.path.expanduser("~/ring/scripts")); import vp_colors; vp_colors.run(); S["col"] = True
    if not S.get("fix"):
        sys.path.insert(0, os.path.expanduser("~/ring/scripts")); import vp_fix; vp_fix.cards(); S["fix"] = True
        if j.get("gloves"): vp_fix.gloves()
    if j.get("wirecol"):                                            # wires in this colour (object colour), the selected ones stay orange
        for o in bpy.data.objects: o.color = (*j["wirecol"], 1)
    for q in j.get("wireon", ()):                                     # mesh lines drawn on these collections only
        for o in bpy.data.collections[q].all_objects:
            if o.type == "MESH": o.show_wire = True; o.show_all_edges = True
    for q in j.get("nocoll", ()):
        for o in bpy.data.collections[q].all_objects:
            if o.name in bpy.context.view_layer.objects: o.hide_set(True)
    vl = bpy.context.view_layer; [o.select_set(False) for o in list(bpy.context.selected_objects)]
    for o in vl.objects:
        if any(o.name.startswith(q) for q in j.get("sel", ())) and not o.hide_get():
            try: o.select_set(True)
            except Exception: pass
        c = j.get("selcoll")
        if c and any(o.name in bpy.data.collections[q].all_objects for q in c if q in bpy.data.collections):
            try: o.select_set(True)
            except Exception: pass
    if j.get("active") and j["active"] in vl.objects: vl.objects.active = vl.objects[j["active"]]
    V = sc.view_settings; V.view_transform = j.get("vt", "AgX"); V.look = j.get("look", "AgX - Medium High Contrast") if V.view_transform == "AgX" else "None"; V.exposure = j.get("ev", 0.0); V.gamma = 1.0
    c = sc.cycles; c.preview_samples = j.get("spp", 128); c.use_preview_adaptive_sampling = True; c.preview_adaptive_threshold = .02; c.use_preview_denoising = True; c.device = "GPU"
    for k, v in (("preview_denoiser", "OPTIX"), ("preview_denoising_input_passes", "RGB_ALBEDO_NORMAL"), ("preview_denoising_start_sample", 8)):
        try: setattr(c, k, v)
        except Exception as e: print("VP", k, e)
    sc.render.preview_pixel_size = "1"; sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 3840, 1636, 100
    M = j["mode"] if isinstance(j["mode"], list) else [j["mode"]]
    if len(M) == 2 and not S["split"]:
        a = areas("VIEW_3D")[0]
        with bpy.context.temp_override(window=win(), screen=win().screen, area=a, region=next(r for r in a.regions if r.type == "WINDOW")): bpy.ops.screen.area_split(direction="VERTICAL", factor=j.get("split", .5))
        S["split"] = True
    for k, a in enumerate(areas("VIEW_3D")):
        sp = a.spaces.active; r3 = sp.region_3d; sh = sp.shading; ov = sp.overlay; m = M[min(k, len(M) - 1)]; sp.clip_start, sp.clip_end = .02, 30000; sh.type = m; sp.show_region_ui = False; sp.show_region_toolbar = k == 0
        if m == "SOLID": sh.light = "STUDIO"; sh.color_type = "MATERIAL"; sh.show_cavity = True; sh.cavity_type = "BOTH"; sh.show_specular_highlight = True
        if m == "WIREFRAME": sh.wireframe_color_type = j.get("wcol", "THEME"); sh.show_xray_wireframe = True; sh.xray_alpha_wireframe = 0.0
        ov.show_overlays = True; ov.show_stats = k == 0; ov.show_floor = False; ov.show_axis_x = ov.show_axis_y = False; ov.show_relationship_lines = False; ov.show_extras = j.get("extras", False); ov.show_bones = False; ov.show_motion_paths = False; ov.show_cursor = False; ov.show_object_origins = False; ov.show_wireframes = False
        if len(M) == 2 and m == "RENDERED": ov.show_overlays = False
        for q, v in {**j.get("shade", {}), **(j.get("shade%d" % k, {}))}.items(): setattr(sh, q, v)
        for q, v in {**j.get("over", {}), **(j.get("over%d" % k, {}))}.items(): setattr(ov, q, v)
        w = j.get("view%d" % k, j["view"])
        if w == "cam":
            r3.view_perspective = "CAMERA"; sc.camera.data.show_passepartout = True; sc.camera.data.passepartout_alpha = j.get("pass", .85); sc.camera.data.show_name = False; r3.view_camera_offset = j.get("camoff", (0, 0)); r3.view_camera_zoom = j.get("zoom%d" % k, j.get("zoom", 29.0))
        else:
            eye, tgt, lens = w; ref = j.get("ref", "world"); f = sc.frame_current_final; M4 = None
            if ref != "world": import reel; M4 = reel.car(ref, f, True); eye, tgt = M4 @ Vector(eye), M4 @ Vector(tgt)
            look_at(r3, eye, tgt, lens, sp)
    if j.get("seam"):
        V3 = areas("VIEW_3D"); x0, x1 = V3[0].x, V3[-1].x + V3[-1].width; m = j["seam"]; seam(x0 + m, x1 - m, V3[0].y + V3[0].height*j.get("seamy", .5))
    p = areas("PROPERTIES")[0].spaces.active
    try: p.context = j.get("tab", "RENDER")
    except Exception as e: print("VP tab", e)
    o = areas("OUTLINER")[0]
    if j.get("center"):                                              # object list opens at the active object
        with bpy.context.temp_override(window=win(), area=o, region=next(r for r in o.regions if r.type == "WINDOW")):
            try: bpy.ops.outliner.show_active()
            except Exception as e: print("VP show_active", e)
    if j.get("outl"):
        with bpy.context.temp_override(window=win(), area=o, region=next(r for r in o.regions if r.type == "WINDOW")):
            try: bpy.ops.outliner.show_one_level(open=False); bpy.ops.outliner.show_one_level(open=False); [bpy.ops.outliner.show_one_level(open=True) for _ in range(int(j["outl"]))]
            except Exception as e: print("VP outliner", e)
    for a in win().screen.areas: a.tag_redraw()
def step():
    try:
        if not S["sized"]:
            layout(); S["sized"] = True; return 1.0
        if S["i"] >= len(J): print("VP all done", flush=True); bpy.ops.wm.quit_blender(); return None
        j = J[S["i"]]; now = time.time()
        if S["st"] == 0: t = now; apply(j); print("VP", j["name"], "set up in %.1f s" % (time.time() - t), flush=True); S.update(st=1, t=time.time(), idle=0, busy=0); return j.get("first", 3.0)
        r = "RENDERED" in (j["mode"] if isinstance(j["mode"], list) else [j["mode"]]); e = now - S["t"]
        if r and e < j.get("max", 420):                             # busy first (the scene is copied to the card before that), then quiet for ten seconds: "Rendering Done"
            g = gpu(); S["busy"] = S.get("busy", 0) + (g > 50); S["idle"] = S["idle"] + 1 if g < 8 and (S["busy"] >= 3 or e > 80) else 0
            if S["idle"] < 5 or e < j.get("min", 25): return 2.0
        with bpy.context.temp_override(window=win()): bpy.ops.screen.screenshot(filepath=f"{OUT}/{j['name']}.png")
        print("VP", j["name"], "taken after %.0f s" % e, "| memory of Blender %.1f GB, card" % (int(open("/proc/self/statm").read().split()[1])*4096/1e9), subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip(), flush=True); S.update(i=S["i"] + 1, st=0); return .5
    except Exception as e: import traceback; traceback.print_exc(); print("VP ERROR", str(e)[:400], flush=True); S.update(i=S["i"] + 1, st=0); return .5
bpy.app.timers.register(step, first_interval=2.0)
