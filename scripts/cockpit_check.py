"""Acceptance test: append out/cockpit.blend into an empty scene, animate from the telemetry, render frames through the hero lens with motion blur.
blender -b --factory-startup -P cockpit_check.py -- OUTPREFIX frames(comma) [spp] [exposure]"""
import bpy, sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import lib_ring as L, cockpit_anim
a = sys.argv[sys.argv.index("--") + 1:]; R = L.R; bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
L.append(os.environ.get("CK_FILE", R + "/out/cockpit.blend"), collections=["COCKPIT"]); root = bpy.data.objects["EGO_ROOT"]; print("CHK top", [c.name for c in sc.collection.children], "root in", [c.name for c in root.users_collection])
cockpit_anim.animate(R + "/out/telemetry.csv", steer=True); L.gpu(int(a[2]) if len(a) > 2 else 128); L.hero_camera(parent=root); sc.render.fps = 25; sc.render.use_motion_blur = True; sc.render.motion_blur_shutter = .5
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; e = w.node_tree.nodes.new("ShaderNodeTexEnvironment"); e.image = bpy.data.images.load(R + "/cockpit_wip/tex/test.hdr"); w.node_tree.links.new(e.outputs[0], w.node_tree.nodes["Background"].inputs[0])
sc.view_settings.view_transform = "AgX"; sc.view_settings.exposure = float(a[3]) if len(a) > 3 else 1.6
import time
for f in a[1].split(","):
    sc.frame_set(int(f)); O = bpy.data.objects; p = O["STEER_PIVOT"]; g = lambda n: round(math.degrees(O[n].rotation_euler[1]), 2); k = O["CABLE"].data.shape_keys; dg = bpy.context.evaluated_depsgraph_get(); v = O["CABLE"].evaluated_get(dg).data.vertices; h = [o for o in O if o.name.startswith("HIT_")]; print("CHK f", f, "steer", round(-math.degrees(p.rotation_euler[1]), 1), "paddles R L", g("PADDLE_R_PIVOT"), g("PADDLE_L_PIVOT"), "cable eval", round(k.eval_time, 1), "mid vertex", [round(c, 3) for c in v[len(v) // 2].co], "strikes showing", sum(1 for o in h if not o.hide_render and o["age"] >= 0), "of", len(h), "timer frame", bpy.data.images["seq_ck_scr_timer"].filepath[-20:])
    t = time.time(); sc.render.filepath = f"{a[0]}_{int(f):04d}.png"; bpy.ops.render.render(write_still=True); print("CHK rendered", f, round(time.time() - t, 1), "s")
