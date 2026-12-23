"""Real hand (3D scan 'Hand Scan 5.1 Right Hand Holding Racket', jmulibraries, CC-BY) placed on our wheel rim. blender -b scenes/fab.blend -P hand_scan_place.py -- [ang=6] [phi=0] [out=prev.png]
Writes out/hand_scan_R.npz: verts in the STEER_PIVOT frame (metres), faces, handle removed."""
import bpy, sys, os, math, glob, numpy as np
from mathutils import Vector, Matrix
a = dict(q.split("=", 1) for q in (sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else []) if "=" in q); R = os.path.expanduser("~/ring"); sys.path.insert(0, R + "/scripts"); import lib_ring as L
sc = bpy.context.scene; old = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=glob.glob(R + "/assets/hands/racket/*.glb")[0]); so = next(o for o in bpy.data.objects if o not in old and o.type == "MESH"); me = so.data
V = np.array([so.matrix_world @ v.co for v in me.vertices]); F = np.array([p.vertices[:] for p in me.polygons]); _, inv = np.unique(np.round(V, 3), axis=0, return_inverse=True); print("SCAN", V.shape, F.shape, V.min(0).round(1), V.max(0).round(1))
# handle axis: centroids of thin slices at both free ends
z = V[:, 2]; ax = np.zeros(3); z0, z1 = z.min(), z.max(); top = V[z > z1 - 38]; c1 = (top.max(0) + top.min(0))/2; H = z1 - z0
def slice_c(q): s = V[abs(z - q) < 2.0]; return s
lo = None
for q in np.arange(z0 + 6, z0 + 90, 3):                          # lowest part of the handle under the fist: compact slice near the handle line
    s = slice_c(q); d = np.hypot(s[:, 0] - c1[0], s[:, 1] - c1[1]); s = s[d < 42]
    if len(s) > 60 and np.ptp(s[:, 0]) < 48 and np.ptp(s[:, 1]) < 48: lo = (s.max(0) + s.min(0))/2; print("low slice", q.round(1), lo.round(1), np.ptp(s, 0).round(1)); break
c1[2] = top[:, 2].mean(); ax = c1 - lo; ax /= np.linalg.norm(ax); print("AXIS", ax.round(3), "radius top", np.ptp(top[:, 0])/2, np.ptp(top[:, 1])/2)
t = (V - lo) @ ax; P = V - lo - np.outer(t, ax); rad = np.linalg.norm(P, axis=1); far = rad > 95; f = P[far].mean(0); f /= np.linalg.norm(f); s_ = np.cross(ax, f); arm = V[rad > 130]; print("forearm angle to handle up", np.degrees(np.arccos(((arm.mean(0) - V[(rad > 40) & (rad < 60)].mean(0)) / np.linalg.norm(arm.mean(0) - V[(rad > 40) & (rad < 60)].mean(0))) @ ax)).round(1))
grip = (rad > 24) & (rad < 48); tc = np.median(t[grip]); print("grip centre t", tc.round(1), "range", np.percentile(t[grip], [2, 98]).round(1), "handedness check side", np.sign(((V[grip] - lo) @ s_).mean()).round())
# scan frame -> (f = towards the elbow, s, up)
Q = np.stack([(V - lo) @ f, (V - lo) @ s_, t - tc], 1)/1000.0
# wheel frame: rim centre at angle ang (deg above 3 o'clock); up tangent; towards driver = -Y
rim = next(o for o in bpy.data.objects if o.name == "WHEEL_BASE"); T = bpy.data.objects["STEER_PIVOT"].matrix_world.inverted() @ rim.matrix_world; RV = np.array([T @ v.co for v in rim.data.vertices]); an = math.radians(float(a.get("ang", 6))); aa = np.arctan2(RV[:, 2], RV[:, 0]); rr = np.hypot(RV[:, 0], RV[:, 2]); k = (abs(aa - an) < .07) & (rr > .128); rc = (rr[k].min() + rr[k].max())/2; yc = (RV[k][:, 1].min() + RV[k][:, 1].max())/2; print("RIM r", rc.round(4), "thick", np.ptp(rr[k]).round(4), "depth", np.ptp(RV[k][:, 1]).round(4), "y", yc.round(4))
C = np.array([rc*math.cos(an), yc, rc*math.sin(an)]); up = np.array([-math.sin(an), 0, math.cos(an)]); out = np.array([math.cos(an), 0, math.sin(an)]); back = np.array([0, -1.0, 0]); phi = math.radians(float(a.get("phi", 0))); d_f = back*math.cos(phi) + out*math.sin(phi); d_s = np.cross(up, d_f); tilt = math.radians(float(a.get("tilt", 0)))
if tilt: d_f, up = d_f*math.cos(tilt) - up*math.sin(tilt), up*math.cos(tilt) + d_f*math.sin(tilt)
W = C + Q[:, :1]*d_f + Q[:, 1:2]*d_s + Q[:, 2:]*up; hr = float(a.get("hr", 21.5)); tip = np.percentile((t - tc)[(rad > 29) & (rad < 60) & (t - tc > 20)], 99.6); keep = (rad > hr) & ((t - tc) < tip + 1.5) & ~((rad < 27.5) & ((t - tc) > tip - 26) & (((V - lo) @ f) < 8)); print("THUMB TIP t", tip.round(1)); fk = keep[F].all(1); ids = np.unique(F[fk]); mp = -np.ones(len(V), int); mp[ids] = np.arange(len(ids)); np.savez(R + "/out/hand_scan_R.npz", v=W[ids].astype(np.float32), f=mp[F[fk]]); print("KEPT", len(ids), fk.sum())
bpy.data.objects.remove(so); m2 = bpy.data.meshes.new("HAND_SCAN"); m2.from_pydata(W[ids].tolist(), [], mp[F[fk]].tolist()); [setattr(p, "use_smooth", True) for p in m2.polygons]; o2 = bpy.data.objects.new("HAND_SCAN", m2); sc.collection.objects.link(o2); o2.parent = bpy.data.objects["STEER_PIVOT"]
mt = bpy.data.materials.new("HS"); mt.use_nodes = True; mt.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.62, .6, .57, 1); mt.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = .8; m2.materials.append(mt)
for o in bpy.data.objects:
    if o.name.startswith(("DRV_Glove", "DRV_Suit", "DRV_Epaul", "DRV_Flange", "DRV_Belt")) and a.get("suit", "0") == "0": o.hide_render = True
L.gpu(96); sc.cycles.samples = 96; sc.render.use_motion_blur = False; r_ = sc.render; r_.resolution_x, r_.resolution_y = 1920*2, 818*2; r_.use_border = r_.use_crop_to_border = True; x0, y0, x1, y1 = 640, 200, 1100, 640; r_.border_min_x, r_.border_max_x, r_.border_min_y, r_.border_max_y = x0/1920, x1/1920, 1 - y1/818, 1 - y0/818
w_ = bpy.data.lights.new("fill", "AREA"); w_.energy = 14; w_.size = 1.2; wo = bpy.data.objects.new("fill", w_); sc.collection.objects.link(wo); wo.parent = bpy.data.objects["EGO"]; wo.location = (.45, -.1, 1.25); wo.rotation_euler = (Vector((.45, -.1, 1.25)) - Vector((-.2, .45, .7))).to_track_quat("Z", "Y").to_euler()
sc.frame_set(int(a.get("frame", 60))); sc.view_settings.exposure = float(a.get("ev", 2.0)); im = r_.image_settings; im.file_format = "JPEG"; im.quality = 92; r_.filepath = a.get("out", R + "/renders/prev/_hs.jpg"); r_.use_file_extension = False; bpy.ops.render.render(write_still=True)
