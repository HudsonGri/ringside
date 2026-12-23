"""S3: the drone behind our car, film frames 290-367. In an assembled scene: blender -b SCENE -P reel_world.py -P reel_drone.py -- [save=scenes/x.blend] or [frames=290-367 out=DIR scale=.25 spp=24 step=2]
The camera hangs on a smoothed path of our car and on the heading of the road, not on the car's yaw, so it does not shake when the car moves. Camera object REEL_DRONE."""
import bpy, numpy as np, os, sys, math, time
from mathutils import Vector
sys.path.insert(0, os.path.expanduser("~/ring/scripts")); import lib_ring as L
R = os.path.expanduser("~/ring"); a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--") + 1:] if "=" in q) if "--" in sys.argv else {}
#        frame   x(right) y(ahead) z(up)   look at y, z   lens
KEYS = ((290.,    0.0,  -24.0,  14.5,   15.0, 1.0,   28.), (312.,   -.6,  -20.5,  12.6,   16.0, 1.0,   28.), (334.,  -1.6,  -16.0,   9.6,   17.5, 1.1,   27.), (352.,  -1.6,  -12.4,   7.0,   19.0, 1.2,   25.), (367.,   -.4,  -10.0,   5.4,   20.0, 1.3,   24.))
def smooth(v, s): k = np.exp(-.5 * (np.arange(-4 * s, 4 * s + 1) / s) ** 2); k /= k.sum(); return np.convolve(np.pad(v, 4 * s, mode="reflect", reflect_type="odd"), k, "valid")
def install(sc):
    A = np.load(R + "/out/anim.npz"); g = np.load(R + "/geo/w_geo.npz") if os.path.exists(R + "/geo/w_geo.npz") else None; F = np.arange(286, 372); t = np.arange(0, A["t"][-1], .04); E = {k: np.interp(t, A["t"], A["ego_" + k]) for k in "xyz"}; hd = np.unwrap(np.arctan2(-np.gradient(smooth(E["x"], 6)), np.gradient(smooth(E["y"], 6)))); px, py, pz, hd = smooth(E["x"], 4), smooth(E["y"], 4), smooth(E["z"], 9), smooth(hd, 9); K = np.array(KEYS)
    from numpy.polynomial import polynomial as Po
    def key(i):      # smooth curve through the keys
        x = K[:, 0]; y = K[:, i]; m = np.gradient(y, x); j = np.clip(np.searchsorted(x, F) - 1, 0, len(x) - 2); h = x[j + 1] - x[j]; u = np.clip((F - x[j]) / h, -.2, 1.3); return (2*u**3 - 3*u**2 + 1) * y[j] + (u**3 - 2*u**2 + u) * h * m[j] + (-2*u**3 + 3*u**2) * y[j + 1] + (u**3 - u**2) * h * m[j + 1]
    cx, cy, cz, ly, lz, le = [key(i) for i in range(1, 7)]; i = np.clip(F - 1, 0, len(t) - 1); c, s = np.cos(hd[i]), np.sin(hd[i]); P = np.c_[px[i] + c * cx - s * cy, py[i] + s * cx + c * cy, pz[i] + cz]; T = np.c_[px[i] - s * ly, py[i] + c * ly, pz[i] + lz]; j = np.clip(i + 14, 0, len(t) - 1); T[:, 2] += (pz[j] - pz[i]) * .8
    d = bpy.data.cameras.new("REEL_DRONE"); o = bpy.data.objects.new("REEL_DRONE", d); sc.collection.objects.link(o); d.sensor_width = 36; d.clip_start = .1; d.clip_end = 60000; d.dof.use_dof = False; o.rotation_mode = "QUATERNION"; q0 = None; bank = smooth(np.gradient(hd), 8)[i] * 25 * .10
    for n, f in enumerate(F):
        q = (Vector(P[n]) - Vector(T[n])).to_track_quat("Z", "Y"); from_ = q @ __import__("mathutils").Quaternion((0, 0, 1), float(bank[n])); q = -from_ if q0 is not None and from_.dot(q0) < 0 else from_; q0 = q; o.location = P[n]; o.rotation_quaternion = q; d.lens = float(le[n]); o.keyframe_insert("location", frame=int(f)); o.keyframe_insert("rotation_quaternion", frame=int(f)); d.keyframe_insert("lens", frame=int(f))
    sc.camera = o; sc.render.use_border = False; sc.cycles.rolling_shutter_type = "NONE"; sc.render.motion_blur_shutter = .5; print("DRONE keyed", F[0], F[-1]); return o
if __name__ == "__main__":
    sc = bpy.context.scene; install(sc)
    if "save" in a: sc.render.resolution_x, sc.render.resolution_y = 3840, 1636; bpy.ops.wm.save_as_mainfile(filepath=os.path.join(R, a["save"])); print("SAVED", a["save"])
    if "frames" in a:
        L.gpu(int(a.get("spp", 24))); sc.cycles.adaptive_threshold = .05; s = float(a.get("scale", .25)); sc.render.resolution_x, sc.render.resolution_y = round(3840 * s), round(1636 * s); im = sc.render.image_settings; im.media_type = "MULTI_LAYER_IMAGE"; im.file_format = "OPEN_EXR_MULTILAYER"; im.color_depth = "16"; im.exr_codec = "DWAA"; f0, f1 = map(int, a["frames"].split("-")); os.makedirs(R + "/" + a["out"], exist_ok=True)
        for f in range(f0, f1 + 1, int(a.get("step", 1))): t0 = time.time(); sc.frame_set(f); sc.render.filepath = R + "/" + a["out"] + "/f_%04d.exr" % f; bpy.ops.render.render(write_still=True); print("FRAME", f, "%.1fs" % (time.time() - t0), flush=True)
