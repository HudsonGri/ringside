"""S4: the camera flight and the front that turns laser points into the finished world. Shared by both passes so that they match to the pixel.
cam_keys() -> frames, positions, quaternions; front_group() -> shader node group: W = 1 where the finished world stands, BAND = glow round the front, SKY = the sky fading in, Q = metres behind the front, SEAM = thin line of light on the front
Grid: 96 pictures (8 beats of 12). The front passes the camera at 37, the world is complete by about 73, constant 95 m/s to the last picture."""
import bpy, numpy as np, os, math
from mathutils import Vector, Matrix, Quaternion
R = os.path.expanduser("~/ring"); N = 96; LENS = 19.; SHUTTER = .24      # both passes: long enough for speed, short enough to read a tree
S0, S1 = 3672., 4034.                                             # metres along the lap: down the plunge into the compression, the climb ahead
def path():
    g = np.load(R + "/geo/w_geo.npz"); S = g["S"]; I = lambda k, s: np.interp(s, S, g[k]); f = np.arange(-2, N + 4); u = (f - 1) / (N - 1.); s = S0 + (S1 - S0) * u; ss = lambda t: t * t * (3 - 2 * t); sm = lambda v, k=9: np.convolve(np.pad(v, k, "edge"), np.hanning(2 * k + 3)[1:-1] / np.hanning(2 * k + 3).sum(), "valid")
    h = np.interp(u, [0, .30, .62, .84, 1.], [8.5, 4.6, 1.9, 1.35, 1.9]); d = np.interp(u, [0, .25, .5, .75, 1.], [2.6, .6, -1.5, -.4, .9]); h, d = sm(h), sm(d); P = lambda s_, d_, h_: np.c_[I("x", s_) - I("ty", s_) * d_, I("y", s_) + I("tx", s_) * d_, I("zf", s_) + d_ * I("bank", s_) + h_]
    p = P(s, d, h); la = np.interp(u, [0, .5, 1.], [62., 52., 58.]); t = P(s + la, d * .25, 1.1 + .10 * h); t = np.c_[sm(t[:, 0]), sm(t[:, 1]), sm(t[:, 2])]; p[:, 2] = sm(p[:, 2], 5); hd = np.unwrap(np.arctan2(*(t - p)[:, [1, 0]].T)); roll = sm(np.gradient(hd)) * 25 * .16; return f, s, p, t, roll
def cam_keys():
    f, s, p, t, roll = path(); q = []
    for a, b, r in zip(p, t, roll): z = (Vector(a) - Vector(b)).to_track_quat("Z", "Y"); q.append(z @ Quaternion((0, 0, 1), r))
    for i in range(1, len(q)):
        if q[i].dot(q[i - 1]) < 0: q[i] = -q[i]
    return f, s, p, q
def curves(idb):
    act = idb.animation_data.action; return act.fcurves if hasattr(act, "fcurves") else [c for l in act.layers for s in l.strips for b in s.channelbags for c in b.fcurves]
def make_camera(sc, name="REEL_SCAN"):
    d = bpy.data.cameras.new(name); c = bpy.data.objects.new(name, d); sc.collection.objects.link(c); d.sensor_width = 36.; d.lens = LENS; d.clip_start = .05; d.clip_end = 60000.; d.dof.use_dof = False; c.rotation_mode = "QUATERNION"
    for f, s, p, q in zip(*cam_keys()): c.location = p; c.rotation_quaternion = q; c.keyframe_insert("location", frame=int(f)); c.keyframe_insert("rotation_quaternion", frame=int(f))
    for fc in curves(c): [setattr(k, "interpolation", "LINEAR") for k in fc.keyframe_points]
    sc.camera = c; sc.frame_start, sc.frame_end = 1, N; r = sc.render; r.fps = 25; r.resolution_x, r.resolution_y, r.resolution_percentage = 3840, 1636, 100; r.use_border = False; sc.cycles.rolling_shutter_type = "NONE"; return c
def front_radius(f):                                                # distance of the front from the start point: overtakes the camera from behind at frame 30, then runs away from it
    f = np.asarray(f, float); v = (S1 - S0) / (N - 1.); c = v * (f - 1); return np.where(f < 30, c - 10 - 2.2 * (30 - f), (v * 29 - 10) * np.exp((f - 30) / 21.))
def sky(f): u = np.clip((np.asarray(f, float) - 50) / 24, 0, 1); return u * u * (3 - 2 * u)
def front_group():
    if "REEL_FRONT" in bpy.data.node_groups: return bpy.data.node_groups["REEL_FRONT"]
    f, s, p, t, _ = path(); O = p[2]; G = bpy.data.node_groups.new("REEL_FRONT", "ShaderNodeTree"); [G.interface.new_socket(k, in_out="OUTPUT", socket_type="NodeSocketFloat") for k in ("W", "BAND", "SKY", "Q", "SEAM")]; n, l = G.nodes.new, G.links.new; go = n("NodeGroupOutput"); ge = n("ShaderNodeNewGeometry")
    def mt(op, a, b=0., c=0.):
        x = n("ShaderNodeMath"); x.operation = op
        for i, v in enumerate((a, b, c)): l(v, x.inputs[i]) if hasattr(v, "node") else setattr(x.inputs[i], "default_value", v)
        return x.outputs[0]
    def ss(v, a, b): x = n("ShaderNodeMapRange"); x.interpolation_type = "SMOOTHSTEP"; l(v, x.inputs[0]); x.inputs[1].default_value, x.inputs[2].default_value = a, b; return x.outputs[0]
    def noise(sc_, det): x = n("ShaderNodeTexNoise"); l(ge.outputs["Position"], x.inputs["Vector"]); x.inputs["Scale"].default_value = sc_; x.inputs["Detail"].default_value = det; return x.outputs["Fac"]
    vR, vS = n("ShaderNodeValue"), n("ShaderNodeValue"); vR.name, vS.name = "R", "SKY"
    for v, fn in ((vR, front_radius), (vS, sky)):
        for i in range(-1, N + 4): v.outputs[0].default_value = float(fn(i)); v.outputs[0].keyframe_insert("default_value", frame=i)
    for fc in curves(G): [setattr(k, "interpolation", "LINEAR") for k in fc.keyframe_points]
    sp = n("ShaderNodeSeparateXYZ"); l(ge.outputs["Position"], sp.inputs[0]); dx, dy = mt("SUBTRACT", sp.outputs[0], float(O[0])), mt("SUBTRACT", sp.outputs[1], float(O[1])); dist = mt("SQRT", mt("ADD", mt("MULTIPLY", dx, dx), mt("MULTIPLY", dy, dy))); wob = mt("ADD", mt("MULTIPLY", mt("SUBTRACT", noise(.085, 3), .5), 26.), mt("MULTIPLY", mt("SUBTRACT", noise(.9, 3), .5), 7.)); q = mt("ADD", mt("SUBTRACT", vR.outputs[0], dist), wob)
    far = mt("MULTIPLY", mt("GREATER_THAN", dist, 700.), vS.outputs[0]); W = mt("MAXIMUM", ss(q, 0., 7.), far); l(W, go.inputs[0]); l(mt("MULTIPLY", ss(q, -34., 0.), mt("SUBTRACT", 1., ss(q, 0., 16.))), go.inputs[1]); l(vS.outputs[0], go.inputs[2]); l(q, go.inputs[3]); l(mt("MULTIPLY", mt("MULTIPLY", ss(q, -1.5, 2.2), mt("SUBTRACT", 1., ss(q, 2.6, 7.5))), mt("LESS_THAN", dist, 700.)), go.inputs[4]); return G
