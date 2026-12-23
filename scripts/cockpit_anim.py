"""Secondary motion of the cockpit from the telemetry: import and call animate(csv, fps=25, start=1) after appending COCKPIT.
MIRROR_PIVOT, GP_PIVOT and BOX_PIVOT shiver on their mounts; hanging leads are solved by cockpit_rope.py. Each mount is a damped oscillator pushed by the car's
ax, ay, az (200 Hz from anim.npz when it lies beside the csv, else the 25 Hz csv), by road buzz that grows with speed, and by kerb strikes in the given time windows.
Integrated at 1 kHz, keyed at sub samples per frame so motion blur sees the shiver. assemble.py already keys STEER_PIVOT, so steering is left alone unless steer=True."""
import csv, json, math, os
import numpy as np
G9 = 9.81
#            Hz   zeta  deg rms of buzz at 220 km/h, deg per g of steady load, deg of kerb strike, limit deg
PARTS = {"MIRROR_PIVOT": (23.0, .10, .045, .05, .28, .60), "GP_PIVOT": (13.0, .08, .22, .28, 1.30, 2.60), "BOX_PIVOT": (29.0, .09, .055, .05, .30, .70)}
def _load(path):
    r = list(csv.DictReader(open(path))); return {k: np.array([float(q[k] or 0) for q in r]) for k in r[0]}
def events(path):
    """events.json beside the csv: shifts, kerb window, dirt and bug hits (empty when there is no file)"""
    p = os.path.join(os.path.dirname(os.path.abspath(path)), "events.json"); return json.load(open(p)) if os.path.exists(p) else {}
def _kerbs(path):
    k = events(path).get("kerb") or []; return tuple(map(tuple, k)) if k and hasattr(k[0], "__len__") else (tuple(k),) if k else ()
def _osc(force, f, zeta, dt):
    """x'' = force - 2 zeta w x' - w^2 x, semi-implicit; returns w^2 x, i.e. the response in units of the force"""
    w = 2 * math.pi * f; x = v = 0.0; out = np.empty(len(force))
    for i, a in enumerate(force): v += dt * (a - 2 * zeta * w * v - w * w * x); x += dt * v; out[i] = x
    return out * w * w
def motion(path, sub=4, fps=25.0, buzz=1.0, seed=4, kerbs=None):
    """-> frame offsets, {pivot: (n, 3) radians}, (n, 2) cable shape-key values, steer radians; no Blender needed"""
    kerbs = _kerbs(path) if kerbs is None else kerbs; T = _load(path); t = T["t"]; dt = .001; tt = np.arange(t[0] - .6, t[-1] + .1, dt); nz = os.path.join(os.path.dirname(os.path.abspath(path)), "anim.npz")
    if os.path.exists(nz): A = np.load(nz); ax, ay, az = (np.interp(tt, A["t"], A["ego_" + k]) for k in ("ax", "ay", "az"))
    else: ax, ay, az = (np.interp(tt, t, T[k]) for k in ("ax", "ay", "az"))
    sp = np.interp(tt, t, T["speed_kmh"]) / 220; r = np.random.default_rng(seed); n = len(tt); F = np.fft.rfftfreq(n, dt)
    def noise(lo, hi): S = np.fft.rfft(r.standard_normal(n)); S[(F < lo) | (F > hi)] = 0; q = np.fft.irfft(S, n); return q / q.std()
    env, hit = np.zeros(n), np.zeros(n)
    for a, b in kerbs:
        env = np.maximum(env, np.where(tt < a, 0, np.where(tt < b, 1 - np.exp(-np.clip(tt - a, 0, 9) / .012), np.exp(-np.clip(tt - b, 0, 9) / .09))))
        for c, k in ((a, 1.0), (b, -.7)): m = (tt >= c) & (tt < c + .020); hit[m] += k * np.sin(np.pi * (tt[m] - c) / .020)
    ft = np.arange(int(round((t[-1] - t[0]) * fps)) * sub + 1) / fps / sub; out = {}; core = (tt > t[0] + .5) & (tt < (kerbs[0][0] - .2 if kerbs else t[-1]))
    for nm, (f, z, rms, per_g, kick, lim) in PARTS.items():
        ch = []
        for load, share in ((-ax - .4 * az, 1.0), (ay, .8), (.5 * ay, .6)):
            q = _osc(noise(5, 45), f, z, dt); q *= rms * share / q[core].std(); k = _osc(noise(12, 60) * env * .55 + hit * 1.6, f, z, dt); k *= kick * share / max(1e-9, abs(k).max()); s = _osc(load, f, z, dt) * per_g * share
            d = q * sp * buzz + s + k; ch.append(lim * np.tanh(d / lim))        # soft stop instead of a flat clip
        out[nm] = np.radians(np.stack([np.interp(ft + t[0], tt, c) for c in ch], 1))
    sw = []      # the hanging loop goes opposite to the load: about 1.6 Hz, lightly damped, one shape-key unit = 20 mm at mid-span
    for load in (ay, ax): q = _osc(-(load + noise(1, 9) * .10 * sp * buzz) - _osc(hit * 2.2 + noise(4, 14) * env * .5, 9, .3, dt), 1.6, .15, dt); sw.append(np.interp(ft + t[0], tt, 1.7 * np.tanh(q * .62 / 1.7)))
    return ft * fps, out, np.stack(sw, 1), np.radians(np.interp(ft + t[0], t, T["steer_deg"]))
def _curve(idb, path, index, x, y, interp="LINEAR"):
    ad = idb.animation_data or idb.animation_data_create(); act = ad.action
    if not act: import bpy; act = ad.action = bpy.data.actions.new(idb.name + "_ck")
    if hasattr(act, "fcurve_ensure_for_datablock"): fc = act.fcurve_ensure_for_datablock(idb, path, index=index)
    else: fc = act.fcurves.find(path, index=index) or act.fcurves.new(path, index=index)
    fc.keyframe_points.clear() if hasattr(fc.keyframe_points, "clear") else None; fc.keyframe_points.add(len(x)); co = np.empty(2 * len(x)); co[0::2] = x; co[1::2] = y; fc.keyframe_points.foreach_set("co", co); fc.keyframe_points.foreach_set("interpolation", np.full(len(x), {"CONSTANT": 0, "LINEAR": 1}[interp], int)); fc.update()
PADDLE_T = dict(start=-.183, stop=-.043, let_go=.120)      # seconds from the shift of events.json; sound and fingers use the same three numbers
def paddle_curve(dt):
    """share of the travel, dt seconds from the shift: .14 s to the stop, met with some speed; held; when the finger lets go the spring throws it home within two frames, a hair (6 %) past rest and back"""
    dt = np.asarray(dt, float); k = np.clip((dt - PADDLE_T["start"]) / (PADDLE_T["stop"] - PADDLE_T["start"]), 0, 1); q = np.maximum(dt - PADDLE_T["let_go"], 0); w, z = 2 * math.pi * 8.5, .67; wd = w * math.sqrt(1 - z * z); return k * k * (2 - k) * np.exp(-z * w * q) * (np.cos(wd * q) + z * w / wd * np.sin(wd * q))
def _paddles(path, fps, start):
    """pull and release at every shift of events.json, 11 mm at the outer edge of the blade"""
    import bpy; f = os.path.join(os.path.dirname(os.path.abspath(path)), "events.json"); sh = json.load(open(f)).get("shifts", []) if os.path.exists(f) else []; n = 0
    for side, sg in (("R", -1), ("L", 1)):
        e = bpy.data.objects.get(f"PADDLE_{side}_PIVOT"); ts = [float(q["t"]) for q in sh if str(q.get("paddle", "right" if q.get("to", 0) > q.get("frm", 0) else "left")).upper().startswith(side)]
        if not e: continue
        x = [start - 1.0]; y = [0.0]; amp = math.radians(float(e.get("travel_deg", 6.9)))
        for t0 in sorted(ts): dt = np.r_[np.linspace(-.185, -.043, 30), np.linspace(.118, .36, 62)]; x += list(start + (t0 + dt) * fps); y += list(sg * amp * paddle_curve(dt)); n += 1
        _curve(e, "rotation_euler", 1, np.array(x), np.array(y))
    return n
def _feed(path, fps, start, lag=3):
    """GoPro rear screen: feed frame n - lag at film frame n, once out/screens/gopro_feed/f_0001.jpg ... covers the shot; the still stand-in until then"""
    import bpy, glob; m = bpy.data.materials.get("ck_scr_gopro"); nd = m and m.node_tree.nodes.get("FEED"); d = os.path.join(os.path.dirname(os.path.abspath(path)), "screens", "gopro_feed"); n = len(glob.glob(d + "/f_[0-9][0-9][0-9][0-9].jpg")); need = sum(1 for _ in open(path)) - 2 - lag
    if not nd: return
    if n < need or not os.path.exists(d + "/f_0001.jpg"): print("GoPro screen: feed has", n, "of", need, "frames, showing the stand-in"); return
    i = bpy.data.images.get("seq_gopro_feed") or bpy.data.images.load(d + "/f_0001.jpg"); i.name = "seq_gopro_feed"; i.source = "SEQUENCE"; i.filepath = d + "/f_0001.jpg"; nd.image = i; u = nd.image_user; u.frame_start = start + lag; u.frame_duration = n; u.frame_offset = 0; u.use_auto_refresh = True; u.use_cyclic = False; print("GoPro screen: live feed,", n, "frames,", lag, "late")
def _lead(ob):
    """radio lead of the driver file, if it is in the scene: rubber a little lighter and its clips in plain metal, so that it does not melt into the dark seat"""
    import bpy
    m = bpy.data.materials.get("DRV_LeadRubber"); b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if m and m.node_tree else None
    if b and not m.get("ck_lighter"):
        t, s = m.node_tree, b.inputs["Base Color"]; m["ck_lighter"] = 1
        if s.is_linked: x = t.nodes.new("ShaderNodeVectorMath"); x.operation = "SCALE"; x.inputs[3].default_value = 1.9; t.links.new(s.links[0].from_socket, x.inputs[0]); t.links.new(x.outputs[0], s)
        else: s.default_value = [min(1, c * 1.9) for c in s.default_value[:3]] + [1]
    c, k = ob.get("DRV_Lead_clip"), bpy.data.materials.get("ck_clip_metal")
    if c and k:
        for q in c.material_slots: q.material = k
    print("radio lead:", "rubber x1.9" if b else "no DRV_LeadRubber", "| clips metal" if c and k else "| clips unchanged")
def _glare(path, fps, start):
    """reflections on display glass and gloss panel brighten and fade with the light of the forest (gobo_mb.png, as assemble.py does for its own lamps). files without the group CK_GLARE are left alone"""
    import bpy, json
    g = bpy.data.node_groups.get("CK_GLARE"); d = os.path.dirname(os.path.abspath(path)); f, j, a = (os.path.join(d, n) for n in ("gobo_mb.png", "gobo.json", "anim.npz"))
    if not g or not all(os.path.exists(q) for q in (f, j, a)): return
    i = bpy.data.images.load(f); i.colorspace_settings.name = "Non-Color"; w, h = i.size; p = np.empty(w * h * 4, np.float32); i.pixels.foreach_get(p); row = p.reshape(h, w, 4)[int(h * 6 / 30):int(h * 11 / 30), :, 0].mean(0); bpy.data.images.remove(i); G_, A = json.load(open(j)), np.load(a); t = np.arange(A["t"][0], A["t"][-1], 1 / fps); l = np.interp(np.interp(t, A["t"], A["ego_s"]) + 4, np.linspace(G_["S0"], G_["S1"], w), row)
    k = np.exp(-.5 * (np.arange(-12, 13) / 4.0) ** 2); l = np.convolve(np.pad(l, 12, mode="edge"), k / k.sum(), "valid"); y = .40 + 1.0 * l; _curve(g, 'nodes["GLARE"].outputs[0].default_value', 0, start + (t - t[0]) * fps, y); o = bpy.data.objects.get("GLARE_CLUSTER")
    if o and "yaw" in A.files:      # the window light on the dial's glass slides a little as the car turns and rolls
        sm = lambda v, n: np.convolve(np.pad(v, n, mode="edge"), np.hanning(2 * n + 1) / np.hanning(2 * n + 1).sum(), "valid"); yw = np.interp(t, A["t"], np.unwrap(A["yaw"])); rl = np.interp(t, A["t"], A["roll"]) if "roll" in A.files else 0 * t; q = np.tanh(sm(np.gradient(yw, t), 9) * 2.2 + (rl - rl.mean()) * 9) * .013; m = o.data.vertices; ax = (o.matrix_basis.to_3x3() @ (m[1].co - m[0].co)).normalized()
        for c in range(3): _curve(o, "delta_location", c, start + (t - t[0]) * fps, ax[c] * q)
    print("glass reflections: strength", round(float(y.min()), 2), "..", round(float(y.max()), 2))
def animate(path, fps=25.0, start=1, sub=4, buzz=1.0, seed=4, steer=False, kerbs=None):
    import bpy
    fr, piv, sway, st = motion(path, sub, fps, buzz, seed, kerbs); fr = fr + start; ob = bpy.data.objects
    for nm, q in piv.items():
        if nm in ob:
            ob[nm].rotation_mode = "XYZ"
            for i in range(3): _curve(ob[nm], "rotation_euler", i, fr, q[:, i])
    import cockpit_rope; cockpit_rope.bake(path, fps, start, 2, _kerbs(path) if kerbs is None else kerbs)      # every hanging lead, solved as an elastic rod (cached per telemetry)
    _paddles(path, fps, start); _feed(path, fps, start)
    import cockpit_glass; cockpit_glass.animate(path, fps, start)      # insects (events.json) and debris (glass_hits.json) on the windscreen
    _lead(ob); _glare(path, fps, start); p = ob.get("STEER_PIVOT")
    if p and steer: p.rotation_mode = "XYZ"; _curve(p, "rotation_euler", 1, fr, -st)
    print("cockpit animated:", int((len(fr) - 1) / sub), "frames,", len(fr), "keys per channel, from", path)
if __name__ == "__main__":
    import sys
    if "--" in sys.argv: animate(sys.argv[sys.argv.index("--") + 1])
    elif len(sys.argv) > 1:      # python cockpit_anim.py telemetry.csv -> statistics
        fr, piv, sway, st = motion(sys.argv[1]); s = fr / 25; kw = (_kerbs(sys.argv[1]) or ((1e9, 1e9),))[0]; k = (s > kw[0]) & (s < kw[1] + .2); c = (s > .5) & (s < min(kw[0] - .2, s[-1]))
        for nm, q in piv.items(): d = np.degrees(q); print(nm, "deg rms", d[c].std(0).round(3), "peak", abs(d[c]).max(0).round(3), "| kerb peak", abs(d[k]).max(0).round(3))
        print("CABLE sway rms", sway[c].std(0).round(2), "peak", abs(sway[c]).max(0).round(2), "| kerb peak", abs(sway[k]).max(0).round(2), "| step per frame max", abs(np.diff(sway[::4], axis=0)).max(0).round(2))
