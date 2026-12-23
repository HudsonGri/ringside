"""Cameras, time and look of the behind-the-scenes reel (REEL.md). loop.py: cam=reel shot=NAME -> setup(sc, NAME, w), then frame(n) for picture n = 1.. of the shot. look(shot, n) = grading per picture (no Blender needed)."""
import math, os, numpy as np
R = next((q for q in (os.path.expanduser("~/ring"), "/home/hudson/ring") if os.path.exists(q)), "/home/hudson/ring"); A = None
def ss(a, b, x): t = np.clip((x - a)/(b - a), 0, 1); return t*t*(3 - 2*t)
def lin(pts, x): p = np.array(pts, float); return float(np.interp(x, p[:, 0], p[:, 1]))
def smooth(pts, x): 
    p = np.array(pts, float); i = int(np.clip(np.searchsorted(p[:, 0], x) - 1, 0, len(p) - 2)); return float(p[i, 1] + (p[i+1, 1] - p[i, 1])*ss(p[i, 0], p[i+1, 0], x))
# ---------- where the cars are at a film frame (same numbers the scene is keyed with)
def anim():
    global A
    if A is None: A = dict(np.load(R + "/out/anim.npz"))
    return A
def car(which, f, level=True):
    from mathutils import Matrix, Euler
    a = anim(); t = (f - 1)/25.0; g = lambda k: float(np.interp(t, a["t"], a[which + "_" + k])); yaw = float(np.interp(t, a["t"], np.unwrap(a[which + "_yaw"])))
    if which == "ego": z, p, r = g("z") + g("heave"), g("grade") - g("pitch"), g("bank") + g("roll")
    else: z, p, r = g("wz"), g("wgrade"), g("wbank")
    if level: p = r = 0.0; z = g("wz") if which == "lead" else g("z")
    return Matrix.Translation((g("x"), g("y"), z)) @ Euler((p, r, yaw), "YXZ").to_matrix().to_4x4()
# ---------- lens: from the film's fisheye to a straight-line lens, continuously
HERO = np.array([.06741289794, 0, -9.6623e-6, 0])                  # angle = k1 r + k2 r^2 + k3 r^3 + k4 r^4, r in mm on a 36 mm sensor
_fit = {}
def rect(f):
    if f not in _fit: r = np.linspace(.05, 20.5, 300); M = np.stack([r, r**2, r**3, r**4], 1); _fit[f] = np.linalg.lstsq(M, np.arctan(r/f), rcond=None)[0]
    return _fit[f]
def spline(keys, dens=8, sig=3.0):                                  # keys (n, values...) -> function of n: C1 through the keys, then softened over sig pictures
    K = np.array([k[0] for k in keys], float); V = np.array([k[1:] for k in keys], float); x = np.arange(K[0] - 40, K[-1] + 40, 1/dens); d = np.diff(V, axis=0)/np.diff(K)[:, None]; m = np.zeros_like(V); m[1:-1] = (d[:-1]*np.diff(K)[1:, None] + d[1:]*np.diff(K)[:-1, None])/(np.diff(K)[1:] + np.diff(K)[:-1])[:, None]; q = np.clip(x, K[0], K[-1]); i = np.clip(np.searchsorted(K, q, side="right") - 1, 0, len(K) - 2); h = (K[i+1] - K[i])[:, None]; u = ((q - K[i])/h[:, 0])[:, None]
    y = (2*u**3 - 3*u**2 + 1)*V[i] + (u**3 - 2*u**2 + u)*h*m[i] + (-2*u**3 + 3*u**2)*V[i+1] + (u**3 - u**2)*h*m[i+1]; kk = int(round(4*sig*dens)); g = np.exp(-.5*(np.arange(-kk, kk + 1)/(sig*dens))**2); g /= g.sum(); y = np.stack([np.convolve(np.pad(c, (len(g)//2, len(g)//2), mode="edge"), g, "valid") for c in y.T], 1); return lambda n: np.array([np.interp(n, x, c) for c in y.T])
# ---------- shots
class Shot:
    n = 100; pano = False; shutter = .5; eps = 2e-3; outside = False; vol = 0; hide = (); stable = False; sunvol = None; lag = 0; bare = (); pre = (); spray = 1.0; dust = 1.0; mist = ""; gloss = 1.0          # gloss: share of the wide soft sun that is mirrored in wet surfaces (seen from outside it turned half the road white)
    def film(s, n): return 290.0                                    # film frame at picture n (fractions allowed)
    def speed(s, n): return (s.film(n + .05) - s.film(n - .05))/.1
    def pose(s, n, f): raise NotImplementedError                    # picture n, film frame f (the same instant) -> 4x4 world matrix of the camera
    def glass(s, n): return 1.25                                    # mirror image in our windscreen: 1.25 as in the film, less = a polarising filter
    def lens(s, n): return 35.0
    def focus(s, n): return None                                    # (distance m, f-stop)
    def before(s, sc, n): pass
def aim(p, t, roll=0.0):
    from mathutils import Matrix, Vector
    p, t = Vector(p), Vector(t); return Matrix.Translation(p) @ (p - t).to_track_quat("Z", "Y").to_matrix().to_4x4() @ Matrix.Rotation(math.radians(roll), 4, "Z")
class S23(Shot):
    """S2 + S3: time stops, the camera leaves its mount, passes the windscreen, looks back at the driver, circles and rises; clay runs over everything and goes; time starts again"""
    n = 312; pano = True; F0 = 290.0; outside = True; pre = ("NET",); dust = .70
    def spray_at(s, n): return 4.0 + 6.0*float(ss(229, 246, n)) if s.outside else 1.0
    def film(s, n):
        n = n - 1
        if n < 12: return s.F0 - 6 + n - n*n/24.0                    # full speed -> 0 within a beat
        if n < 228: return s.F0
        q = n - 228; return s.F0 + (q*q/24.0 if q < 12 else 6 + (q - 12))
    KEYS = [  # n, frame of reference, position, point looked at, roll, mix hero lens -> straight lens, focal length, focus distance, f-stop
        (50, "b", (.200, .36, .905), (.235, 2.2, .885), 0, .30, 24, .55, 4.0), (56, "b", (.218, .64, .918), (.215, 3.0, .92), 0, .52, 24, .30, 4.5), (61, "b", (.222, .90, .955), (.34, 3.6, .95), 0, .68, 24, 2.0, 4.0), (68, "b", (.215, 1.36, 1.075), (1.35, 3.4, .92), 3, .88, 24, 5.0, 4.0), (75, "b", (.13, 1.78, 1.15), (2.6, 2.35, .72), 5, 1, 25, 3.0, 4.0), (83, "b", (-.06, 2.02, 1.17), (1.6, .75, .80), 4, 1, 27, 2.2, 4.0), (92, "b", (-.25, 2.02, 1.15), (-.33, .30, .885), 1, 1, 31, 1.55, 3.5), (106, "b", (-.335, 1.90, 1.125), (-.36, .15, .87), 0, 1, 35, 1.62, 3.5),
(122, "b", (-.42, 2.9, 1.17), (-.24, .55, .83), 0, 1, 33, 2.4, 4.0)]
    CRANE = [  # n, target in the level frame of our car, azimuth (90 = in front, 180 = left of the car, 270 = behind), elevation, distance, focal length
        (120, (-.18, .55, .80), 101, 9, 2.9, 32), (134, (-.05, .85, .68), 127, 10, 4.9, 30), (150, (.20, 1.3, .60), 158, 14, 7.0, 29), (166, (.60, 2.7, .50), 177, 28, 9.6, 28), (184, (.95, 4.0, .30), 183, 58, 13.6, 28), (206, (1.05, 4.5, 0), 181, 87.5, 16.4, 28), (229, (1.05, 4.5, 0), 183, 88.5, 17.2, 28), (249, (1.05, 4.2, 0), 211, 82, 20.0, 28), (264, (.95, 4.6, .2), 245, 55, 24.0, 28), (280, (.5, 5.0, .4), 264, 24, 25.7, 27), (297, (.5, 6.5, .8), 264.8, 17.3, 24.2, 25), (312, (.3, 8.0, 1.0), 267.7, 12.5, 23.1, 24)]
    def crane(s, n):
        from mathutils import Vector, Matrix
        if not hasattr(s, "cr"):
            K = []
            for m in (83, 92, 106): q = s.sp(m); p, t = q[:3], q[3:6]; d = p - t; D = float(np.linalg.norm(d)); K.append((m, *t, math.degrees(math.atan2(d[1], d[0])) % 360, math.degrees(math.asin(d[2]/D)), math.log(D), q[8]))
            for m, t, az, el, D, f in s.CRANE: K.append((m, *t, az, el, math.log(D), f))
            s.cr = spline(K, sig=3.2)
        q = s.cr(n); az, el, D = math.radians(q[3]), math.radians(q[4]), math.exp(q[5]); h = np.array([math.cos(az), math.sin(az), 0]); z = h*math.cos(el) + np.array([0, 0, math.sin(el)]); u = -h*math.sin(el) + np.array([0, 0, math.cos(el)]); p = q[:3] + z*D; x = np.cross(u, z)
        return Matrix(((x[0], u[0], z[0], p[0]), (x[1], u[1], z[1], p[1]), (x[2], u[2], z[2], p[2]), (0, 0, 0, 1))), D, float(q[6])
    def path(s, hero):                                              # everything in the level frame of our car (which stands still until time starts again)
        if not hasattr(s, "sp"):
            from mathutils import Vector
            L0, B0 = car("ego", s.F0), car("ego", s.F0, False); inv = L0.inverted(); m = inv @ hero; p = m.translation; fw = m.to_3x3() @ Vector((0, 0, -1)); t = p + fw*1.6; base = aim(p, t).to_3x3().inverted() @ m.to_3x3(); roll = math.degrees(math.atan2(base[1][0], base[0][0])); T = {"b": inv @ B0, "l": inv @ L0}
            K = [(n, *p, *t, roll, 0.0, 24.0, .95, 5.6) for n in (0, 14, 24)] + [(38, *(p + Vector((.012, .085, -.006))), *(t + Vector((.10, .25, -.02))), roll*.8, .05, 24.0, .95, 5.0)]
            for n, r, a, b, ro, w, f, fd, fs in s.KEYS: K.append((n, *(T[r] @ Vector(a)), *(T[r] @ Vector(b)), ro, w, f, fd, fs))
            s.K = K; s.sp = spline(K, sig=2.6)
        return s.sp
    def state(s, n): return s.sp(max(n, 0))
    def pose(s, n, f):
        if n <= 13: return car("ego", f, False) @ s.local             # still on its mount, shaking with the car
        q = s.state(min(n, 118)); a = aim(q[:3], q[3:6], q[6])
        if n > 94:
            b = s.crane(n)[0]; w = float(ss(94, 112, n)); a = a.lerp(b, w) if w < 1 else b; a = __import__("mathutils").Matrix.LocRotScale(a.translation, a.to_quaternion(), None)
        return car("ego", f) @ a
    def before(s, sc, n):
        import bpy
        if not hasattr(s, "sp"): sc.frame_set(int(s.F0)); h = bpy.data.objects["CAM_HERO"].matrix_world.copy(); s.path(h); sc.frame_set(int(s.F0) - 6)
        if n <= 13: f = s.film(n); sc.frame_set(int(f), subframe=f - int(f)); s.local = car("ego", f, False).inverted() @ bpy.data.objects["CAM_HERO"].matrix_world
        s.wave(n)
    def poly(s, n): q = s.state(min(n, 118)); w = float(np.clip(q[7], 0, 1)); u = float(ss(94, 112, n)); f = float(q[8])*(1 - u) + (s.crane(n)[2]*u if u > 0 else 0); return (1 - w)*HERO + w*rect(round(f*8)/8)
    def mm(s, n): q = s.state(min(n, 118)); w = float(np.clip(q[7], 0, 1)); u = float(ss(94, 112, n)); f = float(q[8])*(1 - u) + (s.crane(n)[2]*u if u > 0 else 0); return (1 - w)*10.0 + w*f
    def focus(s, n):
        q = s.state(min(n, 118)); u = float(ss(94, 112, n)); return (float(q[9]), float(q[10])) if u <= 0 else (float(q[9])*(1 - u) + s.crane(n)[1]*u, float(q[10])*(1 - u) + 5.6*u)
    def glass(s, n): return 1.25*(1 - ss(62, 70, n)) + .06*ss(62, 70, n)
    ON = [(94, -1), (97, .1), (108, 2.2), (120, 5.5), (132, 16), (144, 48), (156, 150), (168, 460), (176, 1500), (190, 9000)]; OFF = [(167, -1), (170, .2), (179, 5), (187, 25), (195, 140), (203, 900), (212, 9000)]
    def radius(s, pts, n):
        p = np.array(pts, float); i = int(np.clip(np.searchsorted(p[:, 0], n) - 1, 0, len(p) - 2)); a, b = p[i, 1], p[i+1, 1]; u = (n - p[i, 0])/(p[i+1, 0] - p[i, 0]); u = min(max(u, 0), 1); return a + (b - a)*u if a <= 0 else a*(b/a)**u
    def wave(s, n):
        import bpy, reel_mat
        if not s.clay: return
        c = car("ego", s.F0) @ __import__("mathutils").Vector((0, .3, .6)); [setattr(reel_mat.node("C" + k), "default_value", c[i]) for i, k in enumerate("XYZ")]; on, of = s.radius(s.ON, n), s.radius(s.OFF, n); reel_mat.node("R_ON").default_value = on; reel_mat.node("R_OFF").default_value = of; reel_mat.node("WIDTH").default_value = max(.12, .05*max(on if of <= 0 else of, 0)); reel_mat.node("ROUGH").default_value = min(8, max(.25, .10*max(on if of <= 0 else of, 0)))
    clay = True
    def look(s, n):                                                 # exposure (stops against the film), share of the film's cabin look
        c = 1 - ss(44, 70, n); w = ss(108, 150, n)*(1 - ss(176, 200, n)); g = -.38*float(ss(54, 60, n)) if n < 60 else -.38*(1 - float(ss(60, 80, n)))          # the lens leaves the tinted glass between picture 59 and 60: the iris meets the light half way
        return dict(ev=-.55*(1 - c) - .30*w + g, film=float(c), filmframe=s.film(n))
class Try(Shot):
    """angle tests: VIEWS = (reference, film frame, position, point looked at, lens mm, f-stop); picture n shows view n"""
    VIEWS = []; n = 60; shutter = .4; outside = True
    def film(s, n): return s.VIEWS[int(round(n)) - 1][1]
    def speed(s, n): return 1.0
    def pose(s, n, f): v = s.VIEWS[int(round(n)) - 1]; return car("lead" if v[0].startswith("lead") else "ego", f, not v[0].endswith("b")) @ aim(v[2], v[3])
    def glass(s, n): v = s.VIEWS[int(round(n)) - 1]; return v[7] if len(v) > 7 else 1.25
    def lens(s, n): return v[4] if (v := s.VIEWS[int(round(n)) - 1]) else 35
    def focus(s, n): from mathutils import Vector; v = s.VIEWS[int(round(n)) - 1]; return ((Vector(v[3]) - Vector(v[2])).length, v[5])
    def look(s, n): v = s.VIEWS[int(round(n)) - 1]; return dict(ev=v[6] if len(v) > 6 else 0.0, film=0.0, filmframe=v[1])
def noise(n, seed, amp, f=9.0):                                    # small hand-held unrest, picture n at 25 fps
    r = np.random.default_rng(seed); o = np.zeros(6)
    for i in range(6): o[i] = sum(a*math.sin(2*math.pi*(fr*n/25.0) + p) for a, fr, p in zip((1, .6, .35), r.uniform(.25, 1, 3)*f, r.uniform(0, 6.28, 3)))/1.95
    return o*amp
class Path(Shot):
    """camera along keys (n, position, target, lens mm, focus distance, f-stop, exposure, glass) in the frame of a car"""
    ref = "ego"; level = False; K = []; shake = (0.0, 0.0); seed = 3; sig = 3.0
    def st(s, n):
        if not hasattr(s, "sp"): s.sp = spline([(k[0], *k[1], *k[2], *k[3:]) for k in s.K], sig=s.sig)
        return s.sp(n)
    def pose(s, n, f):
        from mathutils import Matrix, Euler
        q = s.st(n); v = noise(n, s.seed, 1.0); m = aim(q[:3], q[3:6]); return car(s.ref, f, s.level) @ Matrix.Translation([float(x)*s.shake[0] for x in v[:3]]) @ m @ Euler([math.radians(float(x)*s.shake[1]) for x in v[3:]]).to_matrix().to_4x4()
    def lens(s, n): return float(s.st(n)[6])
    def focus(s, n): q = s.st(n); return float(q[7]), float(q[8])
    def glass(s, n): return float(s.st(n)[10])
    def look(s, n): return dict(ev=float(s.st(n)[9]), film=0.0, filmframe=s.film(n))
class Hero(Shot):
    """the film's own camera, picture n = film frame n: mode clay (everything grey) or sun (daylight and sun, no lamps, no screens)"""
    n = 425; own = True; clay = False; sun = False; wire = False
    def __init__(s, **k): s.__dict__.update(k)
    def film(s, n): return float(n)
    def look(s, n): return dict(ev=.30 if s.clay else 0.0, film=1.0, filmframe=n)
    def begin(s, sc):
        import bpy
        if s.clay: import reel_mat; [setattr(reel_mat.node(k), "default_value", v) for k, v in (("R_ON", 1e6), ("R_OFF", -1e6), ("WIDTH", 1.0), ("ROUGH", 0.0))]
        if s.wire:                                                  # every mesh of cabin, driver and Porsche as glowing lines on black, the outside left empty (the laser scan goes there)
            def lc(r, q): return r if r.collection.name == q else next((x for x in (lc(c, q) for c in r.children) if x), None)
            for q in ("WORLD", "FX"):
                x = lc(sc.view_layers[0].layer_collection, q)
                if x: x.exclude = True
            for o in bpy.data.objects:
                if o.type in ("VOLUME", "LIGHT") or o.name in ("CONTACT_SHADOW", "TYRE_TRACKS"): o.animation_data_clear(); o.hide_render = True
            sc.render.film_transparent = True; wn = sc.world.node_tree; wn.animation_data_clear(); sc.world.animation_data_clear()
            for b in [q for q in wn.nodes if q.type == "BACKGROUND"]: [wn.links.remove(l) for l in list(b.inputs["Strength"].links)]; b.inputs["Strength"].default_value = 0
            def mat(nm, col, k):
                m = bpy.data.materials.new(nm); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); N, L = t.nodes.new, t.links.new; w = N("ShaderNodeWireframe"); w.use_pixel_size = True; w.inputs[0].default_value = 1.0; fw = N("ShaderNodeLayerWeight"); fw.inputs["Blend"].default_value = .35; r = N("ShaderNodeMapRange"); L(fw.outputs["Facing"], r.inputs[0]); r.inputs[3].default_value = .45; r.inputs[4].default_value = 1.5; x = N("ShaderNodeMath"); x.operation = "MULTIPLY_ADD"; L(w.outputs[0], x.inputs[0]); x.inputs[1].default_value = k; x.inputs[2].default_value = k*.004; y = N("ShaderNodeMath"); y.operation = "MULTIPLY"; L(x.outputs[0], y.inputs[0]); L(r.outputs[0], y.inputs[1]); e = N("ShaderNodeEmission"); e.inputs[0].default_value = (*col, 1); L(y.outputs[0], e.inputs[1]); o = N("ShaderNodeOutputMaterial"); L(e.outputs[0], o.inputs[0]); m.cycles.emission_sampling = "NONE"; return m
            MM = dict(COCKPIT=mat("W_CAR", (.72, .87, 1.0), .24), DRIVER=mat("W_MAN", (1.0, .30, .05), .34), LEAD=mat("W_LEAD", (.80, .90, 1.0), .5)); CL = ("glass", "splat", "clear", "dust_film", "tearoff", "visor", "cabinsun", "fibre", "void", "mud", "veil", "drop", "refl", "haze", "dirt", "bug", "splash", "rain", "water", "streak"); k = 0
            for q, m in MM.items():
                for o in [x for x in bpy.data.collections[q].all_objects if x]:
                    if o.type not in ("MESH", "CURVE") or not o.material_slots: continue
                    if all(any(c in (z.material.name.lower() if z.material else "") for c in CL) for z in o.material_slots) and "mirror" not in o.name.lower(): o.hide_render = True; k += 1; continue
                    for z in o.material_slots: z.material = m
            sc.cycles.max_bounces = 0; print("REEL wireframe, clear parts hidden", k)
        if s.sun:
            k = 0
            for o in bpy.data.objects:
                if o.type == "LIGHT" and not o.name.startswith(("SUN", "KEYSUN", "CABINSUN")): o.animation_data_clear(); o.hide_render = True; k += 1
            for m in bpy.data.materials:
                if m.use_nodes and m.name.startswith(("ck_scr", "ck_legend", "ck_led", "ck_lamp")):
                    for q in m.node_tree.nodes:
                        if q.type == "EMISSION": [m.node_tree.links.remove(l) for l in list(q.inputs["Strength"].links)]; q.inputs["Strength"].default_value = 0
                        elif q.type == "BSDF_PRINCIPLED": [m.node_tree.links.remove(l) for l in list(q.inputs["Emission Strength"].links)]; q.inputs["Emission Strength"].default_value = 0
            print("REEL sun only, lamps off", k)
class S6(Path):
    """gear change in slow motion: from the dash side, the driver behind the hand; round to the rev counter, focus runs to the new gear"""
    n = 96; lag = 4; shutter = .6; shake = (.0006, .05)
    def film(s, n): return 175.68 + (n - 49)/7.0
    K = [(1, (.040, .640, .738), (-.219, .474, .752), 40, .300, 2.8, .75, 1.25), (30, (.018, .600, .764), (-.219, .486, .754), 39, .272, 2.8, .85, 1.25), (49, (.000, .556, .790), (-.220, .500, .757), 38, .246, 2.8, 1.0, 1.25), (64, (-.018, .500, .824), (-.224, .522, .762), 35, .236, 2.8, 1.2, 1.25), (80, (-.040, .440, .856), (-.246, .575, .764), 34, .352, 2.8, 1.45, 1.25), (96, (-.056, .398, .872), (-.262, .625, .762), 35, .405, 2.8, 1.5, 1.25)]
    def look(s, n): return dict(Path.look(s, n), glove=.85)
    def focus(s, n):                                                # measured: finger tips and paddle, then the big digit on the display
        a = float(np.interp(n, (1, 20, 36, 49, 58, 74), (.243, .236, .212, .200, .191, .186))); b = float(np.interp(n, (57, 72, 80, 96), (.475, .455, .445, .437))); u = float(ss(57, 73, n)); return a*(b/a)**u, 7.1*(1 - u) + 5.6*u
class S7(Path):
    """the Porsche at 250 km/h: beside its rear wheel, then back and round behind it"""
    def sunvol(s, n): return .13 + .30*float(ss(56, 80, n))
    n = 84; outside = True; mist = "soft"; spray = 1.7; vol = 2; ref = "lead"; level = True; shutter = .5; shake = (.006, .16); seed = 8
    def film(s, n): return 200.0 + n - 1
    K = [(1, (-1.62, -2.05, .36), (-.86, -1.10, .37), 28, 1.15, 4.0, -.9, 1.25), (26, (-1.88, -2.70, .40), (-.66, -1.22, .44), 29, 1.85, 4.0, -.95, 1.25), (54, (-1.80, -4.05, .55), (-.22, -1.35, .62), 29, 3.0, 4.0, -1.25, 1.25), (84, (-.72, -5.10, .84), (.05, -1.3, .80), 29, 3.7, 4.0, -.95, 1.25)]
class S9(Path):
    """both race cars from the front at half speed: the Porsche slides back out of the grass and passes the lens, our car fills the picture"""
    n = 60; outside = True; level = True; stable = True; mist = "soft"; pre = ("NET",); spray = 2.0; dust = .70; hide = ("fence_posts",); vol = 3; shutter = .5; shake = (.012, .22); seed = 5
    def film(s, n): return 286.0 + (n - 1)/2.0
    K = [(1, (-2.75, 17.4, 2.38), (1.15, 9.2, 1.42), 38, 7.2, 4.0, -.65, .5), (20, (-2.45, 13.2, 1.86), (.70, 6.9, 1.28), 34, 4.9, 4.0, -.6, .5), (38, (-2.55, 9.2, 1.32), (.10, 3.1, .78), 31, 6.8, 4.0, -.8, .5), (60, (-2.25, 5.0, .74), (.12, .95, .60), 32, 3.4, 4.0, -1.05, .5)]
class S9M(Path):
    """not in the reel: mud on our windscreen, seen from the bonnet, the driver behind it; half speed"""
    n = 60; outside = True; vol = 3; hide = ("FX_0", "FX_1", "FX_2", "FX_3", "FX_4"); shutter = .5; shake = (.004, .14); seed = 5          # the clods in the air made one picture four times slower and are only streaks here
    def film(s, n): return 284.0 + (n - 1)/2.0
    K = [(1, (-.150, 1.84, 1.090), (-.300, .40, .900), 45, .84, 2.8, -.50, .05), (24, (-.185, 1.79, 1.082), (-.312, .36, .894), 47, .80, 2.8, -.52, .05), (44, (-.215, 1.74, 1.076), (-.325, .32, .888), 49, 1.50, 2.8, -.55, .05), (60, (-.235, 1.70, 1.072), (-.332, .30, .886), 50, 1.47, 2.8, -.55, .05)]
class S10(Path):
    """four details of 18 pictures"""
    n = 72; shutter = .5; shake = (.0009, .05); seed = 11
    CUT = [(55, ((.115, .165, .705), (.092, .185, .700)), ((.004, .398, .545), (-.004, .402, .545)), 32, .285, 2.8, 2.35), (236, ((.075, .285, .895), (.055, .305, .905)), ((.012, .575, .900), (.012, .575, .902)), 36, .288, 2.8, .15), (290, ((.285, .335, .925), (.300, .350, .935)), ((.396, .588, .884), (.398, .588, .886)), 36, .272, 2.8, .35), (49, ((.150, .440, .705), (.185, .430, .700)), ((.300, .705, .640), (.318, .700, .640)), 32, .305, 2.8, 2.6)]
    def part(s, n): i = int(min(3, max(0, (n - 1 + 1e-6)//18))); return s.CUT[i], min(max((n - 1 - 18*i)/17.0, -.05), 1.05)
    def film(s, n): c, u = s.part(n); i = int(min(3, max(0, (n - 1 + 1e-6)//18))); return c[0] + (n - 1 - 18*i)
    def speed(s, n): return 1.0
    def st(s, n): c, u = s.part(round(n) if abs(n - round(n)) < .3 else n); l = lambda p: [p[0][i] + (p[1][i] - p[0][i])*u for i in range(3)]; return np.array(l(c[1]) + l(c[2]) + [c[3], c[4], c[5], c[6], 1.25])
class S23X(S23): bare = ("CK_GLASS",)                               # pictures 55 to 59 once more without the pane: the lens glides through it
class S23In(S23): outside = False; clay = False; pre = (); spray = dust = 1.0                     # the first 60 pictures once more in the film's own scene and light, so that the cut from the film is invisible
SHOTS = dict(S23=S23(), S23IN=S23In(), S23X=S23X(), S6=S6(), S7=S7(), S9=S9(), S9M=S9M(), S10=S10(), CLAY=Hero(clay=True), SUN=Hero(sun=True), WIRE=Hero(wire=True), TRY=Try())
try: SHOTS["TRY"].VIEWS = [tuple(tuple(x) if isinstance(x, list) else x for x in v) for v in __import__("json").load(open(next(q for q in ("/app/try.json", os.path.join(os.path.dirname(os.path.abspath(__file__)), "try.json")) if os.path.exists(q))))]
except Exception: pass
# ---------- Blender side
S = None; CAM = None
def setup(sc, name, w=1920):
    import bpy
    global S, CAM
    S = SHOTS[name]
    if getattr(S, "own", False):                                  # film camera, lens, shutter and rolling shutter stay
        if S.clay: import reel_mat; reel_mat.install(edge=0.0)
        S.begin(sc); print("REEL", name, "film camera"); return
    d = bpy.data.cameras.new("REEL"); CAM = bpy.data.objects.new("REEL", d); sc.collection.objects.link(CAM); CAM.rotation_mode = "QUATERNION"; sc.camera = CAM; d.sensor_fit = "HORIZONTAL"; d.sensor_width = 36; d.clip_start = .008; d.clip_end = 40000; d.dof.aperture_blades = 10
    if S.pano: d.type = "PANO"; d.panorama_type = "FISHEYE_LENS_POLYNOMIAL"; d.fisheye_fov = math.radians(200); d.fisheye_polynomial_k0 = 0
    if S.outside: import reel_world; print("REEL outside light", reel_world.install())          # all of the sun, soft mirror of it in the wet road, wide mist
    so = bpy.data.objects.get("SUN")
    if so and S.gloss < 1: o2 = so.copy(); o2.data = so.data.copy(); o2.name = "SUN_REEL_G"; sc.collection.objects.link(o2); so.visible_glossy = False; o2.visible_diffuse = False; o2.data.energy = so.data.energy*S.gloss
    for q in S.hide:
        if q in bpy.data.objects: bpy.data.objects[q].hide_render = True
    if S.mist:                                                      # mist averaged over the way it travels during the exposure (scripts/reel_spray_soft.py); raw it had a new shape in every picture
        for o in bpy.data.objects:
            if o.type == "VOLUME" and "spray_reel" in o.data.filepath: o.data.filepath = o.data.filepath.replace("spray_reel", "spray_" + S.mist); print("REEL mist", o.name, o.data.filepath)
    if S.pre:                                                       # the window net hangs outside the pane, which only a camera outside can see
        for o in bpy.data.objects:
            if o.name.startswith(S.pre): o.hide_render = True
    if S.spray != 1: bpy.data.materials["SPRAY"].node_tree.nodes["Principled Volume"].inputs["Density"].default_value *= S.spray
    if S.dust != 1:
        for e in bpy.data.materials["FX_DUST"].node_tree.nodes["Color Ramp"].color_ramp.elements: c = e.color; e.color = (c[0]*S.dust, c[1]*S.dust*.97, c[2]*S.dust*.93, 1)
    for q in S.bare:                                                # whole collections taken out
        for o in list(bpy.data.collections[q].all_objects): o.hide_render = True
    if S.lag:                                                       # the rev counter follows a little later, so that the new gear appears while the camera looks at it
        k = 0
        for m in bpy.data.materials:
            for q in (m.node_tree.nodes if m.node_tree else []):
                if q.type == "TEX_IMAGE" and q.image and q.image.source == "SEQUENCE" and "clusterg" in q.image.filepath: q.image_user.frame_offset -= S.lag; k += 1
        print("REEL display lags", S.lag, "film frames in", k, "textures")
    if S.sunvol:                                                    # sun between the trees made the spray flash like a strobe: its share in mist and dust is set per picture
        so = bpy.data.objects["SUN"]
        for o in bpy.data.objects:
            if o.type == "LIGHT" and o.data.type == "SUN": o.visible_volume_scatter = False
        v = so.copy(); v.data = so.data.copy(); v.name = "SUN_VOL"; sc.collection.objects.link(v); v.visible_volume_scatter = True; v.visible_diffuse = v.visible_glossy = v.visible_transmission = False; v.data.use_shadow = False; v["E0"] = so.data.energy          # no tree shadows on the mist: they made it flash from picture to picture
    for g in bpy.data.node_groups:                                  # which clods are in the air was decided by the rounded frame number: halfway between two film frames the list changed inside the shutter and every clod was blurred towards another one, up to 47 m away
        if g.name.startswith("FX_GN_") and "REEL_ALIVE" not in g.nodes:
            r = next((q for q in g.nodes if q.type == "MATH" and q.operation == "ROUND"), None)
            if r is None: continue
            v = g.nodes.new("ShaderNodeValue"); v.name = "REEL_ALIVE"
            for l in list(r.outputs[0].links): g.links.new(v.outputs[0], l.to_socket)
            if S.stable:                                            # the same clod keeps its shape from picture to picture
                w = next(q for q in g.nodes if q.bl_idname == "FunctionNodeRandomValue"); a = g.nodes.new("GeometryNodeInputNamedAttribute"); a.data_type = "FLOAT"; a.inputs["Name"].default_value = "size"; m = g.nodes.new("ShaderNodeMath"); m.operation = "MULTIPLY"; m.inputs[1].default_value = 1e6; g.links.new(a.outputs["Attribute"], m.inputs[0]); g.links.new(m.outputs[0], next(q for q in w.inputs if q.name == "ID" and q.enabled))
    if S.vol: sc.cycles.volume_biased = True; sc.cycles.volume_step_rate = S.vol; sc.cycles.volume_max_steps = 256; print("REEL volume in even steps, rate", S.vol)          # a camera inside the dust cloud took five minutes per small picture with the exact method
    sc.cycles.rolling_shutter_type = "NONE"; sc.render.motion_blur_position = "CENTER"; sc.render.use_motion_blur = True
    if getattr(S, "clay", False): import reel_mat; reel_mat.install(); print("REEL clay ready")
    for vl in sc.view_layers:
        for g in list(vl.lightgroups): vl.lightgroups.remove(g) if hasattr(vl.lightgroups, "remove") else None
    print("REEL", name, S.n, "pictures")
def frame(sc, n):
    from mathutils import Quaternion
    if getattr(S, "own", False): sc.frame_set(int(n)); return
    S.before(sc, n); f = S.film(n)
    for g in __import__("bpy").data.node_groups:
        if "REEL_ALIVE" in g.nodes: g.nodes["REEL_ALIVE"].outputs[0].default_value = math.floor(f + .5)
    if hasattr(S, "spray_at"): __import__("bpy").data.materials["SPRAY"].node_tree.nodes["Principled Volume"].inputs["Density"].default_value = .032*S.spray_at(n)
    v = __import__("bpy").data.objects.get("SUN_VOL")
    if v: v.data.energy = v["E0"]*S.sunvol(n)
    s = max(S.shutter*abs(S.speed(n)), S.eps); d = CAM.data; CAM.animation_data_clear(); old = None; V = []
    for t, dn in ((f - s/2, -S.shutter/2), (f, 0.0), (f + s/2, S.shutter/2)):
        m = S.pose(n + dn, t); q = m.to_quaternion()
        if old and q.dot(old) < 0: q.negate()
        old = q; V.append([*m.translation, *q])
    for i in range(7):                                              # the path during the shutter as a formula of the time, not as keys: Blender merges keys closer than .01 frame, and a camera moving through frozen time then has no blur
        p0, p1, p2 = (v[i] for v in V); dr = CAM.driver_add("location" if i < 3 else "rotation_quaternion", i if i < 3 else i - 3).driver; dr.type = "SCRIPTED"; u = f"((frame-{f!r})*{2/s!r})"; dr.expression = f"{p1!r}+{u}*{(p2 - p0)/2!r}+{u}*{u}*{(p2 + p0)/2 - p1!r}"; assert len(dr.expression) < 250, len(dr.expression)
    sc.render.motion_blur_shutter = s
    if S.pano: d.lens = S.mm(n)                                     # depth of field of a panoramic camera is made from this focal length: 10 mm in the film's camera
    if S.pano: k = S.poly(n); d.fisheye_polynomial_k1, d.fisheye_polynomial_k2, d.fisheye_polynomial_k3, d.fisheye_polynomial_k4 = (-float(v) for v in k)
    else: d.lens = S.lens(n)
    import bpy
    g = bpy.data.materials.get("ck_glass_wind"); w = next((q for q in g.node_tree.nodes if "WIND_REFL" in (q.name, q.label)), None) if g else None
    if w: w.outputs[0].default_value = S.glass(n)
    fo = S.focus(n); d.dof.use_dof = fo is not None
    if fo: d.dof.focus_distance, d.dof.aperture_fstop = fo
    sc.frame_set(int(math.floor(f + 1e-9)), subframe=max(0.0, f - math.floor(f + 1e-9)))
def look(name, n): return SHOTS[name].look(n) if hasattr(SHOTS[name], "look") else dict(ev=0.0, film=0.0, filmframe=SHOTS[name].film(n))
