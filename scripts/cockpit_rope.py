"""Hanging leads of the cockpit as elastic rods, solved in the car's own accelerating frame. numpy only, except bake() and sdf().
Rod: inextensible, bending stiffness EI, mass per metre rho, air and internal damping. Loads: gravity, ax/ay/az and the roll, pitch and yaw accelerations of anim.npz (200 Hz),
road buzz that grows with speed, kerb strikes. Contact: signed distance field of the real cabin meshes, with friction. Step 1/2000 s: bending is implicit, length is projected."""
import csv, hashlib, json, math, os
import numpy as np
G9 = 9.81
def forcing(path, kerbs=(), dt=.0005, lead=2.5, seed=11):
    """-> time axis (starts lead seconds early to let the cable settle), linear pseudo-acceleration (n,3) and angular acceleration/rate in the car frame x right, y forward, z up"""
    A = np.load(os.path.join(os.path.dirname(os.path.abspath(path)), "anim.npz")); t = A["t"]; T = np.arange(t[0] - lead, t[-1] + .04, dt); g = lambda k: np.interp(T, t, A[k]); r = np.random.default_rng(seed); n = len(T); F = np.fft.rfftfreq(n, dt)
    def noise(lo, hi): S = np.fft.rfft(r.standard_normal(n)); S[(F < lo) | (F > hi)] = 0; q = np.fft.irfft(S, n); return q / q.std()
    def d1(x): return np.gradient(x, t)
    pitch, roll, yaw = A["ego_grade"] - A["ego_pitch"], A["ego_bank"] + A["ego_roll"], np.unwrap(A["ego_yaw"]); w = np.stack([np.interp(T, t, d1(q)) for q in (pitch, roll, yaw)], 1); al = np.stack([np.interp(T, t, d1(d1(q))) for q in (pitch, roll, yaw)], 1); ramp = np.clip((T - t[0] + lead) / (lead * .5), 0, 1)[:, None]
    sp = g("ego_v") / (220 / 3.6); buzz = np.stack([noise(6, 45) for _ in range(3)], 1) * np.array((1.4, 1.2, 2.2)) * sp[:, None]
    for a, b in kerbs:
        env = np.where(T < a, 0, np.where(T < b, 1 - np.exp(-np.clip(T - a, 0, 9) / .012), np.exp(-np.clip(T - b, 0, 9) / .08))); buzz += np.stack([noise(12, 70) for _ in range(3)], 1) * np.array((7, 5, 13.0)) * env[:, None]
        for c, k in ((a, 1.0), (b, -.8)): m = (T >= c) & (T < c + .025); buzz[m, 2] -= 38 * k * np.sin(np.pi * (T[m] - c) / .025)
    acc = np.stack([g("ego_ay"), -g("ego_ax"), -(1 + g("ego_az"))], 1) * G9        # ay + is towards the left, so the load on the cable points right; ax + pushes it back; gravity plus vertical g pulls it down
    return T, (acc * ramp + np.array((0, 0, -G9)) * (1 - ramp)) + buzz * ramp, al * ramp, w * ramp
def solve(P0, L, spec, F, field=None, out_t=None, anchors=None, iters=14):
    """P0 (n,3) start shape; L total length; spec: EI, rho, r, k0/k1 = clamped nodes at the ends; anchors(t) -> displacement (k0,3) of the first nodes. returns (len(out_t), n, 3)"""
    T, acc, al, w = F; dt = T[1] - T[0]; n = len(P0); l = L / (n - 1); EI, rho, rad = spec["EI"], spec["rho"], spec["r"]; k0, k1 = spec.get("k0", 2), spec.get("k1", 2); fr = np.arange(k0, n - k1)
    D = np.zeros((n - 2, n)); i = np.arange(n - 2); D[i, i], D[i, i + 1], D[i, i + 2] = 1, -2, 1; K = EI / l ** 3 * D.T @ D / (rho * l); eta = spec.get("eta", .0022)      # stiffness and strain-rate damping per unit nodal mass
    Aff = np.eye(len(fr)) + (dt * dt + eta * dt) * K[np.ix_(fr, fr)]; Ai = np.linalg.inv(Aff); fx = np.r_[np.arange(k0), np.arange(n - k1, n)]; Kfx = K[np.ix_(fr, fx)]; Kff = K[np.ix_(fr, fr)]
    X = P0.copy(); base = P0.copy(); V = np.zeros_like(X); out = np.empty((len(out_t), n, 3)); oi = 0; im = np.ones(n); im[fx] = 0; c_air = spec.get("air", 1.1); ev, od = np.arange(0, n - 1, 2), np.arange(1, n - 1, 2); W2 = {id(e): (im[e], im[e + 1], np.maximum(im[e] + im[e + 1], 1e-9)) for e in (ev, od)}; mu = spec.get("mu", .35)
    if field: g0, h, S, Gd = field["o"], field["h"], field["s"], field["g"]; sh = np.array(S.shape) - 2
    for k in range(len(T)):
        while oi < len(out_t) and T[k] >= out_t[oi] - 1e-9: out[oi] = X; oi += 1
        if oi >= len(out_t): break
        if anchors is not None:
            X[:k0] = base[:k0] + anchors[k][:k0]
            if anchors.shape[1] > k0: X[n - k1:] = base[n - k1:] + anchors[k][k0:]
        a = acc[k] - np.cross(al[k], X) - np.cross(w[k], np.cross(w[k], X)); old = X.copy(); pred = X + dt * V * (1 - c_air * dt) + dt * dt * a
        rhs = pred[fr] + eta * dt * Kff @ old[fr] - dt * dt * Kfx @ X[fx]; X[fr] = Ai @ rhs
        for _ in range(iters):
            for e in (ev, od):
                d = X[e + 1] - X[e]; q = np.sqrt((d * d).sum(1)); wa, wb, ws = W2[id(e)]; c = ((q - l) / (q * ws))[:, None] * d; X[e] += c * wa[:, None]; X[e + 1] -= c * wb[:, None]
        if field:
            u = (X[fr] - g0) / h; j = np.clip(u.astype(int), 0, sh); f = np.clip(u - j, 0, 1); s = 0; gr = 0
            for cx in (0, 1):
                for cy in (0, 1):
                    for cz in (0, 1): wt = (f[:, 0] if cx else 1 - f[:, 0]) * (f[:, 1] if cy else 1 - f[:, 1]) * (f[:, 2] if cz else 1 - f[:, 2]); ii = (j[:, 0] + cx, j[:, 1] + cy, j[:, 2] + cz); s = s + wt * S[ii]; gr = gr + wt[:, None] * Gd[ii]
            hit = s < rad
            if hit.any():
                gn = gr[hit] / np.maximum(np.linalg.norm(gr[hit], axis=1, keepdims=True), 1e-9); id_ = fr[hit]; X[id_] += gn * (rad - s[hit])[:, None]; mv = X[id_] - old[id_]; tn = mv - gn * (mv * gn).sum(1, keepdims=True); X[id_] -= tn * mu
        V = (X - old) / dt; sp_ = np.sqrt((V * V).sum(1)); m = sp_ > 12
        if m.any(): V[m] *= (12 / sp_[m])[:, None]
    out[oi:] = X; return out
def frames(X, n0):
    """parallel-transported normals along every sampled centre line; n0 = normal at the start -> N, B (s, n, 3)"""
    d = np.gradient(X, axis=1); d /= np.maximum(np.linalg.norm(d, axis=2, keepdims=True), 1e-12); N = np.empty_like(X); q = n0 - d[:, 0] * (d[:, 0] @ n0)[:, None]; N[:, 0] = q / np.linalg.norm(q, axis=1, keepdims=True)
    for i in range(1, X.shape[1]): q = N[:, i - 1] - d[:, i] * (N[:, i - 1] * d[:, i]).sum(1, keepdims=True); N[:, i] = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
    return N, np.cross(d, N)
def tube(X, r, sides, n0, coil=None):
    """centre lines (s, n, 3) -> ring vertices (s, n * sides, 3), ring by ring"""
    N, B = frames(X, n0); a = np.arange(sides) * 2 * math.pi / sides; r = np.broadcast_to(np.asarray(r, float), (X.shape[1],))[None, :, None, None]; return (X[:, :, None, :] + r * (np.cos(a)[None, None, :, None] * N[:, :, None, :] + np.sin(a)[None, None, :, None] * B[:, :, None, :])).reshape(len(X), -1, 3)
def upsample(X, m):
    """Catmull-Rom between solver nodes: m rings per segment"""
    n = X.shape[1]; q = np.arange((n - 1) * m + 1) / m; i = np.minimum(q.astype(int), n - 2); f = (q - i)[None, :, None]; p = lambda k: X[:, np.clip(i + k, 0, n - 1)]; a, b, c, d = p(-1), p(0), p(1), p(2); return .5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f ** 2 + (3 * b - a - 3 * c + d) * f ** 3)
# ------------------------------------------------------------------ Blender side
def _rel(o):
    """matrix of an object in the space of EGO_ROOT, through any pivots"""
    m = o.matrix_local.copy(); p = o.parent
    while p and p.name != "EGO_ROOT": m = p.matrix_local @ m; p = p.parent
    return m
def sdf(objs, lo, hi, h=.004):
    """signed distance to the surfaces of objs on a grid (positive on the side their normals face); positions in the space of the objects' parent"""
    import bpy; from mathutils import Vector; from mathutils.bvhtree import BVHTree
    vs, ps = [], []
    for o in objs: k = len(vs); m = _rel(o); vs += [m @ v.co for v in o.data.vertices]; ps += [[k + i for i in p.vertices] for p in o.data.polygons]
    t = BVHTree.FromPolygons(vs, ps); n = [int(math.ceil((b - a) / h)) + 1 for a, b in zip(lo, hi)]; S = np.full(n, .05, np.float32)
    for i in range(n[0]):
        for j in range(n[1]):
            for k in range(n[2]):
                p = Vector((lo[0] + i * h, lo[1] + j * h, lo[2] + k * h)); l, nn, _, d = t.find_nearest(p, .05)
                if l: S[i, j, k] = d if (p - l).dot(nn) >= 0 or d > .018 else -d
    return dict(o=np.array(lo, float), h=h, s=S, g=np.stack(np.gradient(S, h), 3).astype(np.float32))
def bake(path, fps=25.0, start=1, sub=2, kerbs=(), force=False):
    """solve every object that carries a "rope" property and key it: one absolute shape key per sample, played back by eval_time (motion blur sees it)"""
    import bpy
    todo = [o for o in bpy.data.objects if o.type == "MESH" and "rope" in o]
    if not todo: return
    raw = open(os.path.join(os.path.dirname(os.path.abspath(path)), "anim.npz"), "rb").read(); T = [float(r["t"]) for r in csv.DictReader(open(path))]; ft = T[0] + np.arange(int(round((T[-1] - T[0]) * fps)) * sub + 1) / fps / sub; F = None; wip = os.path.expanduser("~/ring/cockpit_wip"); os.makedirs(wip, exist_ok=True)
    for o in todo:
        q = json.loads(o["rope"]); P0 = np.array(q["nodes"], float); key = hashlib.sha1(raw + json.dumps(q, sort_keys=True).encode() + repr((kerbs, sub, fps, "v5")).encode()).hexdigest()[:16]; f = f"{wip}/rope_{o.name}_{key}.npy"
        if os.path.exists(f) and not force: X = np.load(f)
        else:
            if F is None: F = forcing(path, kerbs)
            fld = None
            if q.get("collide"): cs = [c for c in bpy.data.objects if c.type == "MESH" and c.name.startswith(tuple(q["collide"])) and "rope" not in c]; pad = .05; mn, mx = P0.min(0) - pad - .04, P0.max(0) + pad + .04; fld = sdf(cs, mn, mx)
            an = None
            if q.get("pivot"):      # the first nodes ride on a shaking mount
                import cockpit_anim; ff, piv, _, _ = cockpit_anim.motion(path, 8, fps, kerbs=kerbs); R = piv[q["pivot"]]; tt = T[0] + ff / fps; r0 = P0[:q["spec"].get("k0", 2)]; r0 = (np.concatenate([r0, P0[-q["spec"].get("k1", 2):]]) if q.get("both_ends") else r0) - np.array(q["pivot_at"]); R = np.stack([np.interp(F[0], tt, R[:, i]) for i in range(3)], 1); an = np.cross(R[:, None, :], r0[None])
            X = solve(P0, q["length"], q["spec"], F, fld, ft, an).astype(np.float32); np.save(f, X)
        V = tube(upsample(X.astype(float), q["m"]), q.get("radii") or q["spec"]["r"], q["sides"], np.array(q["n0"])); me = o.data; nv = len(me.vertices)
        if V.shape[1] != nv: raise RuntimeError(f"rope {o.name}: {V.shape[1]} baked vertices for a mesh of {nv}")
        org = np.array(o.matrix_local.translation); V = (V - org).astype(np.float32)
        if me.shape_keys: o.shape_key_clear()
        for i in range(len(V)): k = o.shape_key_add(name=f"s{i:04d}", from_mix=False); k.interpolation = "KEY_LINEAR"; k.points.foreach_set("co", V[i].ravel())
        sk = me.shape_keys; sk.use_relative = False; import cockpit_anim; fr = start + (ft - T[0]) * fps; cockpit_anim._curve(sk, "eval_time", 0, fr, np.array([sk.key_blocks[i].frame for i in range(len(V))])); mv = np.linalg.norm(X - X[:1], axis=2).max(1); print("rope", o.name, "samples", len(V), "largest swing mm %.0f" % (1000 * mv.max()), "at t %.2f" % ft[mv.argmax()], "| fastest node m/s %.2f" % (np.linalg.norm(np.diff(X, axis=0), axis=2).max() * fps * sub))
