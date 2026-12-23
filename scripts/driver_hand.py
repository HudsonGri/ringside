"""The hands: gloves made from a real 3D scan of a hand closed round a handle (out/hands.blend -> driver_handexport.py -> driver/hands.npz), rigid with the rim up to the wrist, rigid with the forearm behind it.
Source frame = STEER_PIVOT (x right, y forward down the column, z up the rim). Everything here works in the wheel frame: x right, y up the rim, z towards the driver."""
import os
import numpy as np
from driver_rig import rot

SA = np.array([0, -0.964, 0.265]) / np.linalg.norm([0, -0.964, 0.265])
C = np.array([-0.3602, 0.4774, 0.7133])                       # rim centre, car frame
M = np.stack([[1.0, 0, 0], np.cross(SA, [1.0, 0, 0]), SA], 1)
ANG = np.radians(6.0)                                         # the fist sits 6 degrees above 3 / 9 o'clock
TILT = np.radians(8.0)                                        # and is rolled a little on the rim, forearm end down
TURN = ([-31, -20, -10, 0, 10, 23], [3, -8, -19, -29, -33, -35])      # right hand, degrees about the rim over the steering angle: knuckles and first finger segments round towards the lens, rolling back on the rim at lock so that the wrist stays straight (left hand mirrored)
WRIST_T = 0.076                                               # wrist joint, metres from the rim along the forearm axis
MIR = np.diag([-1.0, 1, 1])
_D = {}


def pivot_to_wheel(v):
    return np.c_[v[:, 0], v[:, 2], -v[:, 1]]


def load():
    """gloves (driver/hands.npz, made by main from a real scan) in the wheel frame after the roll: per side verts, faces, forearm and finger weights; for the right side wrist point,
    frame H (x thumb, y back of the hand, z along the forearm to the fingers), cuff profile"""
    if _D:
        return _D
    d = np.load("driver/hands.npz")
    out = np.array([np.cos(ANG), np.sin(ANG), 0])
    p = out * .1555
    v, fo = pivot_to_wheel(d["R_v"].astype(float)), d["R_fore"]
    cuff = v[fo > .995]
    a = np.array([.16, -.47, .87])
    a /= np.linalg.norm(a)
    for _ in range(12):                                       # axis of the cuff by slices
        t = (cuff - p) @ a
        qs = np.linspace(np.percentile(t, 12), np.percentile(t, 88), 14)
        e1 = np.cross(a, [0, 0, 1.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(a, e1)
        cs = []
        for q in qs:
            s = cuff[np.abs(t - q) < .003]
            x, y = (s - p) @ e1, (s - p) @ e2
            cs.append(p + a * q + e1 * (x.max() + x.min()) / 2 + e2 * (y.max() + y.min()) / 2)
        cs = np.array(cs)
        vt = np.linalg.svd(cs - cs.mean(0))[2][0]
        a = vt * np.sign(vt @ a)
    c0 = cs.mean(0)
    w = c0 + a * (WRIST_T - (c0 - p) @ a)
    t = (v - w) @ a
    r = np.linalg.norm(v - w - t[:, None] * a, axis=1)
    m = fo > .995
    hem = float(t[m].max())
    qs = np.linspace(.030, hem - .004, 12)
    inner = np.array([np.percentile(r[m & (np.abs(t - q) < .0035)], 6) for q in qs])
    R = rot(out, TILT)
    roll = lambda q: (q - p) @ R.T + p
    w, a = roll(w[None])[0], R @ a
    z = -a
    y = out - z * (z @ out)
    y /= np.linalg.norm(y)
    ml = np.diag([-1.0, 1, 1])
    vl = roll(pivot_to_wheel(d["L_v"].astype(float)) @ ml) @ ml
    vr = closed(roll(v), p, out, np.zeros(len(v)) + d["R_fore"])
    vl = closed(vl @ ml, p, out, np.zeros(len(vl)) + d["L_fore"]) @ ml
    # knuckles: where the finger group begins; the fingers open about a line parallel to the rim
    kn = {}
    for s, q in (("R", v), ("L", vl)):
        g = d[s + "_finger"]
        q = roll(q) if s == "R" else q
        k = (g > .05) & (g < .6)
        kn[s] = q[k].mean(0)
    if not os.environ.get("SMOOTH_GLOVES"):                    # fingers, knuckles, creases (the versions up to v11 were baked without)
        import driver_fingers as DFI
        up = np.array([-np.sin(ANG), np.cos(ANG), 0])
        vr, cr = DFI.relief(vr, d["R_f"], fo, p, out, up, w, z)
        ql, cl = DFI.relief(vl @ ml, d["L_f"], d["L_fore"], p, out, up, w, z, seed=11)
        ql = ql @ ml
        if os.path.exists("driver/glove_fit.npz"):              # where the swollen joints would sink into rim or spoke the relief is taken back (driver_gloves.fit)
            q = np.load("driver/glove_fit.npz")
            v0 = closed(roll(v), p, out, np.zeros(len(v)) + d["R_fore"])
            vr, ql = v0 + (vr - v0) * q["R"][:, None], vl + (ql - vl) * q["L"][:, None]
        vl = ql
        _D.update(R_cut=cr, L_cut=cl)
    _D.update(R_v=vr, L_v=vl, R_f=d["R_f"], L_f=d["L_f"], R_w=fo.astype(float), L_w=d["L_fore"].astype(float), R_g=d["R_finger"].astype(float), L_g=d["L_finger"].astype(float), kn=kn,
              up=np.array([-np.sin(ANG), np.cos(ANG), 0]), p=p, w=w, H=np.stack([np.cross(y, z), y, z], 1), cuff_t=qs, cuff_r=inner, hem=hem)
    return _D


def closed(v, p, out, fore):
    """the scanned hand held a thicker bar: thumb and fingertips are drawn onto the rim, the thumb slants down along it, away from spoke and hub (right hand, wheel frame)"""
    up = np.array([-np.sin(ANG), np.cos(ANG), 0])
    G = rot(up, np.radians(np.interp(0, *TURN)))
    q = (v - p) @ G.T
    x, y, z = q @ out, q @ up, q[:, 2]
    s = lambda a, b, t: np.clip((t - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((t - a) / (b - a), 0, 1))
    th, r = np.degrees(np.arctan2(-x, z)), np.hypot(x, z)      # 0 towards the driver, 90 towards the hub, 180 behind the rim
    th = np.where(th < -115, th + 360, th)
    w = s(8, 52, th) * s(240, 200, th) * s(-12, 8, y) * (1 - fore)
    r2 = np.where(r > .0175, .0175 + (r - .0175) * (1 - .60 * w), r)
    y = y - .014 * w * s(40, 135, th)
    q = q + out * ((r2 / np.maximum(r, 1e-6) - 1) * x)[:, None] + up * (y - q @ up)[:, None]
    q[:, 2] = z * r2 / np.maximum(r, 1e-6)
    return q @ G + p


_P = {}


def path():
    """the hands (driver/wrist_path.npz): wri_R/L (frames, 3) wrist joint without the shake, H_R/L hand frame, fore_R/L wished direction wrist -> elbow, all in the car;
    cuff_t, cuff_r (m,) or (m, 36), hem = inside of the gauntlet. None = the hands of driver/hands.npz"""
    if "p" not in _P:
        f = "driver/wrist_path.npz"
        _P["p"] = {k: np.asarray(v, float) for k, v in np.load(f).items()} if os.path.exists(f) else None
    return _P["p"]


def near(p, steer, width=1.0):
    """rows of the path at about this steering angle, as weights"""
    w = np.exp(-.5 * ((p["steer"] - np.clip(steer, p["steer"].min(), p["steer"].max())) / width) ** 2) + 1e-12
    return w / w.sum()


def upright(H):
    """nearest rotation"""
    u, _, vt = np.linalg.svd(H)
    return u @ vt


def cuff():
    """inside of the gauntlet: function radius(distance behind the wrist, angle about the forearm axis or None), hem"""
    p, d = path(), load()
    if p is None or "cuff_t" not in p:
        return (lambda t, ph=None: np.interp(t, d["cuff_t"], d["cuff_r"]) + (squeeze(t, ph, d["hem"]) if ph is not None else 0)), d["hem"]
    ct, cr = p["cuff_t"], p["cuff_r"] if p["cuff_r"].ndim == 2 else np.repeat(p["cuff_r"][:, None], 36, 1)

    def radius(t, ph=None):
        i = np.interp(t, ct, np.arange(len(ct)))
        a = np.minimum(i.astype(int), len(ct) - 2)
        f = i - a
        if ph is None:
            m = cr.min(1)
            return m[a] * (1 - f) + m[a + 1] * f
        q = (np.degrees(ph) % 360) / (360 / cr.shape[1])
        j = q.astype(int) % cr.shape[1]
        k, g = (j + 1) % cr.shape[1], q - np.floor(q)
        return (cr[a, j] * (1 - g) + cr[a, k] * g) * (1 - f) + (cr[a + 1, j] * (1 - g) + cr[a + 1, k] * g) * f
    return radius, float(p["hem"])


def wrists(steer):
    """-> wrist points and hand frames (car) for both sides at this steering angle"""
    p = path()
    if p is not None:                                          # still postures: the frames of the path with about this steering angle
        w = near(p, steer)
        return {s: w @ p["wri_" + s] for s in "RL"}, {s: upright(np.tensordot(w, p["H_" + s], 1)) for s in "RL"}
    d = load()
    Rs = rot(M[:, 2], np.radians(steer))
    wr, H = {}, {}
    for s, m in (("R", np.eye(3)), ("L", MIR)):
        G, p = turn(s, steer)
        wr[s], H[s] = Rs @ (M @ (p + G @ (m @ d["w"] - p))) + C, Rs @ M @ G @ (m @ d["H"] @ m)
    return wr, H


def turn(s, steer):
    """how far the closed hand has rolled about the rim: rotation and a point of its axis (wheel frame)"""
    d = load()
    G = rot(d["up"], np.radians(np.interp(steer if s == "R" else -steer, *TURN)))
    return (G, d["p"]) if s == "R" else (MIR @ G @ MIR, MIR @ d["p"])


def squeeze(t, ph, hem):
    """the last 25 mm of the cuff settle onto the sleeve: radial change in metres (negative = closer), with soft contact folds"""
    b = np.clip((t - (hem - .026)) / .026, 0, 1)
    return -(b * b * (3 - 2 * b)) * (.0013 + .0009 * np.sin(3 * ph + .8) + .0005 * np.sin(7 * ph + 2.1))


OPEN, PULL = np.radians(16.0), np.radians(6.5)                 # fingers off the rim onto the paddle, and the 8 mm of paddle travel


def fists(steer, elbow, fingers=None):
    """gloves for this frame, car frame: dict side -> verts. fingers: dict side -> (on the paddle 0..1, pull 0..1)"""
    from driver_rig import align
    from scipy.spatial.transform import Rotation as Ro
    d = load()
    wr, wR = wrists(steer)
    Rs = rot(M[:, 2], np.radians(steer))
    out = {}
    for s, sg in (("R", 1), ("L", -1)):
        G, p = turn(s, steer)
        q, kn = p + (d[s + "_v"] - p) @ G.T, p + G @ (d["kn"][s] - p)
        if fingers and fingers.get(s) is not None and fingers[s][0] > 0:
            on, pl = fingers[s]
            th = -(OPEN * on - PULL * pl * on) * sg
            u = d["up"] * [sg, 1, 1]
            r = q - kn
            a = (th * d[s + "_g"])[:, None]
            q = kn + r * np.cos(a) + np.cross(u, r) * np.sin(a) + u * (r @ u)[:, None] * (1 - np.cos(a))
        X = q @ (Rs @ M).T + C                                # rigid with the rim
        f0 = wR[s][:, 2]
        f1 = (wr[s] - elbow[s]) / np.linalg.norm(wr[s] - elbow[s])
        rv = Ro.from_matrix(align(f0, f1)).as_rotvec()         # shortest bend at the wrist, spread over the blend zone
        ang = np.linalg.norm(rv)
        ax = rv / (ang + 1e-12)
        a = (ang * d[s + "_w"])[:, None]
        r = X - wr[s]
        X = wr[s] + r * np.cos(a) + np.cross(ax, r) * np.sin(a) + ax * (r @ ax)[:, None] * (1 - np.cos(a))
        q, t, ph, rr = around(X, wr[s], -f1)
        m = (d[s + "_w"] > .98) & (t > d["hem"] - .030)
        X[m] += q[m] / rr[m, None] * squeeze(t[m], ph[m], d["hem"])[:, None]
        out[s] = X
    return out


def around(X, w, a):
    """cylinder coordinates about the forearm axis a (unit, towards the elbow) through w: radial vector, distance behind the wrist, angle, radius"""
    e1 = np.cross(a, [0, 0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    t = (X - w) @ a
    q = X - w - t[:, None] * a
    return q, t, np.arctan2(q @ e2, q @ e1), np.linalg.norm(q, axis=1) + 1e-9


def around_hand(X, w, a, H):
    """as around(), the angle counted from the x column of the hand frame towards its y column (the frame of the gauntlet profile)"""
    x = H[:, 0] - a * (H[:, 0] @ a)
    x /= np.linalg.norm(x)
    y = np.cross(-a, x)
    t = (X - w) @ a
    q = X - w - t[:, None] * a
    return q, t, np.arctan2(q @ y, q @ x), np.linalg.norm(q, axis=1) + 1e-9


def bend(s, steer, elbow):
    """angle between hand and forearm at the wrist, degrees"""
    wr, wR = wrists(steer)
    f = (wr[s] - elbow) / np.linalg.norm(wr[s] - elbow)
    return float(np.degrees(np.arccos(np.clip(f @ wR[s][:, 2], -1, 1))))
