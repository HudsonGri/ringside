"""Driving pose + acting. pose(frame state) -> bone transforms (car frame, metres). Pure numpy."""
import numpy as np
from driver_rig import J, B, BN, SC, rot, align, xf

X0 = -0.362                                                   # driver centre line in the car
RJ = {k: v * SC for k, v in J.items()}                        # scaled rest joints
BASE = dict(neck=(X0, -0.055, 0.729), tilt=(52., 43., 20.), neck_f=-20., head_c=(X0 - 0.008, 0.102, 0.918),
            clav_up=4., clav_fw=10., swivel=(2., 14.), hip_w=0.0,
            knee=dict(R=(-0.215, 0.575, 0.455), L=(-0.500, 0.590, 0.440)), ank=dict(R=(-0.285, 0.945, 0.215), L=(-0.470, 0.960, 0.215)))


def Rx(d):
    return rot([1, 0, 0], np.radians(d))


def Ry(d):
    return rot([0, 1, 0], np.radians(d))


def Rz(d):
    return rot([0, 0, 1], np.radians(d))


def two_bone(a, c, la, lb, hint):
    """mid joint of a two-bone chain from a to c, bent toward hint direction"""
    d = c - a
    L = np.linalg.norm(d)
    L2 = min(L, (la + lb) * 0.9995)
    u = d / L
    x = (la * la - lb * lb + L2 * L2) / (2 * L2)
    h = np.sqrt(max(la * la - x * x, 0))
    n = hint - u * (hint @ u)
    n /= np.linalg.norm(n)
    return a + u * x + n * h


def pose(wrist, wristR=None, st=None, P=BASE):
    """wrist: dict side -> 3D wrist target; wristR: dict side -> 3x3 hand orientation (world from rest hand frame) for forearm twist;
    st: acting offsets dict(lean_x, lean_y (deg), sink (m), head_pitch, head_roll, head_yaw (deg), breath) -> transforms per bone (len(BN),3,4), joints dict"""
    st = dict(dict(lean_x=0., lean_y=0., sink=0., head_pitch=0., head_roll=0., head_yaw=0., breath=0., head_dx=0., head_dy=0.), **(st or {}))
    T = {}
    Q = {}
    t0, t1, t2 = P["tilt"]
    # spine chain solved downwards from the neck so the shoulders stay where the framing needs them; acting pivots about the pelvis
    seg = [("pelvis", "spine"), ("spine", "chest"), ("chest", "neck")]
    R = []
    for (a, b), t in zip(seg, (t0, t1, t2)):
        r0 = RJ[b] - RJ[a]
        base = np.degrees(np.arctan2(-r0[1], r0[2]))          # rest lean of this segment (+ = backwards)
        R.append(Rx(t - base))
    nk = np.array(P["neck"])
    pch = nk - R[2] @ (RJ["neck"] - RJ["chest"])
    psp = pch - R[1] @ (RJ["chest"] - RJ["spine"])
    ppe = psp - R[0] @ (RJ["spine"] - RJ["pelvis"])
    # acting: lateral lean (deg, + = towards car right) and fore/aft, spread over spine and chest
    A1 = Ry(st["lean_x"] * .45) @ Rx(-st["lean_y"] * .45)
    A2 = Ry(st["lean_x"]) @ Rx(-st["lean_y"])
    ppe = ppe + np.array([0, 0, -st["sink"]])
    R0 = R[0]
    psp = ppe + R0 @ (RJ["spine"] - RJ["pelvis"])
    R1 = A1 @ R[1]
    pch = psp + R1 @ (RJ["chest"] - RJ["spine"])
    R2 = A2 @ R[2]
    nk = pch + R2 @ (RJ["neck"] - RJ["chest"])
    T["pelvis"] = xf(R0, RJ["pelvis"], ppe)
    T["spine"] = xf(R1, RJ["spine"], psp)
    T["chest"] = xf(R2, RJ["chest"], pch)
    # head: keeps itself upright, moves with the torso plus its own offsets
    base_c = np.array(P["head_c"])
    hc_rest = np.array([0, 0.047, 1.585]) * SC
    nk0 = np.array(P["neck"])
    RH = Rz(st["head_yaw"]) @ Ry(st["head_roll"]) @ Rx(-st["head_pitch"]) @ Rx(-P.get("chin", 9.0))
    hj = base_c + (nk - nk0) + np.array([st["head_dx"], st["head_dy"], st.get("head_dz", 0.0)]) + RH @ (RJ["head"] - hc_rest)
    nr = RJ["head"] - RJ["neck"]
    RN = align(nr, hj - nk)
    T["neck"] = xf(RN, RJ["neck"], nk)
    T["head"] = xf(RH, RJ["head"], hj)
    Q.update(neck=nk, head=hj, chest=pch, spine=psp, pelvis=ppe, RH=RH, Rchest=R2)
    for s, sg in (("R", 1.0), ("L", -1.0)):
        c0 = pch + R2 @ (RJ[f"clav.{s}"] - RJ["chest"])
        both = lambda q: q if np.isscalar(q) else q[0 if s == "R" else 1]
        RC = R2 @ Rz(sg * both(P["clav_fw"])) @ Ry(-sg * both(P["clav_up"]))
        sh = c0 + RC @ (RJ[f"sho.{s}"] - RJ[f"clav.{s}"])
        T[f"clav.{s}"] = xf(RC, RJ[f"clav.{s}"], c0)
        w = np.asarray(wrist[s], float)
        ua = RJ[f"elb.{s}"] - RJ[f"sho.{s}"]
        fa = RJ[f"wri.{s}"] - RJ[f"elb.{s}"]
        sw = np.radians(P["swivel"][0 if s == "R" else 1])
        hint = np.array([sg * np.sin(sw), 0.10, -np.cos(sw)])
        e = two_bone(sh, w, np.linalg.norm(ua), np.linalg.norm(fa), hint)
        # upper arm: aim, then roll so the elbow hinge matches the bend plane
        U = align(ua, e - sh)
        hinge_r = np.cross(ua, fa)
        hinge_t = np.cross(e - sh, w - e)
        h = U @ (hinge_r / np.linalg.norm(hinge_r))
        ax = (e - sh) / np.linalg.norm(e - sh)
        hp = h - ax * (h @ ax)
        ht = hinge_t - ax * (hinge_t @ ax)
        an = np.arctan2(np.cross(hp, ht) @ ax, hp @ ht)
        U = rot(ax, an * 0.75) @ U
        Fm = align(U @ fa, w - e) @ U
        T[f"uparm.{s}"] = xf(U, RJ[f"sho.{s}"], sh)
        T[f"loarm.{s}"] = xf(Fm, RJ[f"elb.{s}"], e)
        tw = 0.0
        Hm = Fm
        if wristR is not None:
            # rest hand frame: thumb forward (+Y), fingers along the hand, back of the hand outwards; glove frame = thumb X, back Y, fingers Z
            zf = RJ[f"han.{s}"] - RJ[f"wri.{s}"]
            zf /= np.linalg.norm(zf)
            xt = np.array([0, 1.0, 0]) - zf * zf[1]
            xt /= np.linalg.norm(xt)
            xl = xt * sg                                       # left glove is the mirrored right one: thumb along -X
            H0 = np.stack([xl, np.cross(zf, xl), zf], 1)
            Hm = wristR[s] @ H0.T
            ax_ = (w - e) / np.linalg.norm(w - e)
            Rel = Hm @ Fm.T                                    # rotation from forearm frame to hand frame, world
            q = np.array([Rel[2, 1] - Rel[1, 2], Rel[0, 2] - Rel[2, 0], Rel[1, 0] - Rel[0, 1]])
            tw = 2 * np.arctan2(q @ ax_, 1 + np.trace(Rel))
            tw = (tw + np.pi) % (2 * np.pi) - np.pi
        Q[f"twist.{s}"] = tw
        T[f"hand.{s}"] = xf(Hm, RJ[f"wri.{s}"], w)
        hp0 = ppe + R0 @ (RJ[f"hip.{s}"] - RJ["pelvis"])
        kn = np.array(P["knee"][s])
        th = RJ[f"kne.{s}"] - RJ[f"hip.{s}"]
        an_ = np.array(P["ank"][s])
        sh_ = RJ[f"ank.{s}"] - RJ[f"kne.{s}"]
        kn = two_bone(hp0, an_, np.linalg.norm(th), np.linalg.norm(sh_), kn - (hp0 + an_) / 2)
        TT = align(th, kn - hp0)
        TS = align(sh_, an_ - kn)
        T[f"thigh.{s}"] = xf(TT, RJ[f"hip.{s}"], hp0)
        T[f"shin.{s}"] = xf(TS, RJ[f"kne.{s}"], kn)
        T[f"foot.{s}"] = xf(Rx(50) if True else TS, RJ[f"ank.{s}"], kn + TS @ sh_)
        Q.update({f"sho.{s}": sh, f"elb.{s}": e, f"wri.{s}": w, f"hip.{s}": hp0, f"kne.{s}": kn, f"ank.{s}": kn + TS @ sh_, f"RC.{s}": RC})
    return np.array([T[b] for b in BN]), Q


def twist_forearms(V, P, W, Q, k=1.0):
    """pronation: spin forearm skin about its axis, growing from elbow to wrist (posed vertices P)"""
    P = P.copy()
    for s in "LR":
        e, w = RJ[f"elb.{s}"], RJ[f"wri.{s}"]
        L = np.linalg.norm(w - e)
        u = (w - e) / L
        t = np.clip(((V - e) @ u) / L, 0, 1) ** 1.15
        m = W[:, [BN.index(f"loarm.{s}")]].sum(1)
        a = Q[f"twist.{s}"] * k * t * (m > 0.02) * np.clip(m * 1.5, 0, 1)
        E, X = Q[f"elb.{s}"], Q[f"wri.{s}"]
        ax = (X - E) / np.linalg.norm(X - E)
        q = P - E
        c, s_ = np.cos(a)[:, None], np.sin(a)[:, None]
        r = q * c + np.cross(ax, q) * s_ + ax * (q @ ax)[:, None] * (1 - c)
        i = np.abs(a) > 1e-6
        P[i] = (E + r)[i]
    return P
