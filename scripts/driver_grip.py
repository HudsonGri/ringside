"""Close the glove on the real steering wheel. Output driver/grip.npz: posed gloves in the wheel frame (rigid with the wheel), wrist frames.
Wheel frame: origin = rim centre, columns e1 (car right), e2 (up in the wheel plane), n (towards driver)."""
import os, sys, numpy as np, warp as wp
from scipy.optimize import least_squares
import driver_glove as G
from driver_rig import rot

wp.config.quiet = True
wp.init()
GS = 0.93                                                     # glove scale
PSI = (8.0, 9.0)                                              # closed fists: right hand at about 2:45, left at about 9:15


@wp.kernel
def k_sd(m: wp.uint64, p: wp.array(dtype=wp.vec3), out: wp.array(dtype=float)):
    i = wp.tid()
    q = wp.mesh_query_point_sign_normal(m, p[i], 0.2)
    if q.result:
        out[i] = wp.length(p[i] - wp.mesh_eval_position(m, q.face, q.u, q.v)) * q.sign
    else:
        out[i] = 0.2


class SDF:
    def __init__(self, V, F):
        self.m = wp.Mesh(points=wp.array(V.astype(np.float32), dtype=wp.vec3), indices=wp.array(F.astype(np.int32).ravel(), dtype=int))

    def __call__(self, P):
        o = wp.zeros(len(P), dtype=float)
        wp.launch(k_sd, len(P), [self.m.id, wp.array(P.astype(np.float32), dtype=wp.vec3), o])
        return o.numpy().astype(float)


def wheel():
    """the wheel the cockpit delivers (with its buttons), in the wheel frame"""
    f = np.load("driver/wheel_fit.npz")
    M = np.stack([f["e1"], f["e2"], f["n"]], 1)
    if os.path.exists("driver/collide.npz"):
        d = np.load("driver/collide.npz")
        return (d["wheel_V"].astype(float) - f["c"]) @ M, d["wheel_F"], f["c"], M
    d = np.load("driver/wheel.npz")
    return (d["V"] - f["c"]) @ M, d["F"], f["c"], M


def subdivide(V, F, UV, W):
    """one Loop-style split with smoothed positions; uv and weights are averaged"""
    n = len(V)
    E = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1)
    u, inv, cnt = np.unique(E, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(3, -1).T                                # edge ids per face: 01, 12, 20
    opp = np.zeros((len(u), 3))
    for k, o in ((0, 2), (1, 0), (2, 1)):
        np.add.at(opp, inv[:, k], V[F[:, o]])
    mid = (V[u[:, 0]] + V[u[:, 1]]) / 2
    inner = cnt == 2
    mid[inner] = (V[u[inner, 0]] + V[u[inner, 1]]) * .375 + opp[inner] * .125
    L = G.lap(F, n)
    Vs = V * .625 + (L @ V) * .375
    b = np.unique(u[cnt == 1])
    Vs[b] = V[b]
    a, c = inv, F
    m = n + a
    F2 = np.concatenate([np.stack([c[:, 0], m[:, 0], m[:, 2]], 1), np.stack([m[:, 0], c[:, 1], m[:, 1]], 1), np.stack([m[:, 2], m[:, 1], c[:, 2]], 1), m])
    q = lambda i, j: (UV[:, i] + UV[:, j]) / 2
    U2 = np.concatenate([np.stack([UV[:, 0], q(0, 1), q(2, 0)], 1), np.stack([q(0, 1), UV[:, 1], q(1, 2)], 1), np.stack([q(2, 0), q(1, 2), UV[:, 2]], 1), np.stack([q(0, 1), q(1, 2), q(2, 0)], 1)])
    return np.r_[Vs, mid], F2, U2, np.r_[W, (W[u[:, 0]] + W[u[:, 1]]) / 2]


def shape(V, F, J, W):
    """tailor the source glove to a hand under tension: thinner palm, slimmer digits (dark gaps), knuckle and joint relief, tendons"""
    ix = {b: i for i, b in enumerate(G.BON)}
    N = G.vnormals(V, F)
    P = V.copy()
    pal = W[:, ix["palm"]]
    z0 = np.array([np.interp(q, [0, .10], [0., 0.]) for q in V[:, 2]])
    mid = np.interp(V[:, 2], [0.0, .05, .10], [np.median(V[np.abs(V[:, 2] - q) < .006, 1]) for q in (0.004, .05, .10)])
    k = pal * G.sstep(.006, .035, V[:, 2])
    P[:, 1] += k * (.84 - 1) * (V[:, 1] - mid)
    for d in ("thumb",) + G.FG:                                # digits: towards their axis
        Q = J[d]
        w = sum(W[:, ix[d + str(i)]] for i in range(3))
        best = np.full(len(V), 9.0)
        C = np.zeros_like(V)
        for a, b in zip(Q[:-1], Q[1:]):
            t = np.clip(((V - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
            c = a + t[:, None] * (b - a)
            e = np.linalg.norm(V - c, axis=1)
            m = e < best
            best[m], C[m] = e[m], c[m]
        if d == "thumb":                                       # 22 mm across the last joint, blunt tip
            L_ = np.linalg.norm(Q[3] - Q[0])
            a_ = np.clip((V - Q[0]) @ ((Q[3] - Q[0]) / L_) / L_, 0, 1.15)
            P += (w * np.interp(a_, [0, .35, .62, .85, 1.0, 1.15], [.02, .02, .10, .27, .34, .30]))[:, None] * (V - C)
        else:
            P += (w * -.055)[:, None] * (V - C)
    # muscle under the thumb and along the little-finger edge of the palm
    c_ = J["thumb"][0] * .50 + J["thumb"][1] * .50 + np.array([-.004, -.010, .0])
    side_ = np.clip(-N[:, 1] * .8 + N[:, 0] * .5 + .15, 0, 1)
    P += N * (.0075 * np.exp(-((V - c_) ** 2 @ np.array([1 / .019 ** 2, 1 / .022 ** 2, 1 / .026 ** 2])) * .5 * 1.0) * side_)[:, None]
    c_ = np.array([J["pinky"][0][0] + .004, -.012, .034])
    P += N * (.0032 * np.exp(-((V - c_) ** 2 @ np.array([1 / .014 ** 2, 1 / .020 ** 2, 1 / .026 ** 2])) * .5) * np.clip(-N[:, 1], 0, 1))[:, None]
    tw_ = sum(W[:, ix["thumb" + str(i)]] for i in range(3))   # 87 mm over the knuckles
    xm = .5 * (J["index"][0][0] + J["pinky"][0][0])
    P[:, 0] += (xm - P[:, 0]) * .055 * (1 - tw_) * G.sstep(.010, .055, V[:, 2])
    back = G.sstep(.15, .75, N[:, 1])
    h = np.zeros(len(V))
    kn = [J[d][0] for d in G.FG]
    for i, c in enumerate(kn):
        r2 = ((V[:, 0] - c[0]) / .0078) ** 2 + ((V[:, 2] - c[2] - .004) / .0105) ** 2
        h += .0036 * np.exp(-r2) * (1.0 if i < 3 else .85)
        # extensor tendon fading towards the wrist
        x_ = c[0] * (.35 + .65 * np.clip(V[:, 2] / c[2], 0, 1))
        h += .0009 * np.exp(-((V[:, 0] - x_) / .0032) ** 2) * G.sstep(.030, .075, V[:, 2]) * G.sstep(c[2] + .01, c[2] - .012, V[:, 2])
    for a, b in zip(kn[:-1], kn[1:]):                          # valleys between the knuckles run back into the hand
        c = (a + b) / 2
        r2 = ((V[:, 0] - c[0]) / .0040) ** 2 + ((V[:, 2] - c[2] - .008) / .0170) ** 2
        h -= .0032 * np.exp(-r2)
    for d in ("thumb",) + G.FG:
        for i, hh in ((1, .0016), (2, .0010)):
            c = J[d][i]
            r2 = ((V[:, 0] - c[0]) / .0065) ** 2 + ((V[:, 2] - c[2]) / .0070) ** 2
            h += hh * np.exp(-r2)
    return P + N * (h * back)[:, None]


import os
SEED = np.load("driver/grip_seed.npy") if os.path.exists("driver/grip_seed.npy") else None
SEEDL = np.load("driver/grip_seedL.npy") if os.path.exists("driver/grip_seedL.npy") else None


LOCK = -30.8
SLOPE = 0.60


def arm_chain():
    """shoulder joints and segment lengths of the current driving pose (they do not depend on the hands)"""
    import driver_pose as P
    w = {"R": np.array([-.165, .405, .70]), "L": np.array([-.56, .405, .70])}
    T, Q = P.pose(w)
    RJ = P.RJ
    return P, {s: (Q[f"sho.{s}"], np.linalg.norm(RJ[f"elb.{s}"] - RJ[f"sho.{s}"]), np.linalg.norm(RJ[f"wri.{s}"] - RJ[f"elb.{s}"])) for s in "RL"}


def elbow_of(P, chain, s, w, swivel):
    sh, la, lf = chain[s]
    sg = 1.0 if s == "R" else -1.0
    sw = np.radians(swivel)
    return P.two_bone(sh, w, la, lf, np.array([sg * np.sin(sw), 0.10, -np.cos(sw)]))


def wrist_angles(R, o, E, K):
    """hand frame R (thumb X, back Y, fingers Z), wrist o, elbow E, middle knuckle K in the hand frame -> (extension +, deviation towards the thumb +) in degrees"""
    f = R.T @ ((o - E) / np.linalg.norm(o - E))
    k = K / np.linalg.norm(K)
    ext = np.degrees(np.arctan2(k[1], k[2]) - np.arctan2(f[1], f[2]))
    dev = np.degrees(np.arctan2(k[0], k[2]) - np.arctan2(f[0], f[2]))
    return ext, dev


def solve(V, F, J, W, fine, sdf, psi, side, M, c, seed=0, verbose=True, start=None, straight=(6.0, 12.0), swv=None, keepR=None, tries=4):
    """quarter-to-three grip with the whole arm in the fit. Right hand in the wheel frame; the left one is solved mirrored."""
    P_, chain = arm_chain()
    swv = P_.BASE["swivel"][0 if side == "R" else 1] if swv is None else swv
    S = np.diag([1.0 if side == "R" else -1.0, 1, 1])
    N = G.vnormals(V, F)
    ix = {b: i for i, b in enumerate(G.BON)}
    pads = {}
    for k in ("thumb",) + G.FG:
        for i in range(3):
            w = W[:, ix[k + str(i)]] > 0.85
            pads[k + str(i)] = np.where(w & ((N @ np.array([-0.55, -0.83, 0]) > 0.75) if k == "thumb" else (N[:, 1] < -0.80)))[0]
    pv = (W[:, ix["palm"]] > 0.95) & (N[:, 1] < -0.75)
    # the rim lies diagonally: under the finger roots on the index side, towards the heel on the little-finger side
    lx = V[:, 0] / GS
    diag = 0.100 + (lx + .004) * SLOPE                         # power grip: the rim runs from the first joint of the index finger to the heel of the hand
    palm = np.where(pv & (np.abs(V[:, 2] / GS - diag) < .013) & (lx > -.050) & (lx < .034))[0]
    tube = lambda q: np.array([np.cos(q), np.sin(q), 0]) * 0.1555
    C = tube(psi)
    t = np.array([-np.sin(psi), np.cos(psi), 0])
    r = np.array([np.cos(psi), np.sin(psi), 0])
    n = np.array([0, 0, 1.0])
    K = J["middle"][0]
    # first guess: hand continues the forearm of a relaxed arm
    w0 = np.array([C[0] + .040, -.030, .085])
    car = lambda p: M @ (S @ p) + c
    E0 = elbow_of(P_, chain, side, car(w0), swv)
    f0 = S @ (M.T @ (car(w0) - E0))
    f0 /= np.linalg.norm(f0)
    Y0 = r - f0 * (r @ f0)
    Y0 /= np.linalg.norm(Y0)
    R0 = np.stack([np.cross(Y0, f0), Y0, f0], 1)
    if keepR is not None:                                      # start from a known hand orientation: R0 rx(x1) ry(x0) rz(x2) = keepR
        E_ = R0.T @ keepR
        start = np.array(start, float)
        start[0] = np.arcsin(np.clip(E_[0, 2], -1, 1))
        start[1], start[2] = np.arctan2(-E_[1, 2], E_[2, 2]), np.arctan2(-E_[0, 1], E_[0, 0])
    ang0 = np.radians([38, 2, 62, 34, 42, 0, 70, 38, 44, -2, 70, 38, 46, -6, 62, 34, -10, 30, -60, 25, 25])
    near = lambda y, al, rho: tube(psi + y / .1555) + rho * (np.cos(np.radians(al)) * np.array([np.cos(psi + y / .1555), np.sin(psi + y / .1555), 0]) - np.sin(np.radians(al)) * n)
    th_goal = {"ip": near(.040, 262, .0300), "tip": near(.066, 240, .0285)}         # thumb lies along the driver's side of the rim, tip up, closing on the index finger

    # every finger wraps round the OUTSIDE to the far side: guide points for middle joint, end joint and tip (behind the spoke the tips lie on its back)
    guide = {}
    for k, y_ in zip(G.FG, (.043, .021, .000, -.020)):
        q = psi + y_ / .1555
        e, b_ = np.array([np.cos(q), np.sin(q), 0]), -n
        at = lambda al, rho: tube(q) + rho * (np.cos(np.radians(al)) * e + np.sin(np.radians(al)) * b_)
        yy = tube(q)[1]
        tip = np.array([.1330, yy - .004, -.0470]) if -.056 < yy < .004 else at(168, .0275)
        guide[k] = (at(28, .0320), at(97, .0315), tip)

    def unpack(x):
        R = R0 @ rot([1, 0, 0], x[1]) @ rot([0, 1, 0], x[0]) @ rot([0, 0, 1], x[2])
        o = C - R @ (np.array([-0.006, -0.0315, 0.098]) * np.array([1, 1, GS])) + (t * x[3] + r * x[4] + n * x[5]) * .01
        a = x[6:]
        ang = {k: tuple(a[4 * i:4 * i + 4]) for i, k in enumerate(G.FG)}
        ang["thumb"] = tuple(a[16:21])
        return R, o, ang

    def bend(R, o):
        E = elbow_of(P_, chain, side, car(o), swv)
        return wrist_angles(R, o, S @ (M.T @ (E - c)), K)

    lo = np.radians([8, -9, 20, 8])
    hi = np.radians([72, 9, 108, 74])
    dead = lambda v, d: np.sign(v) * max(abs(v) - d, 0)

    stage = dict(pen=280.0, pad=1.0, thumb=1.0, guide=3.0)
    names = ["pen", "pads", "palm", "lim", "dip", "dmcp", "dpip", "fan", "thumb0", "thlim", "off", "wrist", "th_ip", "th_tip", "near", "far", "guide"]

    def parts(x):
        R, o, ang = unpack(x)
        T = G.fk(J, ang)
        Q = G.skin(V, W, T) @ R.T + o
        sd = sdf(Q)
        out = [np.minimum(sd[W[:, 0] < 0.5] + 0.0003, 0) * stage["pen"]]
        pp = []
        for k, q in pads.items():
            if len(q) < 4:
                continue
            s = np.sort(sd[q])
            wgt = {"0": 26, "1": 78 if k.startswith(("middle", "ring")) else 56, "2": 58}[k[-1]] if not k.startswith("thumb") else {"0": 0, "1": 26, "2": 48}[k[-1]]
            pp.append((s[: max(4, len(s) // 5)].mean() - 0.0004) * wgt * 3 * stage["pad"])
        out.append(pp)
        s = np.sort(sd[palm])
        out.append([(s[: len(s) // 5].mean() - 0.0002) * 220, (s[: len(s) // 2].mean() - 0.0018) * 90, (s[: int(len(s) * .8)].mean() - 0.0045) * 30])
        a = x[6:22].reshape(4, 4)
        out.append(((np.minimum(a - lo, 0) + np.maximum(a - hi, 0)) * 5).ravel())
        out.append((a[:, 3] - 0.55 * a[:, 2]) * 0.12)
        out.append(np.diff(a[:, 0]) * 0.18)
        out.append(np.diff(a[:, 2]) * 0.14)
        out.append((a[:, 1] - np.radians([3, 0, -2, -5])) * 0.16)
        th = x[22:27]
        out.append((th - ang0[16:21]) * 0.012)
        lt, ht = np.radians([-12, -4]), np.radians([58, 62])
        out.append((np.minimum(th[3:] - lt, 0) + np.maximum(th[3:] - ht, 0)) * 5)
        out.append([x[3] * .16, x[4] * .02, x[5] * .02, x[2] * .06])
        e, d = bend(R, o)
        out.append([dead(e, straight[0]) * .11, dead(d, straight[1]) * .12, e * .010, d * .010])        # straight wrist: the first priority after contact
        for b_, jj, nm in (("thumb1", 2, "ip"), ("thumb2", 3, "tip")):
            m_ = T[ix[b_]]
            out.append((R @ (m_[:, :3] @ J["thumb"][jj] + m_[:, 3]) + o - th_goal[nm]) * (26 if nm == "ip" else 34) * stage["thumb"])
        jp = []
        for k in G.FG:
            b0, b1 = T[ix[k + "1"]], T[ix[k + "2"]]
            jp.append([b0[:, :3] @ J[k][1] + b0[:, 3], b1[:, :3] @ J[k][2] + b1[:, 3], b1[:, :3] @ J[k][3] + b1[:, 3]])
        jp = np.array(jp)
        d = np.linalg.norm(np.diff(jp, axis=0), axis=2)
        out.append((np.minimum(d - 0.0206 * GS, 0) * 110).ravel())
        out.append((np.maximum(d - 0.0252 * GS, 0) * 25).ravel())
        out.append(np.array([[(R @ jp[i, j] + o - guide[k][j]) for j in range(3)] for i, k in enumerate(G.FG)]).ravel() * stage["guide"])
        return out

    res = lambda x: np.concatenate([np.ravel(o_) for o_ in parts(x)])

    best = None
    rng = np.random.default_rng(seed)
    for k in range(tries):
        xs = np.r_[np.zeros(6), ang0] if start is None else np.array(start, float)
        if k and start is not None:                            # polish round a known good grip
            xs[:3] += rng.normal(size=3) * .05
            xs[6:] += rng.normal(size=21) * .04
        elif k:
            xs[:3] += rng.normal(size=3) * np.array([.16, .12, .12])
            xs[3:6] += rng.normal(size=3) * np.array([.5, .5, .5])
            xs[6:] += rng.normal(size=21) * .12
        s = None
        if start is None:
            stage.update(pen=30.0, pad=.10, thumb=1.2, guide=16.0)          # place the hand first, close it afterwards
            s = least_squares(res, xs, max_nfev=25, diff_step=2e-3, method="trf")
            stage.update(pen=110.0, pad=.5, thumb=.8, guide=8.0)
            s = least_squares(res, s.x, max_nfev=25, diff_step=2e-3, method="trf")
        xs = xs if s is None else s.x
        stage.update(pen=280.0, pad=1.0, thumb=1.0, guide=2.0)
        s = least_squares(res, xs, max_nfev=60, diff_step=2e-3, method="trf")
        R, o, ang = unpack(s.x)
        if verbose:
            print("  try", k, "cost", round(s.cost, 4), "ext/dev deg", np.round(bend(R, o), 1), flush=True)
        if best is None or s.cost < best.cost:
            best = s
    x = best.x
    print("  cost parts", {n_: round(float((np.ravel(p_) ** 2).sum() / 2), 3) for n_, p_ in zip(names, parts(x))})
    R, o, ang = unpack(x)
    V, F, W = fine                                             # solved on the light mesh, contact finished on the fine one
    N = G.vnormals(V, F)
    P = G.skin(V, W, G.fk(J, ang))
    dm = G.DeltaMush(V, F, 14)
    P = dm(P)
    Q = P @ R.T + o
    for _ in range(3):
        sd = sdf(Q)
        m = (sd < 0.0002) & (W[:, 0] < 0.5)
        if not m.any():
            break
        e = 2e-4
        g = np.stack([(sdf(Q[m] + np.eye(3)[i] * e) - sdf(Q[m] - np.eye(3)[i] * e)) / (2 * e) for i in range(3)], 1)
        Q[m] += g * (0.0002 - sd[m])[:, None]
    sd = sdf(Q)
    fp = (W[:, 0] < .5)
    print("  penetrating verts", int(((sd < -0.0002) & fp).sum()), "deepest mm", round(float(sd[fp].min() * 1000), 2))
    lx = V[:, 0] / GS
    patch = (W[:, ix["palm"]] > .9) & (N[:, 1] < -.75) & (sd < .003)
    if not patch.any():
        patch = (W[:, ix["palm"]] > .9) & (N[:, 1] < -.75) & (sd < np.percentile(sd[(W[:, ix["palm"]] > .9) & (N[:, 1] < -.75)], 10))
        print("  NO PALM CONTACT, nearest mm", round(float(sd[patch].min() * 1000), 1))
    rim = np.degrees(np.arctan2(Q[patch, 1].mean(), Q[patch, 0].mean()))
    print("  palm contact verts", int(patch.sum()), "rim angle deg", rim.round(1), "contact spans", np.degrees(np.arctan2(Q[patch, 1], Q[patch, 0])).min().round(1), np.degrees(np.arctan2(Q[patch, 1], Q[patch, 0])).max().round(1))
    for k in ("thumb",) + G.FG:
        g_ = [round(float(np.sort(sd[(W[:, ix[k + str(i)]] > .85) & (((N @ np.array([-0.55, -0.83, 0])) > .75) if k == "thumb" else (N[:, 1] < -.8))])[:40].mean() * 1000), 2) for i in range(3)]
        print("   pads", k, "gap mm", g_, end="")
    e, d = bend(R, o)
    E = elbow_of(P_, chain, side, car(o), swv)
    sh = chain[side][0]
    ia = np.degrees(np.arccos((sh - E) @ (car(o) - E) / np.linalg.norm(sh - E) / np.linalg.norm(car(o) - E)))
    print("\n  wrist extension", round(e, 1), "deviation", round(d, 1), "| elbow angle", ia.round(1), "elbow", E.round(3), "wrist", car(o).round(3), "elbow below hand cm", round(float((car(C)[2] - E[2]) * 100), 1), "outside shoulder cm", round(float(abs(E[0] - sh[0]) * 100), 1))
    print("  fingers", np.degrees(x[6:22]).round(0).reshape(4, 4).tolist(), "thumb", np.degrees(x[22:]).round(0).tolist())
    return Q, R, o, x


if __name__ == "__main__":
    V, F, UV = G.load("driver_src/glove/glove.npz")
    V = V * GS
    J = {k: v * GS for k, v in G.skeleton(V / GS).items()}
    W = G.weights(V / GS, {k: v / GS for k, v in J.items()})
    Vc, Fc, Wc = shape(V, F, J, W), F, W
    V, F, UV, W = subdivide(V, F, UV, W)
    V = shape(V, F, J, W)
    fine = (V, F, W)
    Vw, Fw, c, M = wheel()
    sdf = SDF(Vw, Fw)
    out = {}
    print("RIGHT")
    Q, R, o, x = solve(Vc, Fc, J, Wc, fine, sdf, np.radians(PSI[0]), "R", M, c, seed=5, start=None if "fresh" in sys.argv else SEED)
    out.update(R_V=Q, R_R=R, R_o=o, R_x=x)
    if "still" not in sys.argv:
      print("RIGHT AT FULL LOCK (the hand rolls a little on the rim so that the wrist can follow)")
      Q, R2, o, x2 = solve(Vc, Fc, J, Wc, fine, sdf, np.radians(PSI[0]), "R", rot(M[:, 2], np.radians(LOCK)) @ M, c, seed=8, start=x, straight=(12.0, 13.0), swv=57.0, keepR=R, tries=3)
      out.update(RK_V=Q, RK_R=R2, RK_o=o, RK_x=x2, RK_steer=LOCK)
      print("  hand rolled against the neutral grip by", round(float(np.degrees(np.arccos(np.clip((np.trace(R.T @ R2) - 1) / 2, -1, 1)))), 1), "deg")
    mir = Vw * np.array([-1, 1, 1])
    sdfm = SDF(mir, Fw[:, ::-1])
    print("LEFT (solved mirrored)")
    Q, R, o, x = solve(Vc, Fc, J, Wc, fine, sdfm, np.radians(PSI[1]), "L", M, c, seed=3, start=x if "fresh" in sys.argv or SEEDL is None else SEEDL)
    S = np.diag([-1.0, 1, 1])
    out.update(L_V=Q @ S, L_R=S @ R @ S, L_o=S @ o, L_x=x)
    jj = {"J_" + k: v for k, v in J.items()}                 # joints belong to the unshaped source mesh: keep them
    np.savez(sys.argv[1] if len(sys.argv) > 1 else "driver/grip.npz", F=F, FL=F[:, ::-1], UV=UV, W=W, c=c, M=M, rest=V, **jj, **out)
    # wrist points (glove origin) in car frame at zero steer
    for s in "RL":
        print(s, "wrist car", (M @ out[s + "_o"] + c).round(4), "hand Z (fingers) car", (M @ out[s + "_R"] @ np.array([0, 0, 1.0]) * (1)).round(3))
