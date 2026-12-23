"""Glove version 2, 3/3: finger joints, grip on our rim, pose per frame. Wheel frame of driver_hand.py; the left hand is the mirrored right one.
python glove2_rig.py solve  -> tmp/g2_grip.npz (how the hand sits on the rim, finger angles, paddle poses)"""
import numpy as np, sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.expanduser("~/ring/r2py"))
import glove2_lib as G; from scipy.sparse import coo_matrix, diags
FG = ("index", "middle", "ring", "little")
class Rig:
    def __init__(s, path="tmp/g2_rest.npz"):
        D = np.load(path); s.v, s.f, s.W, s.B, s.t = D["v"], D["f"], D["W"], D["bones"].tolist(), D["t"]; s.J = {k: D["J_" + k] for k in FG + ("thumb",)}; s.A = {k: D["A_" + k] for k in FG + ("thumb",)}; s.wrist, s.axis = D["wrist"], D["axis"]; s.D = {k: D[k] for k in D.files}
        n = len(s.v); e = np.concatenate([s.f[:, [0, 1]], s.f[:, [1, 2]], s.f[:, [2, 0]]]); M = coo_matrix((np.ones(len(e)*2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr(); M.data[:] = 1; s.L = diags(1/np.maximum(np.asarray(M.sum(1)).ravel(), 1)) @ M
        S = s.smooth(s.v); s.d = np.einsum("nij,nj->ni", s.frame(S).transpose(0, 2, 1), s.v - S); s.act = s.W[:, 2:].sum(1) > .002; a_ = s.act.copy()
        for _ in range(14): a_ = a_ | (s.L @ a_.astype(float) > 0)
        s.near = a_
    def smooth(s, X, it=9):
        for _ in range(it): X = X + .6*(s.L @ X - X)
        return X
    def normals(s, X):
        N = np.zeros_like(X); fn = np.cross(X[s.f[:, 1]] - X[s.f[:, 0]], X[s.f[:, 2]] - X[s.f[:, 0]]); [np.add.at(N, s.f[:, k], fn) for k in range(3)]; return N/(np.linalg.norm(N, axis=1, keepdims=True) + 1e-15)
    def frame(s, S):
        N = s.normals(S)
        if not hasattr(s, "first"): s.first = s.L.indices[s.L.indptr[:-1]]
        t = S[s.first] - S; t -= N*(t*N).sum(1, keepdims=True); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-15; return np.stack([t, np.cross(N, t), N], 2)
    def fk(s, ang):                                                # ang: digit -> (knuckle, spread, middle joint, end joint) radians beyond the scan, + = closing; thumb -> (base, tip, out)
        T = {b: (np.eye(3), np.zeros(3)) for b in s.B}
        for k in FG:
            f0, sp, f1, f2 = ang.get(k, (0, 0, 0, 0)); J, A = s.J[k], s.A[k]; d = J[1] - J[0]; d /= np.linalg.norm(d); R0 = G.rod(A, f0) @ G.rod(np.cross(A, d), sp); p = J[0]; T[k + "0"] = (R0, p - R0 @ J[0]); p1 = R0 @ (J[1] - J[0]) + p; R1 = R0 @ G.rod(A, f1); T[k + "1"] = (R1, p1 - R1 @ J[1]); p2 = R1 @ (J[2] - J[1]) + p1; R2 = R1 @ G.rod(A, f2); T[k + "2"] = (R2, p2 - R2 @ J[2])
        b0, b1, o_ = ang.get("thumb", (0, 0, 0)); J, A = s.J["thumb"], s.A["thumb"]; er = J[1] - J[0]; er /= np.linalg.norm(er); R0 = G.rod(A, b0) @ G.rod(np.cross(A, er), o_); T["thumb0"] = (R0, J[0] - R0 @ J[0]); p1 = R0 @ (J[1] - J[0]) + J[0]; R1 = R0 @ G.rod(A, b1); T["thumb1"] = (R1, p1 - R1 @ J[1]); return T
    def points(s, T, k): J = s.J[k]; q = [T[k + "0"][0] @ J[0] + T[k + "0"][1]]; [q.append(T[k + str(min(j, 2))][0] @ J[j + 1] + T[k + str(min(j, 2))][1]) for j in range(3)]; return np.array(q)
    def skin(s, ang, mush=True, idx=None):
        T = s.fk(ang); v = s.v if idx is None else s.v[idx]; W = s.W if idx is None else s.W[idx]; X = v.copy()
        D = np.zeros_like(v)
        for j, b in enumerate(s.B):
            if j < 2: continue
            w = W[:, j]; m = w > 1e-4; D[m] += w[m, None]*(v[m] @ T[b][0].T + T[b][1] - v[m])
        X = X + D
        if mush and idx is None: S = s.smooth(X); Y = S + np.einsum("nij,nj->ni", s.frame(S), s.d); X = np.where(s.near[:, None], Y, X)
        return X
# ---------- where the hand sits on the rim: rim section centre (measured on the wheel), rotations about it
RIM = dict(rc=.1532, z=.0009, r=17.1)
def seat(X, dy=0.0, dr=0.0, dz=0.0, psi=0.0, tilt=0.0, turn=0.0):
    """rest pose of the scan (held round RC, ZC at 4 degrees) -> on our rim at psi degrees above 3 o'clock, tilted on it (forearm end down), rolled about it"""
    q = np.asarray(X) - np.array([G.RC*np.cos(G.AN), G.RC*np.sin(G.AN), G.ZC]); a = G.rod([0, 0, 1], -G.AN); q = q @ a.T + np.array([dr, dy, dz]); R = G.rod([0, 1, 0], np.radians(turn)) @ G.rod([1, 0, 0], np.radians(tilt)); q = q @ R.T; p = np.radians(psi); return (q + np.array([RIM["rc"], 0, RIM["z"]])) @ G.rod([0, 0, 1], p).T
def seat_dir(u, psi=0.0, tilt=0.0, turn=0.0): return G.rod([0, 0, 1], np.radians(psi)) @ G.rod([0, 1, 0], np.radians(turn)) @ G.rod([1, 0, 0], np.radians(tilt)) @ G.rod([0, 0, 1], -G.AN) @ np.asarray(u)

# ---------- solver
CAP = dict(index=(9.6, 8.8, 8.2), middle=(9.8, 9.0, 8.4), thumb=(10.8, 9.6)); U_ = np.linspace(0, 1, 9)[:, None]
def clash(g, T):                                                   # thumb against index and middle finger: how far each pair is short of lying side by side, mm (negative = they share space)
    J = g.J["thumb"]; R0, p0 = T["thumb0"]; R1, p1 = T["thumb1"]; th_ = [R0 @ J[0] + p0, R0 @ J[1] + p0, R1 @ J[2] + p1]; o = []
    for k in ("index", "middle"):
        q = g.points(T, k)
        for i in (1, 2):
            for j in (0, 1): A, B = q[i] + U_*(q[i+1] - q[i]), th_[j] + U_*(th_[j+1] - th_[j]); o.append(min(float(np.linalg.norm(A[:, None] - B[None], axis=2).min())*1000 - (CAP[k][i] + CAP["thumb"][j] + 1.2), 0))
    return np.array(o)
def wheel_mesh():
    import driver_hand as HD; from driver_contact import Mesh; c = np.load("driver/collide.npz"); return Mesh((c["wheel_V"].astype(float) - HD.C) @ HD.M, c["wheel_F"], True), c, HD
def groups(g):
    th, y, r = G.torus(g.v); TH = np.where(th > 60, th - 360, th); o = {}; t_ = np.radians(th); er = np.stack([-np.sin(t_)*np.cos(G.AN + y/1000/G.RC), -np.sin(t_)*np.sin(G.AN + y/1000/G.RC), np.cos(t_)], 1); inn = (g.normals(g.v)*er).sum(1) < -.80
    for b in g.B[2:]: o[b] = np.where((g.W[:, g.B.index(b)] > .75) & inn & (r < 25) & (np.abs(y) < 60))[0][::3]
    o["heel"] = np.where((g.W[:, 0] > .9) & (r < 34) & (((TH > -120) & (y < -30)) | (TH >= 12)))[0][::9]; o["palm"] = np.where((g.W[:, 0] > .97) & (r < 24.8) & (TH > -75) & (TH < 12) & (y > -40) & (y < 34))[0][::6]; o["web"] = np.where((g.W[:, 0] > .97) & (r < 24.8) & (TH >= 12) & (y > 18))[0][::4]; return o
LIM = np.radians([[-28, 34], [-3.5, 3.5], [-60, 50], [-50, 45]])
def grip(g, M, turn, psi, tilt, x0=None, verbose=False):
    from scipy.optimize import least_squares
    grp = groups(g); idx = np.concatenate(list(grp.values())); n0 = np.cumsum([0] + [len(v) for v in grp.values()]); key = list(grp)
    def unpack(x): return x[:3]*1e-3, {k: tuple(x[3 + 4*i:7 + 4*i]) for i, k in enumerate(FG)} | {"thumb": tuple(x[19:22])}
    def res(x):
        d_, ang = unpack(x); X = seat(g.skin(ang, False, idx), d_[0], d_[1], d_[2], psi, tilt, turn); d = np.clip(M.dist(X, .06)[0]*1000, -15, 30); o = []
        for i, k in enumerate(key):
            q = np.sort(d[n0[i]:n0[i+1]]); m = max(4, len(q)//4)
            if k == "heel": o.append(2.5*np.minimum(q + .8, 0).sum()/np.sqrt(len(q))); continue
            w = 0; w = dict(palm=2.2, web=.5, thumb0=.25, thumb1=.7).get(k) or {"0": .6, "1": 1.0, "2": .3}[k[-1]]; o += [w*(q[:m].mean() - (.1 if k != "web" else 3.0)), .12*w*q.mean(), 2.2*np.minimum(q + .25, 0).sum()/np.sqrt(len(q))]
        o += list(clash(g, g.fk(ang))*1.1); a = x[3:19].reshape(4, 4); o += list((np.minimum(a - LIM[:, 0], 0) + np.maximum(a - LIM[:, 1], 0)).ravel()*30) + list((a*[.9, 3.0, .7, .7]).ravel()) + list((a[:, 3] - .45*a[:, 2])*5) + list(np.diff(a[:, 0])*4) + list(np.diff(a[:, 1])*8) + list(np.diff(a[:, 2])*2.6) + list(np.diff(a[:, 3])*1.0) + list(x[19:22]*[.8, .8, 1.5]) + list(x[:3]*[.03, .05, .03]); return np.array(o)
    s = least_squares(res, np.zeros(22) if x0 is None else x0, diff_step=2e-3, x_scale=np.r_[[4]*3, [.2]*19], max_nfev=60); d_, ang = unpack(s.x)
    if verbose:
        X = seat(g.skin(ang, False, idx), d_[0], d_[1], d_[2], psi, tilt, turn); d = M.dist(X, .06)[0]*1000; print(f"turn {turn:+.0f} cost {s.cost:.2f} shift mm {np.round(d_*1000, 1)}", " ".join(f"{k}:{np.percentile(d[n0[i]:n0[i+1]], 12):.1f}/{np.median(d[n0[i]:n0[i+1]]):.1f}" for i, k in enumerate(key)), "| angles", {k: np.degrees(v).round().astype(int).tolist() for k, v in ang.items()}, "| thumb clash", clash(g, g.fk(ang)).min().round(1), flush=True)
    return s.x
# ---------- index and middle finger on the paddle. The blade stands still in the car, the hand turns with the wheel, so every gear change is solved at its own steering angle
CLOSER = .008                                                      # spacers: the cockpit moves both paddles 8 mm towards the wheel
def blade(c, HD, side, steer):                                     # -> points and faces of the paddle in the frame of the (mirrored) right hand, mm
    from driver_rig import rot; Rs = rot(HD.M[:, 2], np.radians(steer)) @ HD.M; P = (c[f"paddle_{side}_V"].astype(float) - HD.C) @ Rs + np.array([0, 0, CLOSER]); F = c[f"paddle_{side}_F"]
    if side == "L": P = P*[-1, 1, 1]; F = F[:, ::-1]
    return P, F
def reach(g, M, c, HD, side, steer, turn, X, psi, tilt, travel=.011, verbose=True):
    from scipy.optimize import least_squares; from driver_contact import Mesh
    x = np.array([np.interp(turn, X["turns"], X["x"][:, i]) for i in range(22)]); d_ = x[:3]*1e-3; base = {k: tuple(x[3 + 4*i:7 + 4*i]) for i, k in enumerate(FG)} | {"thumb": tuple(x[19:22])}
    P, F = blade(c, HD, side, steer); out = {}; idx = np.where(g.W[:, [g.B.index(k + str(j)) for k in ("index", "middle") for j in range(3)]].sum(1) > .5)[0][::4]; MW = M if side == "R" else None
    def face(P, h):                                                # outer edge and far side of the blade at this height
        m = abs(P[:, 1] - h) < .008; q = P[m] if m.sum() > 8 else P[np.argsort(abs(P[:, 1] - h))[:60]]; e = q[:, 0].max(); n = q[(q[:, 0] > e - .016) & (q[:, 0] < e - .002)]; n = n if len(n) else q; return e, n[:, 2].min(), n[:, 2].max()
    x0 = np.radians([4, 0, -45, -25, 4, 0, -45, -25.0])
    for phase, pull in (("touch", 0.0), ("pull", travel)):
        Q = P + np.array([0, 0, pull]); B = Mesh(Q, F, True)
        def ang_of(v): a = dict(base); a["index"], a["middle"] = tuple(v[:4]), tuple(v[4:8]); return a
        def res(v):
            a = ang_of(v); T = g.fk(a); o = []; hs = []
            for i, k in enumerate(("index", "middle")):
                p = seat(g.points(T, k), d_[0], d_[1], d_[2], psi, tilt, turn); h = float(np.clip(p[3, 1], Q[:, 1].min() + .012, Q[:, 1].max() - .010)); e, zf, zn = face(Q, h); hs.append(p[3, 1]); o += [(p[3, 0] - (e - .007))*220, (p[3, 2] - (zf - .0082))*420, (p[3, 1] - h)*300, min(p[2, 0] - (e + .0085), 0)*350, max(p[1, 2] - (zn - .004), 0)*0]
            Y = seat(g.skin(a, False, idx), d_[0], d_[1], d_[2], psi, tilt, turn); db = np.clip(B.dist(Y, .03)[0]*1000, -8, 9); dw = np.clip(M.dist(Y, .03)[0]*1000, -8, 9) if side == "R" else np.clip(MWL.dist(Y, .03)[0]*1000, -8, 9); o += [1.2*np.minimum(db + .3, 0).sum()/np.sqrt(len(db)), .8*np.minimum(dw + .3, 0).sum()/np.sqrt(len(dw))]
            o.append((hs[0] - hs[1] - .0205)*420); o += list(clash(g, T)*1.3); w = v.reshape(2, 4); lo, hi = np.radians([-30, -6, -72, -44]), np.radians([40, 6, 20, 20]); o += list((np.minimum(w - lo, 0) + np.maximum(w - hi, 0)).ravel()*40) + list((w[:, 3] - .5*w[:, 2] + .1)*1.0) + list((w[0] - w[1])*[5, 2, 2, 1.2]) + list(w[:, 1]*2) + list(w[:, 0]*.6); return np.array(o)
        r = min((least_squares(res, np.array(s), diff_step=2e-3, max_nfev=80) for s in (x0, np.radians([20, 0, -60, -35, 20, 0, -60, -35.0]), np.radians([-12, 0, -30, -20, -12, 0, -30, -20.0]))), key=lambda r: r.cost); x0 = r.x; out[phase] = ang_of(r.x)
        if verbose:
            T = g.fk(out[phase]); print(f"{side} steer {steer:+.1f} turn {turn:+.0f} {phase} cost {r.cost:.2f}", {k: np.degrees(out[phase][k]).round().astype(int).tolist() for k in ("index", "middle")}, end=" ")
            for k in ("index", "middle"): p = seat(g.points(T, k), d_[0], d_[1], d_[2], psi, tilt, turn); h = p[3, 1]; e, zf, zn = face(Q, h); print(f"| {k} tip x {1000*(p[3,0]-e):+.0f} from the edge, {1000*(zf-p[3,2]):.0f} behind the face, height {1000*h:.0f}", end=" ")
            print(flush=True)
    return base, out["touch"], out["pull"]
if __name__ == "__main__" and "paddle" in sys.argv:
    g = Rig(); M, c, HD = wheel_mesh(); from driver_contact import Mesh; Wv = (c["wheel_V"].astype(float) - HD.C) @ HD.M*[-1, 1, 1]; MWL = Mesh(Wv, c["wheel_F"][:, ::-1], True); X = np.load("tmp/g2_grip.npz"); Tn = np.load("tmp/g2_turn.npz"); EV = json.load(open("data/events.json"))["shifts"]; tr = np.load("driver/track.npz"); o = {}
    for i, e in enumerate(EV):
        s = "R" if e["paddle"] == "right" else "L"; st = float(np.interp(e["t"] - .08, tr["t"], tr["steer"])); tu = float(np.interp(st, Tn[s][:, 0], Tn[s][:, 1])) + G.ROLL_SHIFT; b, a1, a2 = reach(g, M, c, HD, s, st, tu, X, float(X["psi"]), float(X["tilt"]))
        for nm, q in (("touch", a1), ("pull", a2)): o[f"{i}_{nm}"] = np.array([q["index"], q["middle"]])
    np.savez("tmp/g2_paddle.npz", side=np.array(["R" if e["paddle"] == "right" else "L" for e in EV]), t=np.array([e["t"] for e in EV]), **o)
if __name__ == "__main__" and "solve" in sys.argv:
    k_ = dict(q.split("=", 1) for q in sys.argv[1:] if "=" in q); g = Rig(); M, c, HD = wheel_mesh(); PSI, TILT = float(k_.get("psi", 2)), float(k_.get("tilt", 12)); TURNS = [-20, -10, 0, 10, 20]; X = {}; x = None
    for t in (0, 10, 20): x = X[t] = grip(g, M, t, PSI, TILT, x, True)
    x = X[0]
    for t in (-10, -20): x = X[t] = grip(g, M, t, PSI, TILT, x, True)
    np.savez("tmp/g2_grip.npz", turns=np.array(TURNS), x=np.array([X[t] for t in TURNS]), psi=PSI, tilt=TILT)
    P = (c["paddle_R_V"].astype(float) - HD.C) @ HD.M; print("paddle R in the wheel frame (steer 0) mm", (P.min(0)*1000).round(), (P.max(0)*1000).round())
    for t in (0,):
        d_ = X[t][:3]*1e-3; ang = {k: tuple(X[t][3 + 4*i:7 + 4*i]) for i, k in enumerate(FG)}; T = g.fk(ang)
        for k in FG: print(k, "joints on the wheel, mm", (seat(g.points(T, k), d_[0], d_[1], d_[2], PSI, TILT, t)*1000).round().tolist())
