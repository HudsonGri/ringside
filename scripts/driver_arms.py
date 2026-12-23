"""Posture of both arms. With driver/wrist_path.npz: for every 5th frame of the performance, then smoothed over all frames (keys frame_*), and driver/arm_path.npz with shoulder, elbow and wrist
of every frame for whoever builds the gauntlets. Without it over the whole steering range: for every wheel angle the elbow swivel and the collar bone are chosen so that the wrist bends least while the sleeve keeps
its distance to console, seat wings and door. -> driver/arms.npz (steer, swivel R/L, clav_up R/L, clav_fw R/L, measured angles). python driver_arms.py"""
import numpy as np
from scipy.optimize import minimize
import driver_pose as P
from driver_contact import Mesh
from driver_rig import rot

SLEEVE = .058                                                 # elbow centre to the outside of the bunched sleeve
import driver_hand as HD


hands = HD.wrists


def frames(need, aim, step=5):
    """posture per frame for a given wrist path"""
    import driver_act
    from scipy.ndimage import gaussian_filter1d
    p, A = HD.path(), driver_act.act()
    st = np.asarray(A["steer"], float)
    n = len(p["wri_R"])
    K = np.unique(np.r_[np.arange(0, n, step), n - 1])
    sm = {k: gaussian_filter1d(p[k], 1.5, axis=0, mode="nearest") for k in ("wri_R", "wri_L", "H_R", "H_L")}
    out = {k: np.zeros((len(K), 2)) for k in ("swivel", "clav_up", "clav_fw", "ext", "dev", "gap")}
    for j, s in enumerate("RL"):
        x0, scale, u = np.array([P.BASE["swivel"][j], P.BASE["clav_up"], P.BASE["clav_fw"]]), np.array([10., 5., 5.]), np.zeros(3)

        def full(x, i):
            w, Rw = {k: sm["wri_" + k][i] for k in "RL"}, {k: HD.upright(sm["H_" + k][i]) for k in "RL"}
            q = dict(P.BASE)
            sw = list(q["swivel"])
            sw[j] = x[0]
            q.update(swivel=tuple(sw), clav_up=x[1], clav_fw=x[2])
            _, Q = P.pose(w, Rw, P=q)
            e, sh = Q[f"elb.{s}"], Q[f"sho.{s}"]
            f = (w[s] - e) / np.linalg.norm(w[s] - e)
            ex = np.degrees(np.arccos(np.clip(f @ Rw[s][:, 2], -1, 1)))
            t = np.linspace(-.55, .55, 12)[:, None]
            pts = np.where(t < 0, e + (sh - e) * -t * .6, e + (w[s] - e) * t * .7)
            return ex, (e[0] - sh[0]) * (100 if s == "R" else -100), [float(np.abs(m.dist(pts, .5)[0]).min()) - SLEEVE for m, _ in need[s]], e, sh

        def cost(u, i, u_):
            x = x0 + u * scale
            ex, dv, gp, _, _ = full(x, i)
            pen = sum(max(g - q, 0) for q, (_, g) in zip(gp, need[s])) * 1000
            return .010 * ex ** 2 + .35 * pen + .05 * pen ** 2 + .02 * u[0] ** 2 + .42 * u[1] ** 2 + .30 * u[2] ** 2 + (.30 * max(4.5 - dv, 0) ** 2 + .60 * max(dv - 6.0, 0) ** 2) * np.exp(-(st[i] / 14) ** 2) + 9 * max(abs(x[1] - 5) - 6, 0) ** 2 + 9 * max(abs(x[2] - 7) - 6, 0) ** 2 + .6 * ((u - u_) ** 2).sum()

        for a, i in enumerate(K):
            u0 = u if a else np.array([0., 0., 0.])
            r = minimize(lambda q: cost(q, i, u if a else q), u0, method="Nelder-Mead", options=dict(maxiter=(120 if a else 400), xatol=.02, fatol=.002, initial_simplex=np.vstack([u0, u0 + np.eye(3) * (.25 if a else .8)])))
            u = r.x
            x = x0 + u * scale
            ex, dv, gp, e, sh = full(x, i)
            out["swivel"][a, j], out["clav_up"][a, j], out["clav_fw"][a, j] = x
            out["ext"][a, j], out["dev"][a, j], out["gap"][a, j] = ex, dv, min(gp)
            if a % 8 == 0:
                print(s, "frame %3d steer %5.1f swivel %5.1f clav up %4.1f fw %4.1f | wrist bend %4.1f elbow %s shoulder %s | sleeve gaps mm %s" % (i + 1, st[i], *x, ex, e.round(3), sh.round(3), (np.array(gp) * 1000).round(0)), flush=True)
    f = np.arange(n)
    fr = {"frame_" + k: np.stack([gaussian_filter1d(np.interp(f, K, out[k][:, j]), 4.0, mode="nearest") for j in range(2)], 1) for k in ("swivel", "clav_up", "clav_fw")}
    S = np.arange(-34, 27, 3.0)                                 # and as a table over the steering angle for the still postures
    w = np.array([HD.near(dict(steer=st), q, 1.6) for q in S])
    np.savez("driver/arms.npz", steer=S, **{k: w @ fr["frame_" + k] for k in ("swivel", "clav_up", "clav_fw")}, ext=out["ext"], gap=out["gap"], **fr)
    print("wrist bend deg, right median %.1f largest %.1f | left median %.1f largest %.1f | smallest gap sleeve to console, seat, door mm R %.0f L %.0f" % (np.median(out["ext"][:, 0]), out["ext"][:, 0].max(), np.median(out["ext"][:, 1]), out["ext"][:, 1].max(), out["gap"][:, 0].min() * 1000, out["gap"][:, 1].min() * 1000))


def main():
    d = np.load("driver/collide.npz")
    st = np.load("driver/seat.npz")
    co, se, do = Mesh(d["console_V"], d["console_F"], False), Mesh(st["V"], st["F"], False), Mesh(d["door_V"], d["door_F"], False)
    need = {"R": ((co, .028), (se, .040)), "L": ((do, .006), (se, .040))}
    aim = lambda q: np.interp(q, [-34, -20, 0, 26], [5.2, 3.6, 2.2, 3.0])      # right elbow this far (cm) outside the shoulder: at right lock it must not hide the forearm from the lens
    S = np.arange(-34, 27, 3.0)
    if HD.path() is not None:
        return frames(need, aim)
    out = {k: np.zeros((len(S), 2)) for k in ("swivel", "clav_up", "clav_fw", "ext", "dev", "elbow", "gap")}
    for j, s in enumerate("RL"):
        x0 = np.array([P.BASE["swivel"][j], P.BASE["clav_up"], P.BASE["clav_fw"]])
        scale = np.array([10., 5., 5.])

        def full(x, steer):
            w, Rw = hands(steer)
            q = dict(P.BASE)
            sw = list(q["swivel"])
            sw[j] = x[0]
            q.update(swivel=tuple(sw), clav_up=x[1], clav_fw=x[2])
            _, Q = P.pose(w, Rw, P=q)
            e, sh = Q[f"elb.{s}"], Q[f"sho.{s}"]
            ia = np.degrees(np.arccos((sh - e) @ (w[s] - e) / np.linalg.norm(sh - e) / np.linalg.norm(w[s] - e)))
            ex, dv = HD.bend(s, steer, e), (e[0] - sh[0]) * (100 if s == "R" else -100)      # wrist bend, elbow outside the shoulder in cm
            t = np.linspace(-.55, .55, 12)[:, None]
            pts = np.where(t < 0, e + (sh - e) * -t * .6, e + (w[s] - e) * t * .7)
            gp = [float(np.abs(m.dist(pts, .5)[0]).min()) - SLEEVE for m, _ in need[s]]
            return ex, dv, ia, e, gp

        def cost(u, steer):
            x = x0 + u * scale
            ex, dv, ia, e, gp = full(x, steer)
            pen = sum(max(n - q, 0) for q, (_, n) in zip(gp, need[s])) * 1000
            return .0045 * ex ** 2 + (.16 * (dv - aim(steer)) ** 2 if s == "R" else .10 * max(-1.0 - dv, 0) ** 2) + .35 * pen + .05 * pen ** 2 + .22 * (u ** 2 @ np.array([1.0, 1.6, 1.6])) + 9 * max(abs(x[1] - 5) - 9, 0) ** 2 + 9 * max(abs(x[2] - 10) - 4, 0) ** 2

        order = np.argsort(np.abs(S))
        sol = {}
        for i in order:
            near = min(sol, key=lambda k: abs(S[k] - S[i])) if sol else None
            u0 = sol[near] if sol else np.zeros(3)
            r = minimize(cost, u0, args=(S[i],), method="Nelder-Mead", options=dict(maxiter=160, xatol=.02, fatol=.002, initial_simplex=np.vstack([u0, u0 + np.eye(3) * .5])))
            sol[i] = r.x
        for i in range(len(S)):
            x = x0 + sol[i] * scale
            ex, dv, ia, e, gp = full(x, S[i])
            out["swivel"][i, j], out["clav_up"][i, j], out["clav_fw"][i, j] = x
            out["ext"][i, j], out["dev"][i, j], out["elbow"][i, j], out["gap"][i, j] = ex, dv, ia, min(gp)
            print(s, "steer %5.1f swivel %5.1f clav up %4.1f fw %4.1f | wrist bend %5.1f elbow out cm %5.1f bend %5.1f at %s | sleeve gaps mm %s" % (S[i], *x, ex, dv, ia, e.round(3), (np.array(gp) * 1000).round(0)), flush=True)
    np.savez("driver/arms.npz", steer=S, **out)


if __name__ == "__main__":
    main()
