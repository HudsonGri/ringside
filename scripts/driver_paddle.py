"""Finger IK for the gear changes: index and middle finger leave the rim, hook the column paddle and pull it 8 mm. -> driver/paddle.npz
Paddle data measured by the cockpit (car frame); paddles do not turn with the wheel, so every shift is solved at its own steering angle."""
import json, sys
import numpy as np
from scipy.optimize import least_squares
import driver_glove as G
from driver_rig import rot

HOOK = {"R": np.array([-0.2102, 0.5432, 0.7263]), "L": np.array([-0.5082, 0.5454, 0.7361])}
UP = np.array([0, 0.265, 0.964])
PULL = np.array([0, -0.964, 0.265])
TRAVEL = 0.008
BLADE = {"R": (-.050, .046), "L": (-.050, .036)}              # usable height of each blade above the hook point (measured on the cockpit mesh)


def solve(steer_at, events):
    g = np.load("driver/grip.npz")
    J = {k[2:]: g[k] for k in g.files if k.startswith("J_")}
    c, M = g["c"], g["M"]
    ix = {b: i for i, b in enumerate(G.BON)}
    out = {}
    for n, e in enumerate(events):
        s = "R" if e["paddle"] == "right" else "L"
        sg = 1.0 if s == "R" else -1.0
        Rs = rot(M[:, 2], np.radians(steer_at(e["t"])))
        Rh, oh = G.hand_at(G.load_grip(), s, steer_at(e["t"]))
        R = Rs @ M @ Rh
        o = Rs @ (M @ oh) + c
        to_hand = lambda p: ((p - o) @ R) * np.array([sg, 1, 1])     # the left glove is solved as a mirrored right one
        x0 = g[s + "_x"][6:]
        base = {k: tuple(x0[4 * i:4 * i + 4]) for i, k in enumerate(G.FG)}
        base["thumb"] = tuple(x0[16:21])
        inward = np.array([-sg, 0, 0])
        choice = None
        up = {k: float((R @ (J[k][0] * np.array([sg, 1, 1])) + o - HOOK[s]) @ UP) for k in ("index", "middle", "ring", "pinky")}      # each finger pulls at its own knuckle's height
        lo_, hi_ = BLADE[s]
        for pair in (("index", "middle"), ("middle", "ring"), ("ring", "pinky")):
            if min(up[k] for k in pair) > hi_ or max(up[k] for k in pair) + .05 < lo_:
                continue
            for dh in (.004, .012, .020, .028, .036, .044, .052):
                hts = tuple(float(np.clip(up[k] + dh, lo_, hi_)) for k in pair)
                if hts[0] - hts[1] < .012:                     # both pushed against the end of the blade
                    continue
                sol, cost = {}, {"index": 0.0, "middle": .02, "ring": .12}[pair[0]]
                for phase, off in (("touch", 0.0), ("pull", TRAVEL)):
                    goals = {}
                    for k, h in zip(pair, hts):
                        p = HOOK[s] + UP * h + PULL * off - PULL * .0092      # joint centre: half a gloved finger in front of the blade
                        goals[k] = (to_hand(p + inward * .003), to_hand(p - inward * .019))

                    def unpack(x):
                        a = dict(base)
                        a[pair[0]], a[pair[1]] = tuple(x[:4]), tuple(x[4:8])
                        return a

                    def res(x):
                        T = G.fk(J, unpack(x))
                        r = []
                        for k in pair:
                            b = T[ix[k + "2"]]
                            tip = b[:, :3] @ J[k][3] + b[:, 3]
                            dip = b[:, :3] @ J[k][2] + b[:, 3]
                            r += [(tip - goals[k][0]) * 220, (dip - goals[k][1]) * 40]
                        a = x.reshape(2, 4)
                        lo, hi = np.radians([-12, -18, 4, 2]), np.radians([68, 18, 95, 62])
                        r += [((np.minimum(a - lo, 0) + np.maximum(a - hi, 0)) * 9).ravel(), (a[:, 3] - .6 * a[:, 2]) * .15, a[:, 1] * .5, (a[0] - a[1]) * .12]
                        return np.concatenate([np.ravel(q) for q in r])

                    best = None
                    for f in ((10, 0, 30, 18), (30, 0, 20, 12), (45, -6, 40, 25)):
                        q = least_squares(res, np.radians(np.r_[f, f]), max_nfev=120)
                        if best is None or q.cost < best.cost:
                            best = q
                    T = G.fk(J, unpack(best.x))
                    err = [np.linalg.norm(T[ix[k + "2"]][:, :3] @ J[k][3] + T[ix[k + "2"]][:, 3] - goals[k][0]) * 1000 for k in pair]
                    sol[phase] = (best.x, err)
                    cost += best.cost
                if choice is None or cost < choice[0]:
                    choice = (cost, pair, hts, sol)
        cost, pair, hts, sol = choice
        for phase, (x, err) in sol.items():
            print(f"shift {n} t={e['t']} {s} {phase} {pair} heights mm {np.round(np.array(hts) * 1000)}: steer {steer_at(e['t']):.1f}", "miss mm", np.round(err, 2), "angles", np.degrees(x).round(0).tolist())
            out[f"{n}_{phase}"] = x
        out[f"{n}_pair"] = np.array(pair)
    np.savez("driver/paddle.npz", side=np.array(["R" if e["paddle"] == "right" else "L" for e in events]), t=np.array([e["t"] for e in events]), **out)


if __name__ == "__main__":
    d = np.genfromtxt("data/telemetry.csv", delimiter=",", names=True)
    ev = json.load(open("data/events.json"))["shifts"]
    solve(lambda t: float(np.interp(t, d["t"], d["steer_deg"])), ev)
