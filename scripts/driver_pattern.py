"""Pattern of the race suit after the Alpinestars GP Tech v4 (panel lines read off the official product photos, drawn here as curves in cloth coordinates).
Used twice: driver_tex.py paints along these lines, driver_sim.py makes the seams stiffer and slightly drawn up.
sleeve coordinates: s = metres from the shoulder joint along the arm, p = degrees round it (0 outside, +90 front, -90 back, 180 inside)."""
import numpy as np
from driver_rig import J0 as J, SC                           # pattern coordinates live on the original arm length

RJ = {k: v * SC for k, v in J.items()}
LA = float(np.linalg.norm(RJ["elb.R"] - RJ["sho.R"]))
LT = LA + float(np.linalg.norm(RJ["wri.R"] - RJ["elb.R"]))
D2R = np.pi / 180
ARMHOLE = 0.004                                               # the floating sleeve starts here, under the flange
CUFF = 0.050


def wrap(p):
    p = np.where(p > 180, p - 360, p)
    return np.where(p < -180, p + 360, p)


def sleeve(s, p, r):
    """signed distances in metres, positive inside the named panel"""
    p = wrap(p)
    back = np.interp(s, [0, .06, LA - .075, LA - .02, LA + .08, LT], [-58, -61, -67, -92, -116, -120])
    front = np.interp(s, [0, .10, LA, LT], [104, 108, 112, 118])
    inner = np.maximum(back - p, p - front) * D2R * r          # black under / back panel
    knit = np.minimum(inner - .002, np.maximum(-146 - p, p - front) * D2R * r)   # ribbed mesh between the front seam and the back of the arm
    s0 = LA + .018                                              # the patch lies over the point of the elbow; its border is one round arc that stays below the crook of the arm
    u, l = np.maximum(s0 - s, 0) / .086, np.maximum(s - s0, 0) / .062
    top = -8 - 34 * u ** 1.6 - 62 * l ** 1.5
    slope = (34 * 1.6 / .086 * u ** .6 + 62 * 1.5 / .062 * l ** .5) * D2R * r
    elbow = np.minimum((top - p) / np.sqrt(1 + slope ** 2), p + 150) * D2R * r
    su = s0 - .086 * (np.clip(-8 - p, 0, 60) / 34) ** (1 / 1.6)  # where the arc begins on the side of the upper arm
    strip = np.minimum(elbow, su + .047 - s)                    # logo strip above the stretch insert
    cuff = s - (LT - CUFF)
    pipe = np.minimum(np.minimum(s - .050, LA - .080 - s), .02)   # length window of the red piping on the back seam
    return dict(inner=inner, knit=knit, elbow=elbow, strip=strip, cuff=cuff, back=(back - p) * D2R * r, front=(p - front) * D2R * r, pipe=pipe, arm=ARMHOLE - s)


def torso(x, z, back):
    """x lateral, z height in the 1:1 body (z / SC)"""
    ax = np.abs(x)
    if back:
        xb = np.interp(z, [.98, 1.05, 1.12, 1.21, 1.30, 1.38, 1.45], [.086, .094, .108, .124, .127, .118, .104]) * SC
        pipe = np.minimum(z - 1.058, 1.215 - z)
    else:
        xb = np.interp(z, [.98, 1.05, 1.12, 1.19, 1.265, 1.34, 1.43], [.146, .143, .134, .131, .124, .110, .092]) * SC
        pipe = np.minimum(z - 1.268, 1.50 - z)
    return dict(side=ax - xb, pipe=pipe, collar=(z - 1.418) * SC, belt=np.minimum(z - .990, 1.050 - z) * SC, low=np.minimum(z - .990, 1.082 - z) * SC)


def leg(s, p, r):
    p = wrap(p)
    q = np.where(p > 0, p, p + 360)                             # 0..360: outside, front, inside, back
    inn = np.minimum(q - 138, 232 - q) * D2R * r                # inner thigh to the seat
    pocket = np.minimum(np.minimum((np.interp(s, [.02, .22], [58, 6]) - p), (p + 62)) * D2R * r, .24 - s)
    c = (p - 80) / 45                                           # both borders of the knee panel are cut in a curve
    kn = np.minimum(np.minimum(s - (.375 + .02 * np.cos((p - 80) * D2R) - .006 * c ** 2 - .003 * c), .558 - .02 * np.cos((p - 80) * D2R) + .005 * c ** 2 + .003 * c - s), np.minimum(p - 4, 142 - p) * D2R * r)
    gore = np.minimum((s - .56) * .24 - np.abs(p + 78) * D2R * r, .02)
    return dict(inn=inn, pocket=pocket, knee=kn, gore=gore)


def radius(reg, s):
    """nominal limb radius for the solver side (the painter measures it)"""
    return np.interp(s, [0, .1, LA, LT], [.078, .068, .056, .044]) if reg in (2, 3) else np.interp(s, [0, .2, .42, .8], [.105, .092, .070, .055])


def seam_distance(g):
    """metres to the nearest sewn line for every garment vertex"""
    X, S, P, R = g["X"], g["S"], np.degrees(g["PH"]), g["reg"]
    d = np.full(len(X), 1.0)
    for reg in (2, 3):
        m = R == reg
        q = sleeve(S[m], P[m], radius(reg, S[m]))
        free = q["cuff"] < 0
        dd = np.minimum.reduce([np.abs(q["back"]) + .02 * ~free, np.abs(q["front"]), np.abs(q["elbow"]), np.abs(q["cuff"]), np.where(q["elbow"] > 0, np.abs(q["strip"]), 1), np.abs(q["arm"])])
        d[m] = dd
    for reg, b in ((0, False), (1, True)):
        m = R == reg
        q = torso(X[m, 0], X[m, 2] / SC, b)
        d[m] = np.minimum.reduce([np.abs(q["side"]), np.abs(q["collar"]), np.abs(q["belt"]) if not b else np.abs(q["low"])] + ([np.abs(np.abs(X[m, 0]) - .022)] if not b else []))
    for reg in (4, 5):
        m = R == reg
        q = leg(S[m], P[m], radius(reg, S[m]))
        d[m] = np.minimum.reduce([np.abs(q["inn"]), np.abs(q["pocket"]), np.abs(q["knee"])])
    return d


if __name__ == "__main__":
    print("LA", round(LA, 3), "LT", round(LT, 3))
