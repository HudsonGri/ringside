"""Proof of clearances: every baked frame, every pair of things that could run into each other. Measures the delivered caches, not the solver's state.
python driver_check.py VER [step] -> driver/check_VER.json and a table: worst penetration (mm, frame, place), frames over the limit, smallest gap.
Penetration is measured both ways: vertices of A inside B (winding number of the closed part B) and vertices of B behind the surface of A; edges that cross a thin sheet are counted too."""
import json, os, sys, time
import numpy as np
import driver_names as DN
from driver_contact import Mesh, edges, ap, inv
from driver_rig import rot

VER = sys.argv[1]
STEP = int(sys.argv[2]) if len(sys.argv) > 2 else 1
DIR = f"out/driver_cache/{VER}/"
BK = np.load("driver/bake.npz")
G = np.load("driver/garment.npz")
UV_ = np.load("driver/garment.npz")
TEL = np.genfromtxt("data/telemetry.csv", delimiter=",", names=True)
CO = np.load("driver/collide.npz")
KIT = np.load("driver/kit.npz")
import driver_belts as BL
import driver_hand as HD
import driver_finish as DF
HA = HD.load()
TK = np.load("driver/track.npz")
NFR = len(BK["helmet"])


def pc2(n):
    p = DIR + "DRV_" + n + ".pc2"
    nv, _, _, ns = np.fromfile(p, "<i4", 4, offset=16)
    return np.memmap(p, "<f4", "r", 32, (ns, nv, 3))


part = lambda k: (CO[k + "_V"].astype(float), CO[k + "_F"])
kit = lambda k: (KIT[k + "|V"], KIT[k + "|F"])
names = [str(n) for n in BK["names"]]
CA = {n: pc2(n) for n in names if not DN.rig(n)}
SU, SF = pc2("Suit")[:, :len(G["S"])], G["F"]                  # since v18 the points of the refined sleeves come after the first ones
REG, S_ = G["reg"], G["S"]
arm = (REG == 2) | (REG == 3)


def join(ks, src):
    V, F, n = [], [], 0
    for k in ks:
        v, f = src(k)
        V.append(v)
        F.append(f + n)
        n += len(v)
    return np.concatenate(V), np.concatenate(F)


M0 = BK["hans"][0]
hloc = lambda k: (BK[k + "|V"].astype(float), BK[k + "|F"])        # rigid parts are stored in the frame of their rig
HAN = join([n for n in names if n.startswith(("Hans_shell", "Hans_pad", "Hans_grip"))], hloc)
HSH = join([n for n in names if n.startswith("Hans_shell")], hloc)
rows = {}


def note(pair, limit, depth, frame, where, gap=None, cross=0):
    r = rows.setdefault(pair, dict(limit=limit, worst=0.0, frame=None, where=None, over=0, gap=9e9, gapframe=None, cross=0, crossframe=None))
    if depth > r["worst"]:
        r["worst"], r["frame"], r["where"] = round(float(depth), 3), int(frame), np.round(where, 3).tolist()
    r["over"] += int(depth > limit + 1e-6)
    if gap is not None and gap < r["gap"]:
        r["gap"], r["gapframe"] = round(float(gap), 2), int(frame)
    if cross > r["cross"]:
        r["cross"], r["crossframe"] = int(cross), int(frame)


def inside(pair, limit, fr, P, B, world=lambda q: q, rmax=.05):
    """vertices P inside closed part B"""
    d, q, _ = B.dist(P, rmax)
    i = d.argmin()
    note(pair, limit, max(-d[i], 0) * 1000, fr, world(P[i][None])[0], gap=max(d[i], 0) * 1000)
    return d


def main():
    t0 = time.time()
    seat, cons, wheel = Mesh(*part("seat")), Mesh(*part("console")), Mesh(*part("wheel"))
    dash, roof, cage, door = Mesh(*part("dash")), Mesh(*part("headliner")), Mesh(*part("cage")), Mesh(*part("door"))
    pad = {s: Mesh(*part("paddle_" + s)) for s in "RL"}
    hans, hsh = Mesh(*HAN), Mesh(*HSH)
    helv = np.concatenate([kit("helmet_shell")[0]] + [kit(k)[0] for k in KIT["names"] if str(k).startswith(("ped_rear_2020", "visor_axis"))])
    hels = Mesh(*kit("helmet_shell"), closed=False)
    clips = np.concatenate([kit(f"hans_fastener_{s}")[0] for s in "RL"])
    suit = Mesh(SU[0], SF, closed=False)
    straps = [n for n in names if n.startswith("Belt_") and "sub" not in n]
    belt = {n: Mesh(CA[n][0], BK[n + "|F"]) for n in straps}
    c, M = HD.C, HD.M
    VISF = DF.visible_faces(G)
    E_s = edges(SF[VISF])
    torso = ~arm
    leg = REG > 3
    elbow = {s: arm & (REG == r) & (S_ > .17) & (S_ < .37) for s, r in (("R", 2), ("L", 3))}
    coil = "Lead_coil"
    fist = {s: np.where(HA[s + "_w"] < .02)[0] for s in "RL"}
    moving = {s: np.where(HA[s + "_g"] > .97)[0] for s in "RL"}
    still = {}
    for s in "RL":                                              # the hand without the two moving fingers, to test them against
        f = HA[s + "_f"]
        still[s] = f[(HA[s + "_g"][f] < .02).all(1)]
    own = "Glove_R" in CA                                      # False: the gloves come as finished caches from elsewhere, only the sleeve in the gauntlet is tested here
    rest = {s: Mesh(CA[f"Glove_{s}"][0], still[s]) for s in "RL"} if own else {}
    vis = S_ < DF.SLEEVE_END
    mid = {}
    kz = KIT["helmet_shell|V"][:, 2].min() + .055
    E_h = edges(SF[VISF & (~arm)[SF].all(1)])
    for t in range(0, NFR, STEP):
        fr = t + 1
        X = SU[t].astype(float)
        H, Y = BK["helmet"][t], BK["hans"][t]
        suit.move(X)
        yw = lambda q: ap(Y, q)
        # ---- suit against the car
        inside("suit / seat", 1.0, fr, X[~arm | vis], seat)
        d, q, _ = cons.dist(X[vis | ~arm], .05)
        i = np.abs(d).argmin()
        note("suit / console", 0.0, 0, fr, X[0], gap=abs(d[i]) * 1000 if abs(d[i]) < 1 else None, cross=int((cons.cross(X[E_s[:, 0]], X[E_s[:, 1]]) >= 0).sum()))
        for s in "RL":
            P = X[elbow[s]]
            for nm, me in (("console", cons), ("seat", seat), ("door", door)):
                d, q, _ = me.dist(P, .30)
                i = np.abs(d).argmin()
                note(f"elbow {s} / {nm}", 0.0, 1.0 if abs(d[i]) < .0003 else 0, fr, P[i], gap=abs(d[i]) * 1000 if abs(d[i]) < 1 else None)
        Rw = rot(M[:, 2], np.radians(TEL["steer_deg"][min(t, len(TEL) - 1)]))
        tow = lambda q: (q - c) @ Rw + c                        # into the frame of the turned wheel
        inside("thighs / wheel", 0.0, fr, tow(X[leg]), wheel, rmax=.2)
        inside("suit / wheel", 0.0, fr, tow(X[arm & vis]), wheel, rmax=.2)
        inside("thighs / dash", 0.0, fr, X[leg], dash, rmax=.2)
        # ---- belts, restraint
        Xh = inv(Y, X)
        near = (np.abs(Xh) < .24).all(1)
        inside("suit / HANS", 1.0, fr, Xh[near], hans, yw)
        # cloth that lies ON the restraint instead of under it: nothing of the yoke above, something of it close below
        foot = np.where(near & torso & (np.abs(Xh[:, 0]) > .064) & (np.abs(Xh[:, 0]) < .128) & (Xh[:, 1] > -.05) & (Xh[:, 1] < .150))[0]
        up, dn = hans.cross(Xh[foot], Xh[foot] + [0, 0, .08]), hans.cross(Xh[foot], Xh[foot] - [0, 0, .05])
        on = (up < 0) & (dn >= 0)
        note("suit / HANS", 1.0, float(dn[on].max() * 1000) if on.any() else 0, fr, X[foot[on][dn[on].argmax()]] if on.any() else X[0], cross=int(on.sum()))
        for n in straps:
            v = CA[n][t].astype(float)
            nv = len(v) // 2
            mv = (v[:nv] + v[nv:]) / 2
            if n not in mid:
                gf = BK[n + "|F"]
                gf = gf[(gf < nv).all(1)]
                mid[n] = (gf, Mesh(mv, gf, False))
            gf, gm = mid[n]
            gm.move(mv)
            lo, hi = v.min(0) - .015, v.max(0) + .015
            k = np.where((torso if n.startswith("Belt_sho") else (torso | leg)) & (X > lo).all(1) & (X < hi).all(1))[0]
            Gd = TK["belt_" + n[5:]][t].astype(float)              # cloth threads that pass through the webbing, by place along the strap
            gv, gf2 = BL.tri(Gd)
            ms = Mesh(gv, gf2, False)
            x = ms.cross(X[E_s[:, 0]], X[E_s[:, 1]])
            c_ = np.where(x >= 0)[0]
            if len(c_):
                e_ = X[E_s[c_, 1]] - X[E_s[c_, 0]]
                p_ = X[E_s[c_, 0]] + e_ / np.linalg.norm(e_, axis=1, keepdims=True) * x[c_][:, None]
                u_ = np.argmin(np.linalg.norm(p_[:, None] - Gd.mean(1)[None], axis=2), 1) / (len(Gd) - 1)
            else:
                u_ = np.zeros(0)
            if n.startswith("Belt_sho"):
                note("suit / shoulder straps", 0.0, 0, fr, X[0], cross=len(c_))
            else:
                note("suit / lap belt, front half", 0.0, 0, fr, X[0], cross=int((u_ > .5).sum()))
                note("suit / lap belt, behind the hip", 0.0, 0, fr, X[0], cross=int((u_ <= .5).sum()))
            inside("belts / HANS", 1.0, fr, inv(Y, v), hans, yw)
            inside("belts / seat", 1.0, fr, v[(v[:, 1] > -.16)], seat)
        # ---- helmet
        hv = ap(H, helv)
        inside("helmet / HANS", 0.0, fr, inv(Y, hv[::2]), hsh, yw)
        for nm, me in (("headliner", roof), ("cage", cage), ("seat", seat)):      # open surfaces: smallest distance either way, below 0.5 mm counts as contact
            d, q, _ = me.dist(hv, .12)
            i = np.abs(d).argmin()
            note("helmet / " + nm, 0.0, 1.0 if abs(d[i]) < .0005 else 0, fr, hv[i], gap=abs(d[i]) * 1000)
        b = inv(H, CA["Balaclava"][t].astype(float))
        b = b[b[:, 2] > kz]                                     # hood above the rim of the helmet: must stay inside the outer shell
        x = hels.cross(np.tile([0, .02, .20], (len(b), 1)), b)      # seen from the middle of the head no point of the hood lies beyond a shell wall
        d = np.abs(hels.dist(b, .05)[0])
        note("balaclava / helmet shell", 0.0, 0, fr, b[0], gap=float(d.min()) * 1000, cross=int((x >= 0).sum()))
        Xc = inv(H, X)
        x = hels.cross(Xc[E_h[:, 0]], Xc[E_h[:, 1]])
        d, q, f = suit.dist(hv[::3], .06)
        note("helmet / suit", 1.0, 0, fr, hv[0], gap=float(np.abs(d).min()) * 1000, cross=int((x >= 0).sum()))
        # ---- hands
        for s in "RL":
            if own:
                g = CA[f"Glove_{s}"][t].astype(float)
                d = inside(f"glove {s} / wheel", 1.0, fr, tow(g[fist[s]]), wheel, rmax=.03)
                rest[s].move(g)
                inside("gloves / paddles", 1.0, fr, g[moving[s]], pad[s], rmax=.03)
            e, w = TK["elb" + s][t], TK["wri" + s][t]
            a = (e - w) / np.linalg.norm(e - w)
            m = arm & (REG == (2 if s == "R" else 3)) & (S_ > .38) & vis
            PW = HD.path()
            rad, hem = HD.cuff()
            q, tt, ph, rr = HD.around(X[m], w, a) if PW is None else HD.around_hand(X[m], w, a, HD.upright(PW["H_" + s][t]))
            k = (tt > (.034 if PW is None else PW["cuff_t"][0])) & (tt < hem - .001)
            if k.any():                                         # sleeve inside the glove cuff: must stay within its inner face
                over = rr[k] - rad(tt[k], ph[k])
                i = over.argmax()
                note("sleeve / glove cuff", 1.0, max(over[i], 0) * 1000, fr, X[m][k][i], gap=max(-over[(tt[k] > hem - .012)].min(), 0) * 1000 if (tt[k] > hem - .012).any() else None)
        # ---- lead, epaulettes, tether
        for n in ("Lead_coil", "Lead_plug", "Lead_mid", "Lead_thin"):
            v = CA[n][t].astype(float)
            inside("lead / seat", 0.0, fr, v, seat)
            d, q, f = suit.dist(v, .02)
            i = np.where(np.abs(d) < .02, d, 9).argmin()
            note("lead / suit", 1.0, max(-d[i], 0) * 1000 if abs(d[i]) < .02 else 0, fr, v[i])
        for n, lab in (("Collar", "collar"), ("Collar_tab", "collar"), ("Balaclava", "hood")):
            v = CA[n][t].astype(float)
            if n == "Balaclava":
                v = v[inv(H, v)[:, 2] < kz]
            inside(lab + " / HANS", 1.0, fr, inv(Y, v), hans, yw)
        th = CA["Lead_thin"][t].reshape(-1, 10, 3).mean(1).astype(float)      # centre line of the thin lead: never through a strap, the restraint or the cloth
        for b in straps:
            if b.startswith("Belt_sho"):
                belt[b].move(CA[b][t].astype(float))
                note("thin lead / belts", 0.0, 0, fr, th[0], cross=int((belt[b].cross(th[:-1], th[1:]) >= 0).sum()))
        note("thin lead / suit", 0.0, 0, fr, th[0], cross=int((suit.cross(th[:-1], th[1:]) >= 0).sum()))
        for n in ("Lead_coil", "Lead_plug"):
            inside("lead / HANS", 0.0, fr, inv(Y, CA[n][t].astype(float)), hans, yw)
        cl = CA["Lead_coil"][t].reshape(-1, 9, 3).mean(1).astype(float)
        x = seat.cross(cl[:-1], cl[1:])
        note("lead / seat", 0.0, 0, fr, cl[0], cross=int((x >= 0).sum()))
        for n in ("Epaulette_R", "Epaulette_L", "Flange_R", "Flange_L"):
            v = CA[n][t].astype(float)
            inside("shoulder panels / HANS", 1.0, fr, inv(Y, v), hans, yw)
            for b in straps[:]:
                if b.startswith("Belt_sho"):
                    inside("shoulder panels / belts", 1.0, fr, v, belt[b])
        inside("tether / HANS", 1.0, fr, inv(Y, CA["Tether"][t].astype(float)), hsh, yw)
        d, q, f = hels.dist(inv(H, CA["Tether"][t].astype(float)), .03)
        i = np.where(np.abs(d) < .03, d, 9).argmin()
        note("tether / helmet", 1.0, max(-d[i], 0) * 1000 if abs(d[i]) < .03 else 0, fr, CA["Tether"][t][i])
        # ---- cloth pushed right through a thin wall: edges that cross it
        k = torso[E_s].all(1)
        A, B_ = X[E_s[k, 0]], X[E_s[k, 1]]
        note("suit / seat", 1.0, 0, fr, X[0], cross=int((seat.cross(A, B_) >= 0).sum()))
        if t % 100 == 0:
            print("checked", fr, round(time.time() - t0, 1), "s", flush=True)
    json.dump(rows, open(f"driver/check_{VER}.json", "w"), indent=1, default=float)
    print(f"{'pair':28s} {'limit':>5s} {'worst mm':>9s} {'frame':>6s} {'frames over':>11s} {'min gap mm':>10s} {'frame':>6s} {'edges through':>13s}  where")
    for k, r in rows.items():
        g = "-" if r["gap"] > 8e3 else (">" if r["gap"] >= 8999 else "") + str(r["gap"])
        print(f"{k:28s} {r['limit']:5.1f} {r['worst']:9.2f} {str(r['frame']):>6s} {r['over']:11d} {g:>10s} {str(r['gapframe']):>6s} {r['cross']:13d}  {r['where'] if r['worst'] > 0 else ''}")


if __name__ == "__main__":
    main()
