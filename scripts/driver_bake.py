"""Performance -> caches. Reads driver/cloth_sim.npy + driver/track_sim.npz (the stiff cloth on the slow posture) and driver/track.npz (the full performance), all from driver_sim.py drive, lets the suit
ride on the bones (driver_ride.py), adds everything that rides on the driver, writes
out/driver_cache/<object>.pc2 (one per deforming object, constant topology, frame 1 = sample 0) and driver/bake.npz (topology, rig matrices).
python driver_bake.py"""
import os, struct, sys, time
import numpy as np
from multiprocessing import Pool
from scipy.sparse import coo_matrix, diags
from driver_rig import BN
import driver_extras as DE
import driver_fit as FT
import driver_names as DN

OUT = "out/driver_cache/" + (sys.argv[1] if len(sys.argv) > 1 else "v1") + "/"
_G = {}


def lap(F, n):
    i = np.r_[F[:, 0], F[:, 1], F[:, 2]]
    j = np.r_[F[:, 1], F[:, 2], F[:, 0]]
    A = coo_matrix((np.ones(len(i) * 2, np.float32), (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
    A.data[:] = 1
    return (diags(1 / np.asarray(A.sum(1)).ravel()) @ A).astype(np.float32).tocsr()


def knees(TR, G):
    """what the working knees add to the trouser legs: weights per point and leg"""
    sst = lambda a, b, x: np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1))
    k = (sst(.06, .42, G["S"]) * sst(.90, .52, G["S"])).astype(np.float32)
    return [(np.where((G["reg"] == reg) & (k > 0))[0], k, np.asarray(TR["knee_" + side], np.float32)) for reg, side in ((4, "R"), (5, "L"))]


def knee_add(X, KN, sign=1):
    for i, k, q in KN:
        X[:, i] += sign * k[i][None, :, None] * q[:, None]
    return X


def ride(TR, G):
    """stiff suit: the simulated cloth, seen from the bones it was simulated with, becomes one shape per posture (driver_ride.posture_shape) and rides on the bones of the full performance"""
    import driver_ride as DR
    z = np.load("driver/track_sim.npz")
    Ts, n = z["T"].astype(float), len(z["T"])
    g = {k: G[k] for k in ("X", "F", "S", "reg", "body", "bodyF")}
    L = lap(G["F"], len(G["X"]))
    ref = int(np.argmin(np.abs(z["steer"])))
    A = DR.Ride(Ts, g, L, Ts[ref])
    DR.run(A, "driver/cloth_sim.npy", SHM + "r.npy", "inv", n)
    r, rep = DR.posture_shape(np.load(SHM + "r.npy"), z["steer"])
    print("one shape per posture: cloth of the simulation differs from it by mm, median %.2f, 95 %% %.2f, lowest weight of a frame %.2f" % rep, flush=True)
    B = DR.Ride(TR["T"].astype(float), g, L, Ts[ref], C=A.C)
    np.save(SHM + "r.npy", r)
    DR.run(B, SHM + "r.npy", SHM + "x0.npy", "put", n)
    return knee_add(np.load(SHM + "x0.npy"), knees(TR, G)), B


def firm(X, B, KN, sigma):
    """what the finishing pass made changes slowly in the frame of the bones, nothing of it trembles on its own"""
    import driver_ride as DR
    n = len(X)
    np.save(SHM + "x0.npy", knee_add(X.copy(), KN, -1))
    DR.run(B, SHM + "x0.npy", SHM + "r.npy", "inv", n)
    np.save(SHM + "r.npy", DR.slow(np.load(SHM + "r.npy"), sigma))
    DR.run(B, SHM + "r.npy", SHM + "x0.npy", "put", n)
    return knee_add(np.load(SHM + "x0.npy"), KN)


def steady(R, sg, cuts=()):
    """cable centre lines calmed in time against the straight line between their held points"""
    from scipy.ndimage import gaussian_filter1d
    R = R.copy()
    e = [0, *cuts, R.shape[1] - 1]
    for a, b in zip(e[:-1], e[1:]):
        u = np.linspace(0, 1, b - a + 1)[None, :, None]
        q = (1 - u) * R[:, a:a + 1] + u * R[:, b:b + 1]
        R[:, a:b + 1] = q + gaussian_filter1d(R[:, a:b + 1] - q, sg, axis=0, mode="nearest")
    return R


def pc2(name, A):
    A = np.ascontiguousarray(A, np.float32)
    with open(OUT + name + ".pc2", "wb") as f:
        f.write(b"POINTCACHE2\0" + struct.pack("<iiffi", 1, A.shape[1], 0.0, 1.0, A.shape[0]))
        f.write(A.tobytes())


def state(i, gloves=False):
    TR, X = _G["TR"], _G["X"]
    import driver_hand as HD
    G = {"R": None, "L": None}
    if gloves and HD.path() is None:                          # with a wrist path the gloves come as finished caches
        G = {k: v + TR["shake"][i] for k, v in HD.fists(float(TR["steer"][i]), {s: TR["elb" + s][i] - TR["shake"][i] for s in "RL"}, _G["fingers"][i]).items()}
    return dict(X=X[i].astype(float), body=TR["body"][i], gR=G["R"], gL=G["L"], head=TR["T"][i][BN.index("head")], helmet=TR["helmet"][i], hans=TR["hans"][i],
                belts={k: TR["belt_" + k][i].astype(float) for k in _G["straps"]}, buckle=TR["buckle"][i], gaze=np.radians([np.clip(TR["gaze_yaw"][i] + TR["yaw_cut"][i], -26, 26), TR["gaze_pitch"][i]]),
                rope=(_G["R1"][i], _G["R2"][i]) if "R1" in _G else (None, None))


def one(i):
    o = _G["E"].eval(dict(state(i, True), first=i == 0))
    import driver_belts_mesh as BM
    for k, q in state(i)["belts"].items():
        o["Belt_" + k] = BM.solid_uv(q)
    return {k: v[0].astype(np.float32) for k, v in o.items() if not DN.rig(k)} if i else o


SHM = "/dev/shm/drv_"


def _slice(a):
    """finishing pass over a slice of frames, in a process of its own (each has its own GPU context)"""
    kind, lo, hi = a
    import driver_finish as DF
    import driver_folds
    import driver_sim as DS
    z = np.load("driver/track.npz")
    TR = {k: z[k] for k in z.files if k != "T"}
    fin, rep = DF.Finish(DS.garment()), []
    fin.live = driver_folds.Living(fin.g, TR)
    X, D = np.load(SHM + "x.npy", mmap_mode="r"), np.load(SHM + "d.npy", mmap_mode="r+")
    straps = [k for k in TR if k.startswith("belt_")]
    import driver_hand as HD
    p = HD.path()
    for i in range(lo, hi):
        if p is not None:
            fin.hand = {s: HD.upright(p["H_" + s][i]) for s in "RL"}
        arg = ({s: TR["elb" + s][i] for s in "RL"}, {s: TR["wri" + s][i] for s in "RL"}, TR["hans"][i], {k[5:]: TR[k][i].astype(float) for k in straps})
        x = X[i].astype(float)
        D[i] = (fin(x, *arg, TR["ay"][i], 0.0, rep, i, TR["body"][i]) if kind == "first" else fin.touch(x, *arg)) - x
    return rep


def _rope(which):
    """one of the two cables through all frames, in a process of its own"""
    z = np.load("driver/track.npz")
    TR = {k: z[k] for k in z.files}
    X = np.load(SHM + "x.npy", mmap_mode="r")
    E = DE.Extras(dict(bodyF=TR["bodyF"]))
    _G.update(TR=TR, X=X, E=E, straps=[k[5:] for k in TR if k.startswith("belt_")])
    st = state(0)
    r = E.default_ropes(st, E.lead_colliders(st))[which]
    out, rng, g0 = [r.x.copy()], np.random.default_rng(3 + which), np.array([0, 0, -9.81])
    for i in range(1, len(X)):
        st = state(i)
        E.lead_move(st)
        a, tb, T2, q, d = E.lead_ends(st)
        acc = np.array([TR["ay"][i] * 9.81, -TR["ax"][i] * 9.81, -9.81 * (1 + TR["az"][i])]) + rng.normal(size=3) * np.array([2.2, 2.2, 3.5]) * TR["rough"][i] + np.array([TR["kx"][i], 0, TR["kz"][i]])
        if which == 0:
            out.append(r.frame(a, tb, g0 + .7 * (acc - g0), sub=10, damp=24))
        else:
            out.append(r.frame(np.array([q + d * .070, q + d * .078]), E.SOCKET, g0 + .5 * (acc - g0), sub=10, damp=26))      # stiff cord, short free spans
    return np.array(out)


def main():
    from multiprocessing import get_context
    from scipy.ndimage import gaussian_filter1d
    t0 = time.time()
    lapse = lambda q: print(q, round(time.time() - t0, 1), flush=True)
    os.makedirs(OUT, exist_ok=True)
    z = np.load("driver/track.npz")
    TR = {k: z[k] for k in z.files}
    g = np.load("driver/garment.npz")
    X, B = ride(TR, g)
    KN, n = knees(TR, g), len(X)
    lapse("cloth on the bones")
    # finishing: folds, cuffs, nothing inside anything; corrections come and go softly so that nothing snaps from one frame to the next
    np.save(SHM + "d.npy", np.zeros_like(X))
    cut = np.linspace(0, n, 17).astype(int)
    with get_context("spawn").Pool(8) as p:
        for kind, sg in (("first", 1.0), ("second", 1.0)):
            np.save(SHM + "x.npy", X)
            rep = sum(p.map(_slice, [(kind, a, b) for a, b in zip(cut[:-1], cut[1:])], chunksize=1), [])
            X = X + gaussian_filter1d(np.load(SHM + "d.npy"), sg, axis=0, mode="nearest")
            if rep:
                print("finishing pass: largest correction mm", round(max(r[0] for r in rep), 1), "median of the per-frame largest", round(float(np.median([r[0] for r in rep])), 1), "verts moved over 1 mm, worst frame", max(r[1] for r in rep), flush=True)
            if kind == "first":
                X = firm(X, B, KN, 3.5)
            lapse(kind + " pass")
    import driver_act
    _G["fingers"] = driver_act.act()["fingers"]
    E = DE.Extras(dict(bodyF=TR["bodyF"]))
    _G.update(TR=TR, X=X, E=E, straps=[k[5:] for k in TR if k.startswith("belt_")])
    import driver_head as HE
    E.hd = HE.Head(E, FT.hans_mesh(), state(0))
    for i in range(n):                                         # the neck edge of the suit goes between the layers of the collar
        X[i] = E.hd.tuck(X[i].astype(float), TR["body"][i])
    np.save(SHM + "x.npy", X)
    with get_context("spawn").Pool(2) as p:
        R1, R2 = p.map(_rope, [0, 1], chunksize=1)
    _G["R1"], _G["R2"] = steady(R1, 1.2), steady(R2, 1.0, (28, 58))
    print("coil sway mm between the clips", (np.ptp(_G["R2"][:, 44], axis=0) * 1000).round(1), "at the edge", (np.ptp(_G["R2"][:, 22], axis=0) * 1000).round(1), flush=True)
    lapse("cables")
    for f in ("x.npy", "d.npy"):
        os.remove(SHM + f)
    first = one(0)
    names = list(first)
    rig = {"helmet": TR["helmet"], "hans": TR["hans"]}
    top = {}
    rigid = {}
    for k, (v, f, uv) in first.items():
        v = v.astype(np.float32)
        r = DN.rig(k)
        if r:                                                  # stored in the frame of its rig
            M = rig[r][0]
            v = ((v - M[:, 3]) @ M[:, :3]).astype(np.float32)
            rigid[k] = r
        top[k + "|V"], top[k + "|F"] = v, f
        if uv is not None:
            top[k + "|UV"] = uv
    deform = [k for k in names if k not in rigid]
    mem = {k: np.empty((n,) + first[k][0].shape, np.float32) for k in deform}
    with Pool(8) as p:
        for i, o in enumerate(p.imap(one, range(1, n), chunksize=6), 1):
            for k in deform:
                mem[k][i] = o[k]
            if i % 100 == 0:
                print("frame", i, round(time.time() - t0, 1), flush=True)
    for k in deform:
        mem[k][0] = first[k][0]
        bad = ~np.isfinite(mem[k]).all()
        pc2("DRV_" + k, mem[k])
        if bad:
            print("NON-FINITE", k)
    pc2("DRV_Suit", X)
    np.savez("driver/bake.npz", names=np.array(names), deform=np.array(deform), rigid=np.array([f"{k}:{r}" for k, r in rigid.items()]), suit=X[0], helmet=TR["helmet"], hans=TR["hans"], **top)
    tot = sum(os.path.getsize(OUT + f) for f in os.listdir(OUT)) / 1e9
    print("BAKED", len(deform) + 1, "caches", n, "frames", round(tot, 2), "GB in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
