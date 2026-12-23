"""Gloves for all frames: python glove2_bake.py [out=out/driver_cache/v13] [frames=136,176] [npz=file]   needs tmp/g2_rest, g2_grip, g2_turn, g2_paddle .npz and driver/arm_path.npz (elbows, wrists, shake)"""
import numpy as np, sys, os, json; from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.expanduser("~/ring/r2py"))
import glove2_rig as R, glove2_lib as G; from driver_rig import rot, align; from scipy.ndimage import gaussian_filter1d; from scipy.spatial.transform import Rotation as Ro
a = dict(q.split("=", 1) for q in sys.argv[1:] if "=" in q); C = np.array([-0.3602, 0.4774, 0.7133]); SA = np.array([0, -0.964, 0.265])/np.linalg.norm([0, -0.964, 0.265]); M = np.stack([[1.0, 0, 0], np.cross(SA, [1.0, 0, 0]), SA], 1)
g = R.Rig(); K = dict(np.load("tmp/g2_grip.npz")); PSI, TILT = float(K["psi"]), float(K["tilt"]); Tn = dict(np.load("tmp/g2_turn.npz")); PD = dict(np.load("tmp/g2_paddle.npz")); A = dict(np.load(a.get("arm", "driver/arm_path.npz"))); st = A["steer"]; sh = A["shake"]; EV = json.load(open("data/events.json"))["shifts"]; tt = np.arange(len(st))/25.0; MIR = np.array([-1.0, 1, 1])
rg = np.random.default_rng(5); nz = gaussian_filter1d(rg.normal(size=(len(st) + 200, 2, 5)), 14, axis=0)[100:-100]; nz = nz/nz.std(0)                       # the grip lives: a degree or two, slowly
def frame(i):
    out = {}
    for j, s in enumerate("RL"):
        steer = float(st[i]); on, pull = (float(q[0]) for q in G.shift_state(tt[i:i+1], EV, "right" if s == "R" else "left")); turn = float(np.interp(steer, Tn[s][:, 0], Tn[s][:, 1])) + G.ROLL_SHIFT*on; x = np.array([np.interp(turn, K["turns"], K["x"][:, q]) for q in range(22)]); d = x[:3]*1e-3
        ang = {k: np.array(x[3 + 4*q:7 + 4*q]) for q, k in enumerate(R.FG)}; ang["thumb"] = np.array(x[19:22])
        for q, k in enumerate(R.FG): ang[k][[0, 2, 3]] += np.radians([.8, 1.6, 1.0])*nz[i, j, q]
        if on > 0:
            e = min((q for q, ev in enumerate(EV) if ev["paddle"] == ("right" if s == "R" else "left")), key=lambda q: abs(EV[q]["t"] - tt[i])); clear = np.sin(np.pi*np.clip(on, 0, 1))*np.radians(-30)          # on the way they lift off to get round the edge of the blade
            for q, k in enumerate(("index", "middle")): t0, t1 = PD[f"{e}_touch"][q], PD[f"{e}_pull"][q]; ang[k] = ang[k]*(1 - on) + (t0*(1 - pull) + t1*pull)*on; ang[k][0] += clear
            for k, w in (("ring", .30), ("little", .16)): ang[k][[0, 2]] += np.radians([-7, -12])*on*w*2                     # the neighbours ease a little too
        X = R.seat(g.skin({k: tuple(v) for k, v in ang.items()}), d[0], d[1], d[2], PSI, TILT, turn); w = R.seat(g.wrist, d[0], d[1], d[2], PSI, TILT, turn); u = R.seat_dir(-g.axis, PSI, TILT, turn)
        if s == "L": X, w, u = X*MIR, w*MIR, u*MIR
        Q = rot(M[:, 2], np.radians(steer)) @ M; X, w, u = X @ Q.T + C + sh[i], Q @ w + C + sh[i], Q @ u; f = A["wri_" + s][i] - A["elb_" + s][i]; f /= np.linalg.norm(f); X += A["wri_" + s][i] - w; w = A["wri_" + s][i]
        rv = Ro.from_matrix(align(u, f)).as_rotvec(); an = np.linalg.norm(rv); ax = rv/(an + 1e-12); t = (an*g.W[:, 1])[:, None]; r = X - w; X = w + r*np.cos(t) + np.cross(ax, r)*np.sin(t) + ax*(r @ ax)[:, None]*(1 - np.cos(t)); out[s] = X.astype("<f4"); out["bend" + s] = np.degrees(an)
    return out
if __name__ == "__main__":
    fr = [int(q) - 1 for q in a["frames"].split(",")] if "frames" in a else list(range(len(st)))
    with ProcessPoolExecutor(8) as ex: O = list(ex.map(frame, fr, chunksize=4))
    b = np.array([[o["bendR"], o["bendL"]] for o in O]); print("bend R", b[:, 0].round(1).tolist()[::max(1, len(b)//12)], "L", b[:, 1].round(1).tolist()[::max(1, len(b)//12)])
    if "npz" in a: [np.savez(a["npz"].replace(".npz", f"_{i+1}.npz"), R_v=o["R"], L_v=o["L"], R_f=g.f, L_f=g.f[:, ::-1]) for i, o in zip(fr, O)]; print("npz for", [i + 1 for i in fr])
    else:
        import struct; d = a.get("out", "out/driver_cache/v13"); os.makedirs(d, exist_ok=True); n = len(g.v)
        for s in "RL":
            V = np.stack([o[s] for o in O]); assert np.isfinite(V).all(); q = f"{d}/DRV_Glove_{s}.pc2"; open(q + ".t", "wb").write(b"POINTCACHE2\0" + struct.pack("<iiffi", 1, n, HEAD[0], HEAD[1], len(O)) + V.tobytes()) if False else None
            old = open(a.get("head", "out/driver_cache/v12/DRV_Glove_R_full.pc2"), "rb").read(32); h = bytearray(old); h[16:20] = struct.pack("<i", n); h[28:32] = struct.pack("<i", len(O)); os.path.exists(q) and os.remove(q); open(q, "wb").write(bytes(h) + V.tobytes()); step = np.linalg.norm(np.diff(V, axis=0), axis=2)*1000; print(s, q, os.path.getsize(q), "fastest point mm per frame", step.max().round(1), "at frame", int(step.max(1).argmax()) + 1)
        np.savez("tmp/g2_first.npz", R=O[0]["R"], L=O[0]["L"])
