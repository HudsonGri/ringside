"""How both hands roll on the rim over the steering angle, so that the real wrist of the scan meets our arm with the least bend -> tmp/g2_turn.npz; and driver/wrist_path.npz for the suit (425 frames, without the shake)."""
import numpy as np, sys, os; sys.path.insert(0, "scripts"); sys.path.insert(0, "r2py")
import glove2_rig as R, glove2_lib as G, driver_hand as HD; from driver_rig import rot; from scipy.optimize import minimize
g = R.Rig(); K = np.load("tmp/g2_grip.npz"); PSI, TILT = float(K["psi"]), float(K["tilt"]); z = np.load("driver/track.npz"); st = z["steer"]; UA, FA = .262, .259; MIR = np.diag([-1.0, 1, 1]); ang = lambda a, b: np.degrees(np.arccos(np.clip(a @ b/np.linalg.norm(a)/np.linalg.norm(b), -1, 1)))
def shift(turn): return np.array([np.interp(turn, K["turns"], K["x"][:, i]) for i in range(3)])*1e-3
def wrist(s, steer, turn):                                         # car frame, no shake: wrist joint, direction wrist -> elbow of the scan, hand frame
    d = shift(turn); m = MIR if s == "L" else np.eye(3); Rs = rot(HD.M[:, 2], np.radians(steer)) @ HD.M @ m; w = R.seat(g.wrist, d[0], d[1], d[2], PSI, TILT, turn); u = R.seat_dir(g.axis, PSI, TILT, turn); zf = -u; o = np.array([1.0, 0, 0]); y = o - zf*(zf @ o); y /= np.linalg.norm(y); H = np.stack([np.cross(y, zf), y, zf], 1); return Rs @ w + HD.C, Rs @ u, Rs @ H @ m
def elbow(sh, wc, sw, side):
    d = wc - sh; L = np.linalg.norm(d); u = d/L; x = (UA**2 - FA**2 + L*L)/(2*L); r = np.sqrt(max(UA**2 - x*x, 0)); dn = np.array([0, 0, -1.0]); dn -= u*(dn @ u); dn /= np.linalg.norm(dn); ri = np.cross(dn, u); ri *= np.sign(ri[0])*(1 if side == "R" else -1); return sh + u*x + r*(np.cos(sw)*dn + np.sin(sw)*ri)
grid = np.arange(-34, 35, 2.0); out = {}; ROLL = ([-34, -20, -8, 0, 8, 20, 34], [13, 12, 8, 2, -5, -10, -12])          # a hand rolls on the rim a little, not a lot: the wrist takes the rest
for s in "RL":
    sh = (z["sho" + s] - z["shake"]).mean(0); T = []
    for q in grid:
        roll = float(np.interp(q if s == "R" else -q, *ROLL)); w, u, _ = wrist(s, q, roll); r = min((((lambda b: b*b + .10*(sw - 16)**2)(ang(u, elbow(sh, w, np.radians(sw), s) - w)), sw) for sw in np.arange(6, 34, 1.0))); e = elbow(sh, w, np.radians(r[1]), s); T.append((q, roll, r[1], ang(u, e - w), e[0] - sh[0]))
    T = np.array(T); k = np.exp(-.5*(np.arange(-3, 4)/1.5)**2); k /= k.sum(); T[:, 1] = np.convolve(np.pad(T[:, 1], 3, "edge"), k, "valid"); out[s] = T; print(s, "shoulder", sh.round(3)); [print("   steer %+.0f roll %+.0f elbow swing %.0f bend left %.0f elbow beside shoulder cm %+.1f" % (a, b, c, d, e*100)) for a, b, c, d, e in T[1::4]]
np.savez("tmp/g2_turn.npz", R=out["R"], L=out["L"])
import json; EV = json.load(open("data/events.json"))["shifts"]; P = {}
for s in "RL":
    t = np.interp(st, out[s][:, 0], out[s][:, 1]) + G.ROLL_SHIFT*G.shift_state(z["t"], EV, "right" if s == "R" else "left")[0]; q = [wrist(s, float(a), float(b)) for a, b in zip(st, t)]; P["wri_" + s], P["fore_" + s], P["H_" + s] = (np.array([x[i] for x in q]) for i in range(3)); P["turn_" + s] = t
# inner radius of the cuff round the forearm axis, by angle from the x column (thumb side) to the y column (back of the hand)
_, u0, H0 = None, None, None; w = g.wrist; ax = g.axis; zf = -ax; o = R.G.rod([0, 0, 1], G.AN) @ np.array([1.0, 0, 0]); y = o - zf*(zf @ o); y /= np.linalg.norm(y); x = np.cross(y, zf); q = g.v - w; T = (q @ ax)*1000; rad = q - np.outer(q @ ax, ax); r = np.linalg.norm(rad, axis=1)*1000; ph = np.degrees(np.arctan2(rad @ y, rad @ x)) % 360; N = g.normals(g.v); inn = (N*rad).sum(1) < 0
ct = np.arange(46, float(g.D["hem"]) - 1, 4.0); cr = np.zeros((len(ct), 36))
for i, t in enumerate(ct):
    for j in range(36): m = inn & (abs(T - t) < 3) & (np.abs((ph - j*10 + 180) % 360 - 180) < 7); cr[i, j] = np.median(r[m]) if m.sum() > 2 else np.nan
for j in range(36): v = cr[:, j]; ok = np.isfinite(v); cr[:, j] = np.interp(ct, ct[ok], v[ok]) if ok.any() else np.nan
print("cuff inner radius mm at", ct[[0, 3, -1]], ":", np.nanmin(cr[[0, 3, -1]], 1).round(1), "to", np.nanmax(cr[[0, 3, -1]], 1).round(1), "missing", int(np.isnan(cr).sum())); np.savez("driver/wrist_path.npz", cuff_t=ct/1000, cuff_r=cr/1000, hem=float(g.D["hem"])/1000, steer=st, **P); print("wrist path frame 136 R", P["wri_R"][135].round(3), "towards the elbow", P["fore_R"][135].round(3), "roll", P["turn_R"][135].round(1), "L", P["wri_L"][135].round(3), P["fore_L"][135].round(3))
