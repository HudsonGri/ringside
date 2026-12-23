"""The performance: telemetry + events -> per-frame state of head, torso, shoulders, arms, eyes and fingers (all offsets from the still pose).
python driver_act.py  -> prints a summary, writes renders/drv/act.png. Spring models run at 200 Hz on data/{telemetry.csv,anim.npz,events.json,glass_hits.json}."""
import json
import numpy as np

HZ = 200


def spring(target, f, z, force=0.0, x0=None):
    """second-order follow: natural frequency f (Hz, scalar or array), damping ratio z"""
    n = len(target)
    f = np.broadcast_to(np.asarray(f, float), (n,))
    force = np.broadcast_to(np.asarray(force, float), (n,))
    x = np.empty(n)
    p, v = (target[0] if x0 is None else x0), 0.0
    h = 1 / HZ / 2
    for i in range(n):
        w = 2 * np.pi * f[i]
        for _ in range(2):
            v += (w * w * (target[i] - p) - 2 * z * w * v + force[i]) * h
            p += v * h
        x[i] = p
    return x


def lag(x, tau):
    a = 1 - np.exp(-1 / (HZ * tau))
    y = np.empty_like(x)
    s = x[0]
    for i, q in enumerate(x):
        s += a * (q - s)
        y[i] = s
    return y


def band(x, lo, hi):
    F = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / HZ)
    g = 1 / (1 + (lo / np.maximum(f, 1e-6)) ** 6) / (1 + (f / hi) ** 6)
    y = np.fft.irfft(F * g, len(x))
    return y / (y.std() + 1e-12)


def pulse(T, t0, amp, dur):
    """half-sine acceleration burst"""
    q = (T - t0) / dur
    return np.where((q > 0) & (q < 1), amp * np.sin(np.pi * np.clip(q, 0, 1)), 0)


def env(T, a, b, up, down):
    s = lambda q: np.clip(q, 0, 1) ** 2 * (3 - 2 * np.clip(q, 0, 1))
    return s((T - a) / up) * (1 - s((T - b) / down))


def act(root="data"):
    d = np.genfromtxt(root + "/telemetry.csv", delimiter=",", names=True)
    a = np.load(root + "/anim.npz")
    e = json.load(open(root + "/events.json"))
    gh = json.load(open(root + "/glass_hits.json"))["hits"]
    nf = len(d)
    T = np.arange((nf - 1) * 8 + 1) / HZ
    I = lambda k: np.interp(T, d["t"], d[k])
    ax, ay, az, v = I("ax"), I("ay"), I("az"), I("speed_kmh") / 3.6
    vib = a["vib"][:, : len(T)]
    # road roughness felt in the seat: rides on speed, load and quick changes of vertical g
    rough = (v / 62) ** 1.2 * (1 + .9 * np.clip(az, 0, 2)) * (1 + 1.6 * lag(np.abs(np.gradient(lag(az, .02)) * HZ) / 6, .12))
    ker = e["kerb"]
    khits = np.arange(ker[0] + .005, ker[1], .058)
    grass = env(T, 11.0, 12.0, .10, .35)                        # loose dirt under our own wheels while we run wide
    rough = rough * (1 + .7 * grass)
    rough = 2.7 * np.tanh(rough / 2.7)
    on = env(T, ker[0] - .01, ker[1] + .02, .02, .10)
    bz = lambda k, lo, hi: band(vib[k], lo, hi)
    # ---------------------------------------------------------------- where the driver looks
    x, y = a["ego_x"][: len(T)], a["ego_y"][: len(T)]
    hd = np.unwrap(np.arctan2(np.gradient(y), np.gradient(x)))
    hd = lag(hd, .03)

    def bearing(px, py):
        b = np.arctan2(py - y, px - x) - hd
        return (b + np.pi) % (2 * np.pi) - np.pi

    ahead = 1.60                                              # seconds of road ahead: the apex, not the bonnet
    k_end = np.gradient(hd)[-40:].mean() * HZ                    # carry the last corner on past the end of the data
    n = int(ahead * HZ)
    tx = np.arange(1, n + 1) / HZ
    h2 = hd[-1] + k_end * tx
    xe = np.r_[x, x[-1] + np.cumsum(np.cos(h2)) * v[-1] / HZ]
    ye = np.r_[y, y[-1] + np.cumsum(np.sin(h2)) * v[-1] / HZ]
    apex = np.degrees(bearing(xe[n:], ye[n:]))
    lead = np.degrees(bearing(a["lead_x"][: len(T)], a["lead_y"][: len(T)]))
    startle = env(T, 11.02, 11.95, .07, .55)
    want = (1 - startle) * 1.45 * (.85 * apex + .15 * lead) + startle * 1.5 * lead
    want = np.clip(want, -30, 30)
    # eyes jump first (saccades), the head follows and overshoots a little
    step = np.round(want / 2.5) * 2.5
    eyes = lag(step, .035)
    yaw = spring(np.clip(eyes * .86, -22, 22), 1.35 + 1.9 * startle, .70)
    # ---------------------------------------------------------------- impulses
    dirt = sorted([h[0] for h in gh if h[3] > .006] + list(e["dirt_hits"]))
    r = np.random.default_rng(12)
    jolt_p, jolt_r, jolt_y, jolt_z, jolt_x = (np.zeros(len(T)) for _ in range(5))
    for t in dirt:                                             # clods on the glass right in front of the face
        k = r.uniform(.6, 1.0)
        jolt_p += pulse(T, t + .055, r.uniform(-.5, 1.0) * 620 * k, .05)
        jolt_r += pulse(T, t + .055, r.normal() * 420, .05)
        jolt_y += pulse(T, t + .055, r.normal() * 380, .06)
    for i, t in enumerate(khits):                              # left kerb: the seat kicks up and to the right
        k = (1.0, .8, .9, .6, .5)[min(i, 4)]
        jolt_z += pulse(T, t, 34 * k, .022)
        jolt_x += pulse(T, t, 15 * k, .024)
        jolt_p += pulse(T, t + .012, 5200 * k, .030)
        jolt_r += pulse(T, t, 1500 * k, .030)
    for s in e["shifts"]:
        q = -1 if s["to"] > s["frm"] else 1
        jolt_p += pulse(T, s["t"] + .02, 700 * q, .06)
    # ---------------------------------------------------------------- torso in belts and seat
    out = {}
    amp = .00120 * rough + .0010 * on
    brace = env(T, 11.14, 11.90, .10, .50)
    lim = lambda q, m: m * np.tanh(q / m)                      # soft stop: shell and six-point belts
    out["lean_x"] = lim(spring(.42 * ay, 2.7, .42, force=jolt_x * 9), .95) + .10 * rough * bz(0, 2.5, 11)       # 1 deg = 7 mm at the shoulder
    out["lean_y"] = lim(spring(-.60 * ax, 2.4, .45) - .55 * brace, 1.1) + .08 * rough * bz(1, 2.5, 11)
    amp = .00105 * rough + .0010 * on
    out["sink"] = lim(spring(.0030 * az, 3.6, .30, force=-jolt_z * .20), .0045) + amp * bz(2, 3, 12) + .0009 * np.sin(2 * np.pi * T / 3.7)
    out["shift_x"] = lim(spring(.0030 * ay, 3.0, .4, force=jolt_x * .16), .0055) + amp * .9 * bz(3, 3, 12)
    out["shift_y"] = lim(spring(-.0034 * ax, 2.8, .45), .0060) + amp * .6 * bz(4, 3, 12)
    # ---------------------------------------------------------------- head: 6.5 kg on a springy neck, tilts against g, chin drops under braking
    act_l = lag(ay, .28)
    out["head_roll"] = lim(spring(2.9 * ay - 8.6 * act_l - .10 * yaw, 2.1, .40, force=jolt_r), 11.0) + .30 * rough * bz(5, 2.5, 9)
    out["head_dx"] = lim(spring(.0190 * ay - .0520 * act_l, 2.0, .38, force=jolt_x * .75), .055) + .0009 * rough * bz(0, 2.5, 9)   # about 50 mm to the inside at 1.5 g
    bp = np.clip(-ax, 0, 2)
    out["head_pitch"] = spring(5.4 * bp - 1.6 * np.clip(ax, 0, 1) - 1.7 * lag(bp, .35) + 4.6 * np.clip(az, -1, 2) + 5.5 * brace, 2.2, .36, force=jolt_p) + .42 * rough * bz(4, 2.5, 10)
    out["head_dy"] = spring(.0185 * -ax - .013 * brace, 2.0, .42) + .0006 * rough * bz(1, 2.5, 9)
    out["head_dz"] = spring(-.0060 * az, 3.1, .28, force=jolt_z * .55) + .0010 * rough * bz(2, 2.5, 10)
    out["head_dy"] = np.clip(out["head_dy"], -.015, .040)
    out["sink"] = np.maximum(out["sink"], -.0085)              # the belts hold him down
    out["head_dz"] = np.clip(out["head_dz"], -.020, .0125 + out["sink"])   # 23 mm of air under the lining: never more than 12.5 mm up
    out["head_yaw"] = yaw + .20 * rough * bz(3, 2.5, 8) + spring(np.zeros(len(T)), 2.4, .4, force=jolt_y)
    out["gaze_yaw"] = np.clip(eyes - yaw, -24, 24)
    out["gaze_pitch"] = -2.0 - .55 * (out["head_pitch"] - lag(out["head_pitch"], .4))
    # ---------------------------------------------------------------- shoulders and elbows
    st = I("steer_deg")
    out["clav_up"] = 4.0 * brace + 1.2 * spring(np.clip(-az, -1, 1), 3.0, .4) + .30 * rough * bz(2, 3, 11)
    out["swivel_R"] = 3.0 * brace - 1.2 * az + .45 * rough * bz(3, 2, 8)          # small: the posture over the steering angle comes from driver_arms.py
    out["swivel_L"] = 1.5 * brace - .8 * az + .30 * rough * bz(5, 2, 8)
    f = np.arange(nf) * 8
    S = {k: np.convolve(np.pad(q, 1, mode="edge"), [.25, .5, .25], "valid")[f] for k, q in out.items()}
    S["steer"], S["ax"], S["ay"], S["az"], S["v"], S["rough"] = (d["steer_deg"], d["ax"], d["ay"], d["az"], d["speed_kmh"] / 3.6, rough[f])
    S["kz"], S["kx"] = (np.convolve(q, np.ones(8) / 8, "same")[f] for q in (jolt_z, jolt_x))
    S["brace"], S["t"] = brace[f], d["t"]
    # ---------------------------------------------------------------- fingers on the paddles: per frame {side: (off the rim and on the blade 0..1, pull 0..1)}
    sm = lambda q: np.clip(q, 0, 1) ** 2 * (3 - 2 * np.clip(q, 0, 1))
    F = []
    for i in range(nf):
        o = {}
        for s in e["shifts"]:
            q = d["t"][i] - s["t"]
            if -.36 < q < .46:
                w = sm((q + .36) / .20) * (1 - sm((q - .10) / .34))       # on the blade by -0.16 s, back round the rim by +0.44 s
                p = sm((q + .12) / .12) * (1 - sm((q - .05) / .16))       # follows the 8 mm of paddle travel
                o["R" if s["paddle"] == "right" else "L"] = (float(w), float(p))
        F.append(o)
    from scipy.ndimage import gaussian_filter1d as g1
    r = np.random.default_rng(31)                              # between the shifts index and middle finger ease and take hold again, now and then
    idle = {q: np.clip(g1(r.normal(size=nf + 200), 6)[100:-100] / .16 - .9, 0, 1.6) * .16 for q in "RL"}
    for i in range(nf):
        for q in "RL":
            w, p = F[i].get(q, (0.0, 0.0))
            F[i][q] = (float(max(w, idle[q][i])), float(p))
    S["fingers"] = F
    # knees: the right one works throttle and brake, both swing with the side force and shiver with the floor
    ax_, ay_ = g1(np.asarray(d["ax"], float), 1.6), g1(np.asarray(d["ay"], float), 1.6)
    br, th = np.clip(-ax_ / .9, 0, 1), np.clip(ax_ / .35, 0, 1)
    slow, fast = (lambda sg: g1(r.normal(size=(nf + 80, 6)), sg, axis=0)[40:-40])(7), (lambda sg: g1(r.normal(size=(nf + 80, 6)), sg, axis=0)[40:-40])(.55)
    slow, fast = slow / slow.std(0), fast / fast.std(0)
    sh = (.0008 + .0007 * np.clip(rough[f], 0, 4))[:, None]
    S["knee_R"] = np.stack([.0040 * ay_ - .012 * br, -.007 * br + .003 * th, .010 * br - .005 * th], 1) + slow[:, :3] * [.0014, .0012, .0026] + fast[:, :3] * sh
    S["knee_R"][:, 0] = np.where(S["knee_R"][:, 0] > 0, .008 * np.tanh(S["knee_R"][:, 0] / .008), S["knee_R"][:, 0])      # the console is 30 mm away
    S["knee_L"] = np.stack([.0065 * ay_, 0 * ay_, .003 * np.abs(ay_)], 1) + slow[:, 3:] * [.0024, .0010, .0018] + fast[:, 3:] * sh
    S["apex"], S["leadb"] = apex[f], lead[f]
    # one vibration for the whole driver: the shell shakes torso, sleeves and (through wheel and column) the hands; the neck isolates the head, which gets half of what lies above 4-5 Hz
    from scipy.ndimage import gaussian_filter1d
    hf = lambda q: q - gaussian_filter1d(q, 1.0, mode="nearest")
    for k in ("head_dx", "head_dy", "head_dz", "head_pitch", "head_roll", "head_yaw"):
        S[k] = S[k] - .60 * (S[k] - gaussian_filter1d(S[k], 1.3, mode="nearest"))
    cap = lambda q, m: m * np.tanh(q / m)
    for k in ("shift_x", "shift_y", "sink"):
        h = hf(S[k])
        S[k] = S[k] - h + cap(1.45 * h, .0055)
    V = np.stack([hf(S["shift_x"]), hf(S["shift_y"]), -hf(S["sink"])], 1)
    S["head_dx"], S["head_dy"], S["head_dz"] = S["head_dx"] - .62 * V[:, 0], S["head_dy"] - .62 * V[:, 1], S["head_dz"] - .62 * V[:, 2]
    S["shake"] = cap(V * [.80, .55, .90], .0022)                           # wheel rim and hands, metres in car axes
    return S


def pose_args(S, i, base):
    """-> (st, P) for driver_pose.pose at frame i"""
    st = {k: float(S[k][i]) for k in ("lean_x", "lean_y", "sink", "head_pitch", "head_roll", "head_yaw", "head_dx", "head_dy", "head_dz")}
    P = dict(base)
    nx, ny = float(S["shift_x"][i]), float(S["shift_y"][i])
    P["neck"] = (base["neck"][0] + nx, base["neck"][1] + ny, base["neck"][2])
    P["head_c"] = (base["head_c"][0] + nx, base["head_c"][1] + ny, base["head_c"][2])
    both = lambda q: (q, q) if np.isscalar(q) else q
    P["clav_up"] = tuple(q + float(S["clav_up"][i]) for q in both(base["clav_up"]))
    P["swivel"] = (base["swivel"][0] + float(S["swivel_R"][i]), base["swivel"][1] + float(S["swivel_L"][i]))
    return st, P


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S = act()
    for k in ("lean_x", "lean_y", "sink", "shift_x", "shift_y", "head_pitch", "head_roll", "head_yaw", "head_dx", "head_dy", "head_dz", "gaze_yaw", "clav_up", "swivel_R", "rough"):
        q = S[k]
        print(f"{k:11s} min {q.min():8.4f} max {q.max():8.4f} frame-to-frame rms {np.diff(q).std():.4f}")
    t = S["t"]
    fig, ax = plt.subplots(5, 1, figsize=(17, 17), sharex=True)
    for a_, ks in zip(ax, (("head_yaw", "apex", "leadb", "gaze_yaw"), ("head_pitch", "head_roll", "lean_x", "lean_y"), ("head_dx", "head_dy", "head_dz"), ("sink", "shift_x", "shift_y"), ("steer", "rough", "brace"))):
        for k in ks:
            a_.plot(t, S[k] * (1000 if k in ("head_dx", "head_dy", "head_dz", "sink", "shift_x", "shift_y") else 1), label=k, lw=1.2)
        for q in (7.03, 9.665, 12.355, 15.575):
            a_.axvline(q, c="gray", lw=.6)
        a_.axvspan(13.52, 13.74, color="orange", alpha=.2)
        a_.axvspan(11.1, 11.9, color="red", alpha=.12)
        a_.legend(loc="upper left", ncol=4)
        a_.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig("renders/drv/act.png", dpi=62)
