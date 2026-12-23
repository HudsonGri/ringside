"""Vehicle dynamics for both cars on the surveyed road -> out/telemetry.csv (25 fps) + out/anim.npz (8 sub-samples per frame, world frame).
usage: dynamics.py [s_start] [frames]"""
import numpy as np, os, sys
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import lsq_linear
from scipy.signal import lfilter, butter, filtfilt
R = os.path.expanduser("~/ring"); OD = os.environ.get("OUTD", R + "/out"); S0 = float(sys.argv[1]) if len(sys.argv) > 1 else 3440.0; NF = int(sys.argv[2]) if len(sys.argv) > 2 else 350
FPS, SUB = 25, 8; g = 9.81; rng = np.random.default_rng(7)
tp = R + "/geo/track.npz"
if os.path.exists(tp):
    T = np.load(tp); s, x, y, z = T["s"], T["x"], T["y"], T["z_smooth"]; bank = T["bank_smooth"]; crown = T["crown"]; bump = T["z_fine"] - T["z_smooth"]
    wl, wr = gaussian_filter1d(T["half_l"], 40), gaussian_filter1d(T["half_r"], 40); src = "track.npz"
else:
    D = np.load(R + "/geo/ring_line.npz"); m = (D["S"] >= 3200) & (D["S"] <= 4500); q = D["S"][m]; s = np.arange(3250, 4450, .25)
    x = np.interp(s, q, gaussian_filter1d(D["X"][m], 3)) - 352500; y = np.interp(s, q, gaussian_filter1d(D["Y"][m], 3)) - 5580800; z = np.interp(s, q, gaussian_filter1d(D["Z"][m], 4)) - 450
    x, y, z = (gaussian_filter1d(a, 40) for a in (x, y, z)); bank = crown = bump = 0*s; wl = wr = 0*s + 4.0; src = "OSM fallback"
ds = np.gradient(s); tx, ty = np.gradient(x, s), np.gradient(y, s); L_ = np.hypot(tx, ty); tx, ty = tx/L_, ty/L_; nx, ny = -ty, tx      # n = left normal
def curv(X, Y):
    a, b = np.gradient(X), np.gradient(Y); c, d = np.gradient(a), np.gradient(b); return (a*d - b*c) / np.maximum((a*a + b*b)**1.5, 1e-9)
CLIP = (4214.0, 17.0, .50)                                        # the follower rides the left kerb at the flick: centre s, sigma, metres further left than the ideal line
def racing_line(half, smooth, seed_off=0.0, clip=False):
    k = np.arange(0, len(s), 12); X, Y, NX, NY = x[k], y[k], nx[k], ny[k]; n = len(k); h = 3.0
    D2 = (np.diag(-2*np.ones(n)) + np.diag(np.ones(n-1), 1) + np.diag(np.ones(n-1), -1))[1:-1] / h**2
    A = np.r_[D2 * NX, D2 * NY, smooth * np.eye(n)]; b = np.r_[-D2 @ X, -D2 @ Y, smooth * seed_off * np.ones(n)]
    r = lsq_linear(A, b, bounds=(-np.maximum(wr[k] - half, .05), np.maximum(wl[k] - half, .05))).x
    r = gaussian_filter1d(CubicSpline(s[k], r)(s), 24); return r + (CLIP[2]*np.exp(-.5*((s - CLIP[0])/CLIP[1])**2) if clip else 0)
CLA = 1.35                                                      # downforce area, m2
def speed(kap, mu, mass, power, cda, vmax, v_exit, a_brake):
    c = .5*1.2*CLA/mass; v = np.sqrt(np.minimum(mu * g * 1.05 / np.maximum(abs(kap) - mu*c, 1e-5), vmax**2)); gr = np.gradient(z, s)
    for i in range(1, len(s)):
        ay = v[i-1]**2 * abs(kap[i-1]); G_ = mu*(g + c*v[i-1]**2); av = max(0, G_**2 - ay**2)**.5; drive = min(power / (mass * v[i-1]), .55*av)
        a = drive - .5*1.2*cda*v[i-1]**2/mass - g*gr[i-1] - .12; v[i] = min(v[i], np.sqrt(max(v[i-1]**2 + 2*a*.25, 25)))
    for i in range(len(s)-2, -1, -1):
        ay = v[i+1]**2 * abs(kap[i+1]); G_ = mu*(g + c*v[i+1]**2); av = max(.12*mu*g, max(0, G_**2 - ay**2)**.5) * a_brake
        a = av + .5*1.2*cda*v[i+1]**2/mass + g*gr[i+1]; v[i] = min(v[i], np.sqrt(v[i+1]**2 + 2*a*.25))
    return v
def car(half, smooth, off, mu, mass, power, cda, vinit, clip=False):
    r = racing_line(half, smooth, off, clip); X, Y = x + nx*r, y + ny*r; kap = gaussian_filter1d(curv(X, Y), 16); i0 = np.searchsorted(s, max(S0 - 170, 3251))
    v = speed(kap, mu, mass, power, cda, 78.0, 30, .92); v[:i0] = np.minimum(v[:i0], vinit); v = np.minimum(v, speed_from(v, i0, vinit, kap, mu, mass, power, cda)); v = gaussian_filter1d(v, 10)
    return dict(r=r, X=X, Y=Y, Z=z + r*np.tan(bank) + crown*r*r, k=kap, v=v)
def speed_from(v, i0, vinit, kap, mu, mass, power, cda):
    u = v.copy(); u[i0] = min(vinit, v[i0]); gr = np.gradient(z, s)
    for i in range(i0+1, len(s)):
        a = min(power/(mass*u[i-1]), .5*mu*g) - .5*1.2*cda*u[i-1]**2/mass - g*gr[i-1] - .12; u[i] = min(v[i], np.sqrt(u[i-1]**2 + 2*a*.25))
    return u
# ---------- the moment: the Porsche runs wide out of the compression, drops its right wheels in the grass, slides, catches it
SL = dict(s0=4016., s1=4096., s2=4198., r=-4.02, yaw=(8.6, 4104., 13.), yaw2=(-4.8, 4133., 11.), yaw3=(1.6, 4155., 9.))
def smooth(a, b, q): u = np.clip((q - a)/(b - a), 0, 1); return u*u*u*(u*(6*u - 15) + 10)
def slide_w(q): return smooth(SL["s0"], SL["s1"], q) * (1 - smooth(SL["s1"] + 3, SL["s2"], q))
def slide_yaw(q): return np.radians(sum(a*np.exp(-.5*((q - c)/w)**2) for a, c, w in (SL["yaw"], SL["yaw2"], SL["yaw3"])))       # + = nose left, tail to the right
E = car(1.22, .0012, 0.0, 1.27, 1690, 545e3, 1.02, 52.0, clip=True)      # Aventador SVJ + driver
P = car(1.12, .0016, .10, 1.28, 1500, 355e3, .95, 53.2)      # 991 GT3 RS
PRE = 2 * FPS * SUB; dt = 1 / (FPS * SUB); t = (np.arange(NF * SUB + 1 + 2*PRE) - PRE) * dt     # 2 s pre/post roll, trimmed on save
print("lead line before the slide:", {int(q): round(float(np.interp(q, s, P["r"])), 2) for q in range(4000, 4200, 20)})
P["r"] = P["r"]*(1 - slide_w(s)) + SL["r"]*slide_w(s); P["X"], P["Y"] = x + nx*P["r"], y + ny*P["r"]; P["Z"] = z + P["r"]*np.tan(bank) + crown*np.minimum(P["r"]**2, 14)
EW = smooth(3978, 4086, s) * (1 - smooth(4106, 4192, s)); E["r"] = E["r"] - 1.75*EW; E["X"], E["Y"] = x + nx*E["r"], y + ny*E["r"]; E["Z"] = z + E["r"]*np.tan(bank) + crown*E["r"]**2                # we run wide in its tracks, so the slide is in clear view and the dirt comes at us
E["k"] = gaussian_filter1d(curv(E["X"], E["Y"]), 16)                # steering, roll and lateral g follow the new line; speed stays
print("our line:", {int(q): round(float(np.interp(q, s, E["r"])), 2) for q in range(3980, 4220, 20)})
cap = E["v"].copy(); ic = np.searchsorted(s, 4079.)
for i in range(ic + 1, len(s)): cap[i] = np.sqrt(max(cap[i-1]**2 - 2*(.42*g)*.25*min(1, (s[i] - 4079)/14), 200)) if s[i] < 4120 else E["v"][i]
E["v"] = gaussian_filter1d(np.minimum(E["v"], cap), 6)                                                                             # and lift: 0.2 s after the grass flies
def integrate(C, s0):
    q = np.empty(len(t)); q[0] = s0
    for i in range(1, len(t)): q[i] = q[i-1] + dt * np.interp(q[i-1], s, C["v"])
    return q
S_ = S0
for _ in range(6): se = integrate(E, S_); S_ += S0 - se[PRE]      # start early enough to be at S0 when t = 0
# The follower is the limiting car: the Porsche keeps a time gap that breathes, so the distance closes under braking.
gap_t = .150 + .022*np.sin(2*np.pi*t/7.3 + .6) + .012*np.sin(2*np.pi*t/3.1 + 2)
ve = np.interp(se, s, E["v"]); GAP0 = 1.1                     # metres centre-to-centre beyond the time gap (half lengths overlap handled below)
sp = se + 4.9 + GAP0 + gap_t * ve * .55
tg = float(np.interp(SL["s1"], sp, t)); sp = sp - 3.3*np.exp(-.5*((t - tg - .62)/.42)**2) + 1.2*np.exp(-.5*((t - tg - 2.3)/.6)**2); sp = sp + 5.6*(1 - smooth(.6, 5.4, t)) + 6.0*smooth(12.55, 15.3, t)                    # we reel it in from further back, and after the slide it gets away a little: twice its tracks lie open in front of us
sp = gaussian_filter1d(sp, 30, mode="nearest")
def rough(q, seed, amp):                                       # road roughness as a function of distance (ISO 8608 A/B like)
    r = np.random.default_rng(seed); xs = np.arange(0, 1400, .1); n = r.standard_normal(len(xs)); lo = lfilter([1], [1, -.9992], n); lo -= gaussian_filter1d(lo, 300); hi = gaussian_filter1d(r.standard_normal(len(xs)), 3)
    f = lo/lo.std() + .35*hi/hi.std(); return amp * np.interp(q - 3250, xs, f)
def osc(u, f, zeta):                                           # 2nd-order body mode driven by u
    w = 2*np.pi*f; o = np.zeros_like(u); v = 0.0
    for i in range(1, len(u)): a = w*w*(u[i] - o[i-1]) - 2*zeta*w*v; v += a*dt; o[i] = o[i-1] + v*dt
    return o
def road(u, f, zeta, thru=1.0, tyre=15.0):                       # body response to the ROAD: through the springs and, for sharp edges, straight through the dampers
    b_, a_ = butter(2, tyre/(FPS*SUB/2)); u = lfilter(b_, a_, u - u[0]) + u[0]; ud = np.gradient(u, dt); w = 2*np.pi*f; o = np.empty_like(u); o[0] = u[0]; v = 0.0
    for i in range(1, len(u)): a = w*w*(u[i] - o[i-1]) + 2*zeta*w*(thru*ud[i] - v); v += a*dt; o[i] = o[i-1] + v*dt
    return o
def body(C, q, seed, fh, roll_g, pitch_g, h):
    X, Y, Z = (np.interp(q, s, C[k]) for k in "XYZ"); v = np.gradient(q, dt); ax = gaussian_filter1d(np.gradient(gaussian_filter1d(v, 12), dt), 10); kap = np.interp(q, s, C["k"]); ay = v*v*kap
    zs = gaussian_filter1d(C["Z"], 8); az = gaussian_filter1d(np.interp(q, s, np.gradient(np.gradient(zs, s), s)) * v*v, 6)
    hx, hy = np.interp(q, s, np.gradient(C["X"], s)), np.interp(q, s, np.gradient(C["Y"], s)); yaw = np.unwrap(np.arctan2(hy, hx)) - np.pi/2
    grade = np.arctan(np.interp(q, s, gaussian_filter1d(np.gradient(C["Z"], s), 8))); bk = np.interp(q, s, bank)
    def kerbz(qq, side):                                        # riding the paver kerb: 28 mm step with ramps, plus paver chatter
        if side < 0: return 0*qq
        c = np.interp(qq, s, wl) - np.interp(qq, s, C["r"]) - 1.02; on = 1/(1 + np.exp(np.clip((c + .06)/.02, -50, 50))) * ((qq > 4196) & (qq < 4232)); return on * (.028 + .005*np.sin(2*np.pi*qq/.62) + .004*np.sin(2*np.pi*qq/1.9))
    def wheel(dq, side): return kerbz(q + dq, side) + np.interp(q + dq, s, bump) + rough(q + dq, seed + (5 if side > 0 else 0), .0021)      # surveyed bumps + sub-metre texture the scan cannot see
    if C is P:                                                  # right wheels on wet grass: rough, and about 5 cm lower than the asphalt
        base_wheel = wheel
        def wheel(dq, side):
            u = base_wheel(dq, side); qq = q + dq; off = np.clip((-(np.interp(qq, s, C["r"]) + side*.77) - 4.38)/.10, 0, 1); return u + off*(-.048 + rough(qq, 77 + (side > 0), .021))
    fl_, fr_, rl_, rr_ = wheel(1.35, 1), wheel(1.35, -1), wheel(-1.35, 1), wheel(-1.35, -1); rf, rr, rl = (fl_ + fr_)/2, (rl_ + rr_)/2, (fl_ + rl_ - fr_ - rr_)/2
    heave = osc(-az/g*.016, fh, .32) + road((rf + rr)/2, fh*1.4, .46); pitch = osc(-ax/g*pitch_g, fh*1.12, .30) + road((rr - rf)/2.7, fh*1.5, .44); roll = osc(ay/g*roll_g, fh*1.05, .30) + road(rl/1.7, fh*1.45, .42)   # +roll = leans to the right in a left-hander
    return dict(x=X, y=Y, z=Z, yaw=yaw, grade=grade, bank=bk, heave=heave, pitch=pitch, roll=roll, v=v, ax=ax/g, ay=ay/g, az=az/g + np.gradient(np.gradient(gaussian_filter1d(heave, 3), dt), dt)/g, k=kap)
be, bp = body(E, se, 3, 2.35, np.radians(1.25), np.radians(.85), .45), body(P, sp, 21, 2.2, np.radians(1.5), np.radians(1.05), .46)
corr = gaussian_filter1d(rng.standard_normal(len(t)), 18); corr /= corr.std(); fast = gaussian_filter1d(rng.standard_normal(len(t)), 5); fast /= fast.std()
steer = np.degrees(2.70*be["k"] + .0042*be["ay"]) * 13.0 + corr*1.1*np.clip(abs(be["ay"]) + .35, 0, 1.4) + fast*.35       # + = left
steer = gaussian_filter1d(np.interp(t + .07, t, steer), 6)
def gears(v, ax, ratios, final, rt, up, down):
    G = np.zeros(len(v), int); rpm = np.zeros(len(v)); gi = next(i for i in range(len(ratios)) if v[0]/(2*np.pi*rt)*60*ratios[i]*final < up*.93); last = -9.
    for i in range(len(v)):
        r = v[i]/(2*np.pi*rt)*60*ratios[gi]*final
        if r > up and gi < len(ratios)-1 and t[i]-last > .35: gi += 1; last = t[i]
        elif ax[i] < -.25 and gi > 1 and t[i]-last > .28 and v[i]/(2*np.pi*rt)*60*ratios[gi-1]*final < down: gi -= 1; last = t[i]
        G[i] = gi+1; rpm[i] = v[i]/(2*np.pi*rt)*60*ratios[gi]*final
    return G, gaussian_filter1d(rpm, 4)
Ge, re_ = gears(be["v"], be["ax"], [3.909, 2.438, 1.810, 1.458, 1.185, .967, .844], 3.05, .354, 8350, 8100)
Gp, rp_ = gears(bp["v"], bp["ax"], [3.75, 2.38, 1.72, 1.34, 1.11, .96, .84], 3.97, .350, 8600, 8300)
def pedals(b, mass, power, cda):
    need = b["ax"]*g + .5*1.2*cda*b["v"]**2/mass + g*np.sin(b["grade"]) + .12; th = np.clip(need / (power/(mass*b["v"])), 0, 1); br = np.clip(-need/(1.25*g) - .02, 0, 1)
    return gaussian_filter1d(np.where(br > .04, 0, th), 5), gaussian_filter1d(br, 5)
the, bre = pedals(be, 1690, 545e3, 1.02); thp, brp = pedals(bp, 1500, 355e3, .95)
def bp_(f0, f1): return filtfilt(*butter(2, [f0/(FPS*SUB/2), f1/(FPS*SUB/2)], "band"), rng.standard_normal(len(t)))
def mixb():                                                     # measured on real onboard: ~35% 2-6 Hz, ~45% above 6 Hz, a little slow drift
    a, b_, c_ = bp_(.25, 1.6), bp_(2, 6), bp_(6, 32); q = .35*a/a.std() + .62*b_/b_.std() + .70*c_/c_.std(); return q/q.std()
vib = np.stack([mixb() for _ in range(6)])
grass = np.stack([np.clip((-(np.interp(sp + dq, s, P["r"]) - .77*np.cos(slide_yaw(sp)) + (dq*np.sin(-slide_yaw(sp)) if True else 0)) - 4.38)/.10, 0, 1) for dq in (1.225, -1.225)])      # front right, rear right
load = .55 + .30*np.clip(be["v"]/60, 0, 1.2) + .45*gaussian_filter1d(np.clip(abs(be["az"]), 0, 1.5), 8)
def contact(C, q, L2, B2):                                      # wheel plane of the lead car on the visible surface (z_fine), so its tyres never float or sink
    zf = T["z_fine"] if src == "track.npz" else z; r = np.interp(q, s, C["r"])
    W4 = {(a, b): np.interp(q + a*L2, s, zf) + (r + b*B2)*np.tan(np.interp(q + a*L2, s, bank)) + np.interp(q + a*L2, s, crown)*(r + b*B2)**2 for a in (1, -1) for b in (1, -1)}
    m = lambda f_: gaussian_filter1d(np.mean([W4[k] for k in W4 if f_(k)], 0), 2)
    return dict(wz=m(lambda k: 1), wgrade=np.arctan((m(lambda k: k[0] == 1) - m(lambda k: k[0] == -1))/(2*L2)), wbank=np.arctan((m(lambda k: k[1] == 1) - m(lambda k: k[1] == -1))/(2*B2)))
bp["slide_yaw"] = slide_yaw(sp); bp["yaw"] = bp["yaw"] + bp["slide_yaw"]; bp["roll"] = bp["roll"] + .35*bp["slide_yaw"]; bp.update(contact(P, sp, 1.225, .77)); be.update(contact(E, se, 1.35, .85)); bp["spin"] = sp/.355; be["spin"] = se/.354
os.makedirs(OD, exist_ok=True); out = {f"ego_{k}": v for k, v in be.items()} | {f"lead_{k}": v for k, v in bp.items()}
dist = np.hypot(bp["x"] - be["x"], bp["y"] - be["y"])
wk = (T["half_l"] if src == "track.npz" else 0*s + 3.78); cl = np.interp(se, s, gaussian_filter1d(wk, 40)) - np.interp(se, s, E["r"]) - 1.02; onk = ((cl < -.04) & (se > 4196) & (se < 4232)).astype(float)
hit = gaussian_filter1d(onk, 1.5) + .8*gaussian_filter1d(lfilter([.06], [1, -.94], onk), 2); load = load*(1 + 1.5*np.clip(hit, 0, 1.2))      # the cage rings while the tyre is on the kerb and just after
W = slice(PRE, PRE + NF*SUB + 1); A = dict(steer=steer, ego_s=se, lead_s=sp, dist=dist, ego_throttle=the, ego_brake=bre, lead_throttle=thp, lead_brake=brp, ego_rpm=re_, lead_rpm=rp_, ego_gear=Ge, lead_gear=Gp, lead_grass_f=grass[0], lead_grass_r=grass[1], **out)
np.savez(OD + "/anim.npz", t=t[W], fps=FPS, sub=SUB, vib=(vib*load)[:, W], **{k: a[W] for k, a in A.items()})
f = np.arange(PRE, PRE + NF*SUB, SUB); cols = dict(t=t, speed_kmh=be["v"]*3.6, rpm=re_, gear=Ge, throttle=the, brake=bre, steer_deg=steer, ax=be["ax"], ay=be["ay"], az=be["az"], lead_rpm=rp_, lead_gear=Gp, lead_throttle=thp, lead_brake=brp, lead_dist=dist, lap_time=126.4 + t, s=se)
with open(OD + "/telemetry.csv", "w") as o:
    o.write(",".join(cols) + "\n"); [o.write(",".join(f"{c[i]:.5g}" if k != "gear" else str(c[i]) for k, c in cols.items()) + "\n") for i in f]
import json
tw = t[W]; ge = Ge[W]; sh = [(round(float(tw[i]), 3), int(ge[i-1]), int(ge[i])) for i in range(1, len(tw)) if ge[i] != ge[i-1]]; gr = grass.max(0)[W] > .5; on = tw[gr]
kb = tw[(onk[W] > .5)]; ev = dict(fps=FPS, frames=NF, shifts=[dict(t=a, frm=b_, to=c_, paddle="right" if c_ > b_ else "left") for a, b_, c_ in sh], kerb=[float(kb[0]), float(kb[-1])] if len(kb) else None, lead_grass=[float(on[0]), float(on[-1])] if len(on) else None,
    dirt_hits=[round(float(on[0]) + d, 3) for d in (.33, .41, .47, .55, .62, .66, .78, .90, 1.04, 1.21)] if len(on) else [], bug_hits=[1.92, 4.64, 7.36, 9.08, 14.72])
json.dump(ev, open(OD + "/events.json", "w"), indent=1); print("EVENTS", json.dumps(ev))
print("min line radius ego by 100 m:", [(int(a), round(1/abs(E["k"][(s >= a) & (s < a+100)]).max())) for a in range(3400, 4400, 100)])
print("source", src, "| s", se[0], "->", round(se[-1], 1), "| offsets ego", E["r"].min().round(2), E["r"].max().round(2))
for i in f[::25]: print(f"t{t[i]:5.1f} s{se[i]:7.1f} {be['v'][i]*3.6:5.0f} km/h g{Ge[i]} {re_[i]:5.0f}rpm th{the[i]:.2f} br{bre[i]:.2f} ax{be['ax'][i]:5.2f} ay{be['ay'][i]:5.2f} az{be['az'][i]:5.2f} steer{steer[i]:6.1f} gap{dist[i]:5.1f} lead g{Gp[i]} br{brp[i]:.2f} roll{np.degrees(be['roll'][i]):5.2f} pitch{np.degrees(be['pitch'][i]):5.2f} heave{be['heave'][i]*1000:5.0f}mm")
