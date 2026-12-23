# A season of use on top of the finished paint. Executed at the end of helmet_design.py. Writes COAT, DIRT and USE = (dust film, finger grease, stuck dirt).
COAT = np.ones(n, np.float32); DIRT = (.20 + .35*(1 - smooth(16, 27, z))).astype(np.float32); DUST, OIL, MUCK = (np.zeros(n, np.float32) for _ in range(3)); rng = np.random.default_rng(5)
mesh_ = np.load(W_ + "/mesh.npz", allow_pickle=True); Vm, Tm, Om, Mm = mesh_["V"], mesh_["tri"], mesh_["obj"].astype(str), mesh_["mat"].astype(str)
def cloud(sel, sp=.10):                                            # points all over the part, so distance is to its surface and not to its vertices
    A_, B_, C_ = Vm[Tm[sel]].transpose(1, 0, 2); e_ = np.max([np.linalg.norm(p - q, axis=1) for p, q in ((A_, B_), (B_, C_), (C_, A_))], axis=0); k_ = np.clip(np.ceil(e_/sp), 1, 14).astype(int); o_ = []
    for q in np.unique(k_):
        m_ = k_ == q; o_ += [A_[m_]*(1 - (i + j)/q) + B_[m_]*(i/q) + C_[m_]*(j/q) for i in range(q + 1) for j in range(q + 1 - i)]
    return np.concatenate(o_)
def near(sel, lim=1.6): d_, _ = cKDTree(cloud(sel)).query(P, distance_upper_bound=lim, workers=-1); return np.where(np.isfinite(d_), d_, lim).astype(np.float32)
hw = np.isin(Om, [o for o in np.unique(Om) if o.startswith(("cooling", "colling", "ped_ear", "ped_top", "front_spoiler", "visor_axis", "visor_stop", "visor_water", "padding_screw", "hans_conn", "airIntakes"))]); d_hw, d_rb, d_sp = near(hw), near((Mm == "rubberMat")), near(Om == "ped_rear_2020"); d_sp[part == 1] = 1.6
# ---- dust: settles on what faces up, packs into every joint, wiped thin in arcs by a glove
low, mid = noise(P, .16, 31, 3), noise(P, .9, 32, 3); up = smooth(.15, .95, N[:, 2]); wipe = smooth(.42, .62, noise(np.c_[y*.9 + z*.5, z*.18 - y*.1, ax*.2], .55, 33, 2))
pack = .40*np.exp(-d_hw/.14) + .30*np.exp(-d_rb/.16) + .34*np.exp(-d_sp/.13); DUST += (.004 + .042*up*(.2 + 1.1*low)*(1 - .7*wipe) + pack*np.clip(1.9*mid - .45, 0, 1.3)).astype(np.float32)
vents = Vm[np.unique(Tm[np.isin(Om, [o for o in np.unique(Om) if o.startswith(("cooling", "colling"))])])]; dv, iv_ = cKDTree(vents).query(P, distance_upper_bound=3.5, workers=-1); ok = np.isfinite(dv) & shell; dy_ = np.zeros(n, np.float32); dy_[ok] = P[ok, 1] - vents[iv_[ok], 1]
DUST += (np.exp(-np.where(ok, dv, 9)/.9)*smooth(-.1, .5, dy_)*.06*(.5 + mid)).astype(np.float32); DUST *= np.where(part == 2, .6, 1)                       # streaks behind the vents
# ---- finger grease: where hands really go. Visor edge and lock, chin bar, both sides of the crown when it is put on
def print_at(yz, sx_, ang, L_=1.05, W_f=.72, smear=0.0, k_=1.0, parts=(0, 1, 2, 3)):
    s_ = np.flatnonzero((np.sign(P[:, 0]) == sx_) & (np.abs(y - yz[0]) < 5) & (np.abs(z - yz[1]) < 5) & np.isin(part, parts)); a_ = np.radians(ang); u0, v0 = y[s_] - yz[0], z[s_] - yz[1]; u1, v1 = u0*np.cos(a_) + v0*np.sin(a_), -u0*np.sin(a_) + v0*np.cos(a_)
    if smear: u1 = np.where(u1 > 0, np.maximum(u1 - smear, 0) + np.minimum(u1, smear)*.12, u1)
    r1 = np.sqrt((u1/L_)**2 + (v1/W_f)**2) + .22*(mid[s_] - .5); m_ = 1 - smooth(.72, 1.0, r1); rd = np.hypot(u1*.9 + .25, v1*1.25) + .10*np.sin(3.1*v1 + 1.7*u1); aa = np.clip((.058/S.cm[s_] - 1.9)/1.8, 0, 1); rid = .5 + .5*np.sin(2*np.pi*rd/.058)*aa; OIL[s_] = np.maximum(OIL[s_], k_*m_*(.45 + .55*rid)*(.7 + .6*(low[s_] - .3)))
for yz, sx_, ang, sm, k_ in (((-13.4, 21.0), -1, 38, 1.6, .85), ((-14.9, 21.4), -1, 42, 1.1, .75), ((-11.6, 20.9), -1, 30, 0, .6), ((-16.6, 21.6), -1, 50, .6, .5), ((-10.6, 21.6), 1, 25, 1.4, .9), ((-12.2, 21.2), 1, 36, 1.0, .8), ((-8.6, 21.0), 1, 15, 0, .7)): print_at(yz, sx_, ang, smear=sm, k_=k_)
for yz, ang, k_ in (((-15.2, 13.6), 75, .5), ((-13.7, 13.3), 80, .5), ((-12.2, 13.2), 84, .45), ((6.8, 24.9), 60, .30), ((8.4, 24.4), 66, .28), ((1.2, 36.9), 20, .26), ((2.9, 37.8), 24, .24)):
    for sx_ in (-1, 1): print_at((yz[0] + .3*sx_, yz[1]), sx_, ang + 6*sx_, k_=k_, parts=(0,))
OIL += (.10*smooth(.55, .8, low)*(z < 24)).astype(np.float32)
# ---- stone chips on forehead and chin: clear fractured white, primer grey, now and then through to carbon
lead = np.flatnonzero(shell & (N[:, 1] < -.30) & ((z > 31.5) | (z < 21))); kd = cKDTree(P[lead]); pr = np.clip(-N[lead, 1], 0, 1)**1.5; pts = P[rng.choice(lead, 104, p=pr/pr.sum())]
for j, p_ in enumerate(pts):
    r_ = rng.uniform(.012, .032) if j > 13 else rng.uniform(.042, .085); q3 = lead[kd.query_ball_point(p_, r_*4 + .1)]
    if not len(q3): continue
    dx = P[q3] - p_; th_ = np.arctan2(dx[:, 2], dx[:, 0]); d_ = np.linalg.norm(dx, axis=1)*(1 + .10*np.sin(2*th_ + 9*p_[0]) + .12*np.sin(5*th_ + 5*p_[1]) + .10*np.sin(8*th_ + 7*p_[2]) + .07*np.sin(13*th_ + j)); aa_ = S.cm[q3]*1.1
    ring_, core = np.clip(.5 - (d_ - r_*1.45)/aa_, 0, 1), np.clip(.5 - (d_ - r_)/aa_, 0, 1); deep = j % 4 == 0
    C[q3] += (np.array([.52, .51, .50]) - C[q3])*(ring_*.32)[:, None]; C[q3] += ((np.array([.030, .029, .028]) if deep else np.array([.26, .25, .24])) - C[q3])*core[:, None]; M[q3] *= 1 - ring_*.8; R[q3] += (.72 - R[q3])*ring_; COAT[q3] *= 1 - core; H[q3] -= .38*core
# ---- dead midges: a dark crumb and a dried, pale smear dragged up and back
lead = np.flatnonzero(((part == 3) & (N[:, 1] < -.35) & (y < -9.5)) | (shell & (N[:, 1] < -.35) & (z > 32)) | (st & (N[:, 1] < -.3))); kd = cKDTree(P[lead])
for j, p_ in enumerate(P[rng.choice(lead, 15)]):
    r_ = rng.uniform(.035, .075); L_ = rng.uniform(.25, .75); q3 = lead[kd.query_ball_point(p_, L_*1.5 + .2)]; nn = N[q3].mean(0); nn /= np.linalg.norm(nn); d0 = np.array([rng.normal(0, .25), .45, 1.0]); d0 -= nn*(d0 @ nn); d0 /= np.linalg.norm(d0); d1 = np.cross(nn, d0); dx = P[q3] - p_; u1, v1 = dx @ d0, dx @ d1
    body = np.clip(1.2 - np.hypot(u1/(r_*1.5), v1/r_) + .5*(noise(P[q3], 14, 40) - .5), 0, 1); leg = np.clip(1 - np.abs(v1 - .35*u1*np.sin(9*u1 + j))/.018, 0, 1)*(np.abs(u1) < r_*3.2)*.55; tail = np.clip(1 - np.abs(v1)/(.05 + .16*np.clip(u1/L_, 0, 1)**.6), 0, 1)*smooth(-.03, .04, u1)*(1 - smooth(.35, 1, u1/L_))*(.25 + .75*noise(np.c_[u1*2.2, v1*11, u1*0 + j], 2.5, 41, 2)); m1 = np.clip(tail*.55, 0, 1)
    C[q3] += (np.array([.36, .30, .13]) - C[q3])*m1[:, None]; m2 = np.clip(np.maximum(body, leg), 0, 1); C[q3] += (np.array([.022, .016, .011]) - C[q3])*m2[:, None]; m3 = np.maximum(m1, m2); MUCK[q3] = np.maximum(MUCK[q3], m3); k3 = part[q3] != 3; M[q3[k3]] *= 1 - m3[k3]; R[q3] += (.62 - R[q3])*m3; COAT[q3] *= 1 - .85*m3; H[q3] += .30*m2
# ---- paint rubbed at the bottom rim where it is set down, and a dull halo round the tether posts
rim = np.exp(-d_rb/.10)*(z < 14)*smooth(.52, .70, noise(P, 3.0, 50, 3)); C += (np.array([.24, .235, .23]) - C)*(rim*.55)[:, None].astype(np.float32); R += (.6 - R)*rim.astype(np.float32)*.7; M *= 1 - rim.astype(np.float32)*.6
USE = np.stack([np.clip(DUST, 0, 1), np.clip(OIL, 0, 1), np.clip(MUCK, 0, 1)], 1)
