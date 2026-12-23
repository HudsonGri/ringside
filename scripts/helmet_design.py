# The drawing. Executed inside helmet_maps.py: shapes back to front, exactly as a painter would mask them. 1 u = 7.9 mm. y: front - ... rear +, z up, x wearer's left +.
from scipy.spatial import cKDTree
KEY, GAP, PIN = .27, .17, .13                                    # black keyline, pearl gap, pinstripe (2.1 / 1.3 / 1.0 mm)
far = 60.0; below = lambda c_: [np.r_[c_, [(far, c_[-1, 1]), (far, -far), (-far, -far), (-far, c_[0, 1])]]]; above = lambda c_: [np.r_[c_, [(far, c_[-1, 1]), (far, far), (-far, far), (-far, c_[0, 1])]]]
side = lambda polys, w_=None: S.dist("side", polys, w_)
MK = {k: [np.array(p) for p in v] for k, v in json.load(open(W_ + "/marks.json")).items()}
WHITE = (np.array([.80, .80, .79]), 0.0, .30, 0.0); CARB = np.array([.020, .020, .022], np.float32); FL = .62; CARBON = (CARB, 0.0, .34, 0.0)
carbon = np.zeros(n, np.float32)
def put_(d, paint, h=0.0, bold=0.0, m=1.0):                        # lay a mark: decals and leaf stand a hair proud, and cut the carbon weave
    global carbon
    a_ = S.cov(d - bold)*m; lay(a_, paint, h=h); carbon = carbon*(1 - a_)
def bell(kind, o, ang, h, ink, ground, **k):
    f, l_, r_ = (S.local(kind, MK[q], o, ang, h, **k) for q in ("bell_field", "bell_black", "bell_red")); put_(f, ground); put_(l_, ink, .05); put_(r_, ink, .05)
def star(kind, o, ang, h, ink, ground, which="ast", **k): put_(S.local(kind, MK[which + "_field"], o, ang, h, **k), ink, .05); put_(S.local(kind, MK[which + ("_line" if which == "ast" else "")], o, ang, h, **k), ground)
flank = shell & (np.abs(N[:, 0]) > .25); behind = shell & (y > 6)
# ---------------------------------------------------------------- flow lines, side view
L1 = curve([(-23, 11.9), (-17, 12.8), (-11, 14.1), (-4, 15.1), (4, 15.9), (11, 17.2), (16, 19.0), (21, 21.6)])                       # top of the carbon
BL = curve([(-23, 13.2), (-16, 14.5), (-10, 15.75), (-4, 16.75), (4, 17.6), (11, 18.95), (16, 20.8), (21, 23.4)])                    # metal band, lower edge
BU = curve([(-23, 13.3), (-17.5, 14.6), (-12, 16.05), (-7, 17.75), (-2, 19.8), (3, 21.9), (8, 23.7), (13, 25.5), (17, 27.1), (21, 28.7)])   # metal band, upper edge
M1 = curve([(-23, 13.6), (-18.5, 14.6), (-13, 16.2), (-7, 18.35), (-2, 20.55), (3, 23.5), (8, 27.5), (12, 31.6), (15.9, 37.0)])        # candy swoosh, lower edge
M2 = curve([(-23, 16.0), (-17.6, 17.8), (-13, 19.2), (-8.6, 21.3), (-5, 23.5), (0, 25.9), (5, 28.7), (10, 32.1), (15.9, 37.05)])       # candy swoosh, upper edge
K1 = M2[52:] + [0, .40]; K2 = curve([(-4, 27.7), (0, 28.75), (5, 30.9), (10, 33.6), (15.9, 37.3)])                                     # leaf blade above it
B1 = curve([(-16, 30.7), (-9.5, 31.9), (-3.5, 34.0), (2.5, 36.1), (9.4, 38.3)]); B2 = curve([(-16, 28.2), (-8.4, 30.2), (-4.4, 32.4), (1.5, 35.1), (9.4, 38.3)])  # brow shard
d_can, d_mir, d_brow, d_car, d_band = side([between(M1, M2)]), side([between(K1, K2)]), side([between(B2, B1)]), side(below(L1)), side([between(BL, BU)])
up_, lo_ = lambda c_: PchipInterpolator(c_[:, 0], c_[:, 1], extrapolate=True), None; fBL, fBU, fM1, fL1 = (up_(c_) for c_ in (BL, BU, M1, L1))
flow = np.clip((y + 20)/36, 0, 1); cd = np.clip(flow*1.12 - .04, 0, 1)[:, None]; candy = (CANDY_LO*(1 - cd) + CANDY_HI*cd).astype(np.float32)
hair = noise(np.c_[y*.35 + z*.09, z*7.5 - y*2.0, ax*.2], 1.0, 3, 3)                                                                    # hairline brushing that follows the flow
# ---------------------------------------------------------------- pearl base: barely-there pearl speed lines on the dome
GHOST = (np.array([.80, .805, .815]), .10, .22, .35)
for k, (o, wd) in enumerate(((1.15, .42), (2.15, .30), (3.0, .20))):
    e = fn([(-16, .0), (-9, .55), (0, 1), (6, .8), (11, .0)])(y).clip(0, 1)*wd; dl = np.abs(d_brow - o - .06*(y + 8)*k) - e; lay(S.cov(dl)*(z > 30)*(side(above(B1)) < 0)*(e > .02), GHOST)
# the Nordschleife, ghosted into the pearl on the wearer's left of the crown (OpenStreetMap line, ODbL). Not on the film side, where it would read as a crack at that size
from shapely.geometry import LineString, Polygon as Pg
o_ = json.load(open(sys.argv[3] if len(sys.argv) > 3 else W_ + "/osm_all.json")); wy = {k: v for k, v in o_["ways"].items() if v[1].get("highway") == "raceway" and "Box" not in v[1].get("name", "") and "Sprint" not in v[1].get("name", "")}
st_ = {v[0][0]: k for k, v in wy.items()}; cur = next(k for k, v in wy.items() if v[1].get("name") == "Hatzenbach"); seq = []
while cur and cur not in seq: seq.append(cur); cur = st_.get(wy[cur][0][-1])
ll = np.array([o_["nodes"][q][:2] for k in seq for q in wy[k][0]], float); ll[:, 0] *= np.cos(np.radians(50.35)); ll -= (ll.max(0) + ll.min(0))/2; ll /= np.ptp(ll, axis=0).max(); ring = LineString(ll).simplify(.003).buffer(.021, cap_style="round").buffer(.012).buffer(-.012)
ring = [np.array(ring.exterior.coords)[:-1]] + [np.array(h_.coords)[:-1] for h_ in ring.interiors]
d_r = S.local("topfull", ring, (-6.9, -5.0), 0, 6.2, where=shell & (z > 33) & (P[:, 0] > 0)); lay(S.cov(d_r), SATIN)
# ---------------------------------------------------------------- crown stripe (top view)
u_, v_, _, _ = S.plane("top"); wst = fn([(-24, 2.7), (-17, 2.6), (-9, 2.4), (0, 1.95), (8, 1.2), (15.9, .45), (20, .2)])(v_).astype(np.float32); top = (z > 24) & shell; d_crown = np.where(top, ax - wst, 50)
crown = (CANDY_LO*.30 + CANDY_HI*.70).astype(np.float32); lay(S.cov(d_crown - KEY - GAP - PIN), CHROME, h=.05); lay(S.cov(d_crown - KEY - GAP), PEARL); lay(S.cov(d_crown - KEY), BLACK); lay(S.cov(d_crown), crown, 1.0, .25, FL)
lay(S.cov(ax - wst*.30)*top*(1 - smooth(4, 12, y)), crown*.55, 1.0, .25, FL)                                                           # darker core, fading out backwards
# ---------------------------------------------------------------- brow shard over the visor
lay(S.cov(d_brow - KEY - GAP - PIN)*shell, CHROME, h=.05); lay(S.cov(d_brow - KEY - GAP)*shell, PEARL); lay(S.cov(d_brow - KEY)*shell, BLACK); lay(S.cov(d_brow)*shell, candy, 1.0, .25, FL)
# ---------------------------------------------------------------- carbon chin insert, carbon base, and the candy line that rides on its edge
chin = S.cov(side([np.r_[M2[:70], [(M2[69, 0], 40), (-30, 40), (-30, M2[0, 1])]]]))*(y < -6.5)*(z < 25.5)*shell; lay(chin, CARBON); carbon = np.maximum(chin, S.cov(d_car)*shell).astype(np.float32); lay(S.cov(d_car)*shell, CARBON)
g = lambda a_, b_: S.band(d_car, a_, b_)*shell; lay(g(0, .24), CHROME, h=.05); lay(g(.24, .46), BLACK); lay(g(.46, 1.12), candy, 1.0, .25, FL); carbon *= 1 - g(0, 1.2)
# swept carbon blades let into the rear spoiler, chrome edged, and its gloss-black trailing face
ii = ((part == 1) | ((part == 0) & (y > 4) & (y < 9.6) & (ax > 6))) & (N[:, 2] > .20); inl = S.dist("top", [between(curve([(8.9, 5.6), (7.1, 9.2), (5.9, 12.2), (5.3, 15.6)], 60), curve([(8.9, 5.6), (9.0, 8.8), (8.9, 12.0), (8.6, 15.6)], 60))], where=ii)
lay(S.cov(inl - .20)*ii, CHROME, h=.05); lay(S.cov(inl)*ii, CARBON); carbon = np.maximum(carbon, S.cov(inl)*ii)
tr = (part == 1) & (N[:, 1] > .45) & (z > 34.2) & (y > 14.6); lay(tr.astype(np.float32), BLACK); carbon *= 1 - tr
# ---------------------------------------------------------------- satin-chrome band all the way round
lay(S.cov(d_band - KEY)*shell, BLACK); bb = S.cov(d_band)*shell
sat = np.array([.86, .865, .885], np.float32)*(1 - .10*(hair[:, None] - .5)); h2 = noise(np.c_[y*.22 + z*.06, z*3.1 - y*.83, ax*.2], 1.0, 13, 2); lay(bb, sat, 1.0, np.clip(.27 + .34*(hair - .5) + .16*(h2 - .5), .15, .5).astype(np.float32), .22, .06); H -= bb*(hair - .5)*.26; ANI += bb      # deep enough that even a sun glint breaks into lines
for k in range(3):                                                                                                                    # polished slashes cut into the satin
    w_ = .85 - .16*k; q0 = y - .62*(z - 23) - (17.0 - 1.75*k); sl_ = S.cov(np.abs(q0) - w_/2)*S.cov(d_band + .42)*shell; lay(sl_, np.array([.90, .90, .92], np.float32), 1.0, .075, .0, -.10)
lay(S.band(-d_band, -.02, .20)*bb, np.array([.91, .91, .93], np.float32), 1.0, .07, .0, .10)                                            # polished, raised bevel on both edges: a continuous glint line
# gold lines inside the metal; towards the chin they cross once and run out to a hair
ys = np.linspace(-15.2, 21, 90); t_x = smooth(-13.6, -6.0, ys); ga, gb = fBL(ys) + .30, fBU(ys) - .30; md, hf = (ga + gb)/2, (gb - ga)/2; sw = np.cos(np.pi*(1 - t_x)); pw = PIN*(.25 + .75*smooth(-15.2, -9, ys))
for sg in (-1, 1):
    c_ = md + sg*hf*np.where(ys < -6, sw, 1); lay(S.cov(side([np.r_[np.c_[ys, c_ + pw/2], np.c_[ys, c_ - pw/2][::-1]]]))*bb, GOLD, h=.08)
# ---------------------------------------------------------------- blade in silver leaf: laps, wrinkles, pinholes down to the red size
la, lb = y*.891 + z*.454, -y*.454 + z*.891; wv = noise(P, .9, 5) - .5; q1 = (la + .9*wv + .16*(noise(P, 5.0, 6) - .5))/5.4; ds = (q1 - np.floor(q1))*5.4; lap = 1 - smooth(.30, .42, ds); wr = np.clip(1 - np.abs(2*noise(np.c_[la*.7, lb*1.5, ax*.6], 2.1, 7, 3) - 1)*5.5, 0, 1)
hole = smooth(.86, .93, noise(P, 7.5, 9, 2) + .10*np.exp(-ds/.25)); dm = S.cov(d_mir)*shell; lay(S.cov(d_mir - KEY)*shell, BLACK)
lay(dm, np.array([.90, .895, .885], np.float32)*(1 - .07*lap[:, None]*.6 - .05*(np.mod(np.floor(q1), 2))[:, None]), 1.0, (.115 + .07*noise(P, 1.7, 11, 2) + .05*lap).astype(np.float32), .10, .05); H += dm*(.13*(wr - .3) + .06*lap); lay(dm*hole, np.array([.16, .016, .007], np.float32), .0, .45, .0)
lay(dm*smooth(4.0, 14.5, y)*.86, BLACK[0].astype(np.float32), .0, .30, .0)
# ---------------------------------------------------------------- free pinstripes in the white field behind the swoosh: two lines, one crossing
rear_ = shell & (y > -3)
for pts_, col_, w_ in (([(-1.6, 20.35), (4.5, 24.0), (10.5, 27.0), (17.5, 29.1), (19.6, 30.2)], CHROME, .15), ([(.6, 21.25), (5.5, 24.15), (10.0, 28.2), (13.0, 31.9), (15.2, 36.0)], (candy, 1.0, .25, FL), .17)): lay(S.cov(side(stroke(pts_, w_), rear_))*shell, col_, h=.05)
# ---------------------------------------------------------------- candy swoosh on top, with an airbrushed drop shadow and ghost chevrons
sh = np.exp(-np.clip(d_can - KEY, 0, 9)/.42)*(side(below(M1)) < .3)*(d_can > 0)*shell; lay(sh*.62, BLACK[0].astype(np.float32), .0, .30, .0)
lay(S.cov(d_can - KEY)*shell, BLACK); q_ = S.cov(d_can)*shell; t_ = (y*.80 + z*.60)/1.55; ch = np.abs(t_ - np.floor(t_) - .5)*2; gh = S.cov((ch - .5)*1.55*.5)*smooth(-7, 3, y)*(1 - smooth(9, 15, y))*S.cov(d_can + .45)
c2 = candy*(1 - .34*gh[:, None])*(.62 + .38*np.clip(-d_can/1.3, 0, 1)[:, None]**.8); lay(q_, c2, 1.0, (.25 + .10*gh).astype(np.float32), FL)
ys = np.linspace(-17.5, 15.6, 120); fM2 = up_(M2); pw = .11*smooth(-17.5, -9, ys)*(1 - .5*smooth(12, 15.6, ys)) + .006
for f_, s_ in ((fM1, 1), (fM2, -1)): c_ = f_(ys) + s_*.36*np.sqrt(1 + np.gradient(f_(ys), ys)**2); lay(S.cov(side([np.r_[np.c_[ys, c_ + pw/2], np.c_[ys, c_ - pw/2][::-1]]]))*q_*(d_can < -.2), GOLD, h=.06)
# ---------------------------------------------------------------- names and number
wp, WW = word(); d_nm = S.local("side", wp, (4.7, 20.38), -15.2, 1.84, where=flank, mirror=True); lay(S.cov(d_nm - .07), np.array([.93, .93, .94], np.float32), 1.0, .07, .0, .05); lay(S.cov(d_nm), BLACK, h=.05)      # black on a polished, raised edge
put_(S.local("backfull", wp, (0, 15.75), 0, 1.70, where=behind), CHROME, .08)
d_7 = S.local("backfull", seven(), (.1, 25.9), 0, 3.9, where=behind & (y > 10)); lay(S.cov(d_7 - .42), BLACK); lay(S.cov(d_7 - .20), PEARL, h=.04); lay(S.cov(d_7), crown, 1.0, .25, FL)
put_(S.local("frontfull", wp, (0, 17.7), 0, .95, where=shell & (y < -14)), CHROME, .08)
d_g = S.local("topfull", EMBLEM, (0, 7.4), 0, 4.9, where=shell & (z > 30)); lay(S.cov(d_g - .72), BLACK); lay(S.cov(d_g - .48), CHROME, h=.06); lay(S.cov(d_g - .30), BLACK); lay(S.cov(d_g), SATIN, h=.08)
# ---------------------------------------------------------------- partners: Prized over the ear, Hux on the strip and the rear panels, makers small and low
put_(S.local("side", MK["prized"], (5.05, 33.72), -22.5, 2.85, where=flank & (z > 26), mirror=True), BLACK, .06, bold=.035)
for sx_ in (-1, 1): put_(S.local("backfull", MK["hux"], (5.95*sx_, 31.9), -2*sx_, 1.72, where=behind & (part == 0) & (y > 9)), BLACK, .05, bold=.02)
put_(S.local("frontfull", MK["prized"], (0, 15.05), 0, 1.60, where=shell & (y < -12) & (z < 17)), WHITE, .05, bold=.02)
star("side", (-12.2, 20.75), -21.5, 1.45, WHITE, CARBON, where=flank & (y < -7) & (P[:, 0] < 0), mirror=True)
star("side", (-13.75, 20.15), -21.5, 1.18, WHITE, CARBON, where=flank & (y < -7) & (P[:, 0] > 0), mirror=True)                       # wearer's left: kept clear of the visor lock post
bell("side", (-6.6, 13.02), -6.5, 1.80, WHITE, BLACK, where=flank & (z < 16), mirror=True)
put_(S.local("backfull", MK["ring"], (0, 13.95), 0, .40, where=behind), WHITE, .02, bold=.01)
star("backfull", (0, 12.35), 0, 1.25, WHITE, CARBON, where=behind)
# ---------------------------------------------------------------- labels: homologation hologram, Snell, emergency pull tab, the painter's signature
def tag(kind, o, ang, w_, h_, col, **k): put_(S.local(kind, rrect(w_, h_), o, ang, 1.0, **k), col, .09)
def print_(kind, name, o, ang, dx, dy, h_, col, **k): a_ = np.radians(ang); put_(S.local(kind, MK[name], (o[0] + dx*np.cos(a_) - dy*np.sin(a_), o[1] + dx*np.sin(a_) + dy*np.cos(a_)), ang, h_, **k), col, .02)
holo = np.stack([.70 + .085*np.sin(2*np.pi*(P[:, 0]*.42 + z*.75) + f_) for f_ in (0, 2.1, 4.2)], 1).astype(np.float32); kw = dict(where=behind); o1, o2 = (8.0, 12.75), (-7.9, 12.75)
tag("backfull", o1, 5, 3.5, 1.42, (holo, 1.0, .20, .5), **kw); print_("backfull", "fia1", o1, 5, 0, .36, .20, BLACK, **kw); print_("backfull", "fia2", o1, 5, 0, .02, .145, BLACK, **kw); tag("backfull", (o1[0], o1[1] - .42), 5, 2.9, .20, BLACK, **kw)
tag("backfull", o2, -5, 2.2, 1.55, (np.array([.80, .22, .02]), 0.0, .35, 0.0), **kw); print_("backfull", "snell1", o2, -5, 0, .32, .42, BLACK, **kw); print_("backfull", "snell2", o2, -5, 0, -.22, .33, WHITE, **kw); print_("backfull", "snell3", o2, -5, 0, -.57, .11, BLACK, **kw)
o3 = (-13.6, 12.55); tag("side", o3, -8, 1.9, .78, (np.array([.62, .02, .012]), 0.0, .35, 0.0), where=flank & (z < 16), mirror=True); put_(S.local("side", MK["pull"], o3, -8, .44, where=flank & (z < 16), mirror=True), WHITE, .02)
put_(S.local("side", MK["sign"], (1.7, 12.55), -4, 1.0, where=flank & (z < 16), mirror=True), CHROME, .03)
# ---------------------------------------------------------------- visor strip: gloss black, sponsors in white, candy ends (drawn in the strip's own flat space)
st = part == 2; lay(st.astype(np.float32), BLACK); Uq, Vq = ((idx % RES + .5)/RES*2048 - 1024)*.0567, -((idx // RES + .5)/RES*2048 - 1780)*.0567; s1 = np.flatnonzero(st)
def flat_(polys, o, h_):
    A_, B_ = poly_edges(polys); X_, Y_ = (Uq[s1] - o[0])/h_, (Vq[s1] - o[1])/h_; d_, _, _ = __import__("helmet_paintkit")._sdf(X_.astype(np.float64), Y_.astype(np.float64), A_, B_); D_ = np.full(n, 50.0, np.float32); D_[s1] = d_*h_; return D_
sls = lambda a_, b_: S.cov(np.abs(np.abs(Uq) + .42*Vq - (a_ + b_)/2) - (b_ - a_)/2)*st
lay(sls(11.7, 60), candy, 1.0, .25, FL); lay(sls(11.05, 11.4), CHROME, h=.06); lay(sls(10.45, 10.7), CHROME, h=.06); lay(S.cov(np.abs(np.abs(Vq) - 1.84) - .035)*st, SATIN)
lay(S.cov(flat_(MK["prized"], (0, 0), 2.75) - .03), WHITE, h=.05)
for sx_ in (-1, 1):
    lay(S.cov(flat_(MK["hux"], (15.9*sx_, .05), 2.25) - .02), WHITE, h=.05); o_b = (7.6*sx_, 0); lay(S.cov(flat_(MK["bell_black"], o_b, 1.95)), WHITE, h=.05); lay(S.cov(flat_(MK["bell_red"], o_b, 1.95)), WHITE, h=.05)
# ---------------------------------------------------------------- visor: M = 1 iridium all over, arms included; 0 = black print, a thin edge line and rings round the screw and its slot
vg = part == 3; me_ = np.load(W_ + "/mesh.npz", allow_pickle=True); T_ = me_["tri"][me_["obj"].astype(str) == "visor_glass"]; pv = me_["V"]; _, uq = np.unique(pv.round(4), axis=0, return_inverse=True); uq = uq.ravel(); E_ = np.sort(np.concatenate([uq[T_[:, [0, 1]]], uq[T_[:, [1, 2]]], uq[T_[:, [2, 0]]]]), 1); E0 = np.concatenate([T_[:, [0, 1]], T_[:, [1, 2]], T_[:, [2, 0]]])
_, i1, c1 = np.unique(E_, axis=0, return_index=True, return_counts=True); eb = E0[i1[c1 == 1]]; rim_ = np.concatenate([pv[eb[:, 0]]*(1 - t) + pv[eb[:, 1]]*t for t in np.linspace(0, 1, 9)[:-1]]); d_e = np.full(n, 50.0, np.float32); iv = np.flatnonzero(vg); d_e[iv] = cKDTree(rim_).query(P[iv], workers=-1)[0]
r_p = np.hypot(y + 2.46, z - 29.52); lay(vg.astype(np.float32), np.array([.6, .5, .45], np.float32), 1.0, .05, 0.0); pr_ = np.maximum(S.cov(d_e - .30), np.maximum(S.cov(r_p - 1.82), S.cov(np.abs(d_e - .62) - .045)*(y > -9.5))); lay(pr_*vg, BLACK[0].astype(np.float32), 0.0, .10, 0.0)
# ---------------------------------------------------------------- exposed carbon: 2x2 twill laid round the shell, clear over it
az_ = np.arctan2(P[:, 0], -(P[:, 1] + 1.6)); rr = 15.6; tw = .30; sp_ = part == 1; U_, V_ = np.where(sp_, P[:, 0]/tw, (az_*rr)/tw), np.where(sp_, y/tw, z/tw); U_ = U_ + .10*(noise(P, .35, 21) - .5)*6; iu, iv = np.floor(U_), np.floor(V_); fu, fv = U_ - iu, V_ - iv; warp = np.mod(iu + iv, 4) < 2
bul = np.where(warp, np.sin(np.pi*fu), np.sin(np.pi*fv)); fib = noise(np.c_[np.where(warp, U_*9, U_*.6), np.where(warp, V_*.6, V_*9), ax*0], 1.0, 23, 2); cc_ = np.where(warp[:, None], np.array([.026, .026, .0285]), np.array([.0085, .0085, .0095]))*(.22 + .70*bul[:, None]**.8 + .35*(fib[:, None] - .3)); k_ = carbon > .01
C[k_] = C[k_]*(1 - carbon[k_, None]) + cc_[k_]*carbon[k_, None]; R[k_] = R[k_]*(1 - carbon[k_]) + (np.where(warp, .28, .42) + .10*(fib - .5))[k_]*carbon[k_]; H[k_] += (bul[k_] - .5)*.16*carbon[k_]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "helmet_wear.py")).read())
