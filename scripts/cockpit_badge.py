# executed in cockpit_build.py's namespace (stage 3h, after console): the car maker's badge on the steering wheel, as on an Aventador: thin gold rim, black enamel, LAMBORGHINI in one arc, the bull in bare raised metal.
# shapes come from cockpit_wip/tex/badge.npz (cockpit_badgetrace.py); millimetres in the badge's own frame, which lies on the hub cover
for o in [o for o in bpy.data.objects if o.name.startswith("WHEEL_BADGE")]: bpy.data.objects.remove(o)
BD = np.load(os.path.expanduser("~/ring/cockpit_wip/tex/badge.npz")); BW = 34.0      # the pocket in the hub is 31.1 x 36.9 mm and a photo of the real wheel gives 22 % of the hub height
mm_ = lambda P: [(float(x) * BW, float(y) * BW) for x, y in P]; wb_ = bpy.data.objects["WHEEL_BASE"]; from mathutils.bvhtree import BVHTree as BVT_
BM_ = Matrix.Translation((0, HUB_TOP[0], HUB_TOP[1] + .0001))      # flat on the raised centre band of the cover (cockpit_wheel.py)
OUTB = ccw(mm_(BD["outline"])); HB2 = float(BD["H"]) * BW / 2; dome = lambda x, y: .42 + .62 * (1 - np.clip((x / (BW / 2)) ** 2 + (y / HB2) ** 2, 0, 1)); PB = dict(M4=BM_, parent=PIV); ins_ = lambda d: insv(OUTB, [d] * len(OUTB))
shell(OUTB, [(0, -3.6), (0, .50), (.12, .84), (.36, 1.02), (.62, .95), (.82, .70), (.90, .28)], "WHEEL_BADGE_rim", M.badge_gold, 50, **PB); field(ins_(.85), [], dome, .9, "WHEEL_BADGE", M.badge_black, **PB)
hb_, hx, hy, hd = BD["hb"], float(BD["hb_x0"]) * BW, float(BD["hb_y0"]) * BW, float(BD["hb_d"]) * BW
def relief(x, y):
    u, v = np.clip((x - hx) / hd, 0, hb_.shape[1] - 1.001), np.clip((hy - y) / hd, 0, hb_.shape[0] - 1.001); i, j = u.astype(int), v.astype(int); a, b = u - i, v - j; return hb_[j, i] * (1 - a) * (1 - b) + hb_[j, i + 1] * a * (1 - b) + hb_[j + 1, i] * (1 - a) * b + hb_[j + 1, i + 1] * a * b
loops_ = lambda k, n: [mm_(BD[f"{k}{i}"]) for i in range(int(BD[n]))]; nf = 0
for tag, LP, st_, zf_ in (("bull", loops_("b", "nb"), .13, lambda P, H_: (lambda x, y: dome(x, y) + .14 + .34 * relief(((x / BW - .030) / 1.14 - .016) * BW, ((y / BW - .012) / 1.14 + .039) * BW))), ("name", loops_("t", "nt"), .16, lambda P, H_: (lambda x, y: dome(x, y) + .14 + np.minimum(.24, .95 * np.min([edist(p, x, y) for p in [P] + H_], 0))))):
    if tag == "bull":      # revision 4: a quarter larger, in matt gold, so that it reads as a bull even at twenty pixels
        cb_ = (-.016, .039); LP = [[(((x / BW - cb_[0]) * 1.14 + .030) * BW, ((y / BW - cb_[1]) * 1.14 + .012) * BW) for x, y in p] for p in LP]
    for P in [p for p in LP if G.poly_area(p) > 0]:
        H_ = [h for h in LP if G.poly_area(h) < 0 and inpoly(P, np.array([h[0][0]]), np.array([h[0][1]]))[0]]; f_ = zf_(P, H_); o, BL_ = field(P, H_, f_, st_, "WHEEL_BADGE_" + tag, M.gold_flat if tag == "bull" else M.badge_gold, e=.055, **PB); nf += len(o.data.polygons)
        for L_ in BL_: a_ = np.array(L_); shell(L_, [(0, f_(a_[:, 0], a_[:, 1])), (0, dome(a_[:, 0], a_[:, 1]) - .06)], "WHEEL_BADGE_" + tag + "_edge", M.badge_gold, 40, **PB)
print("NOTE BADGE size mm %.1f x %.1f" % (BW, 2 * HB2), "relief faces", nf)
