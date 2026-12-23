# executed in cockpit_build.py's namespace (last stage-3 part): tone and wear
# ---------- glass border: matt frit instead of gloss black (it mirrored the guard rail and broke its own edge), and a rubber seal swept along a smoothed silhouette
for o in list(bpy.data.objects):
    if o.name.startswith("Window base_Glossy"): setmat(o, M.frit)
    if o.name.startswith("Inner door") and "Dark Metal" in o.name: setmat(o, M.leather_low)
ed = []
for y in range(134, 252, 2):
    last = None
    for x in range(1000, 770, -1):
        l = S.px(x, y)[0]
        if l is not None: last = (x, l); break
    if last and last[0] < 990: ed.append((y, *last[1]))
E_ = np.array(ed); u_ = (E_[:, 0] - E_[:, 0].mean()) / 60.0; keep = np.ones(len(E_), bool)
for _ in range(4): cf_ = [np.polyfit(u_[keep], E_[keep, i], 4) for i in (1, 2, 3)]; r_ = np.sqrt(sum((np.polyval(c, u_) - E_[:, i]) ** 2 for i, c in zip((1, 2, 3), cf_))); keep = r_ < max(.0035, 2.5 * np.median(r_))
uu = np.linspace(u_.min() - .10, u_.max() + .06, 120); SE = [V((float(np.polyval(cf_[0], t)), float(np.polyval(cf_[1], t)), float(np.polyval(cf_[2], t)))) for t in uu]; print("NOTE TONE pillar seal: points", len(E_), "kept", int(keep.sum()), "rms mm %.2f" % (1000 * math.sqrt((r_[keep] ** 2).mean())), "worst %.2f" % (1000 * r_[keep].max()))
for nm, P in (("PILLAR_seal_L", SE), ("PILLAR_seal_R", mir(SE))): G.tube(P, .0036, nm, C_GLASS, M.frit, ROOT, 14)
# ---------- far left: the white harness bar shone through the gap beside the seat like a lamp; it wears a cloth sleeve there now
i0, i1 = sorted((idx(HB, (-.640, -.255, .682)), idx(HB, (-.474, -.255, .682)))); tape(HB, i0, i1, TR + .0024, "CAGE_harness_sleeve", M.wrap_cloth, .10, .0006, 7, .0006)
# ---------- door mirror: the base car's glass looks at the sky. same glass, but convex and aimed so that this camera sees our flank and the road behind
mo = next(o for o in bpy.data.objects if o.name.startswith("Mirror_Mirror")); bm = bmesh.new(); bm.from_mesh(mo.data); bm.transform(mo.matrix_world); bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.calc_center_median().x > 0], context="FACES"); EYE_ = V(C.POS); fs = [f for f in bm.faces if abs(f.normal.dot((EYE_ - f.calc_center_median()).normalized())) > .25]; bmesh.ops.delete(bm, geom=[f for f in bm.faces if f not in set(fs)], context="FACES")
gn_ = sum((f.normal * f.calc_area() for f in bm.faces), V()).normalized(); gn_ = gn_ if gn_.dot(EYE_ - V((-1, .75, .87))) > 0 else -gn_; bmesh.ops.triangulate(bm, faces=bm.faces); bmesh.ops.subdivide_edges(bm, edges=bm.edges, cuts=9, use_grid_fill=True); co_ = np.array([v.co[:] for v in bm.verts]); lo_, hi_ = co_.min(0), co_.max(0); ct_ = (lo_ + hi_) / 2; NN = []; an = []
for v in bm.verts:
    a, b = (v.co.x - ct_[0]) / (hi_[0] - lo_[0]) * 2, (v.co.z - ct_[2]) / (hi_[2] - lo_[2]) * 2; d_ = V((-.090 + .110 * a, -1, -.040 + .075 * b)).normalized(); n_ = ((EYE_ - v.co).normalized() + d_).normalized(); NN.append(n_[:]); an.append(math.degrees(n_.angle(gn_)))
for f in bm.faces: f.smooth = True
for f in bm.faces:
    if f.normal.dot(gn_) < 0: f.normal_flip()
print("NOTE TONE door mirror: faces", len(bm.faces), "size mm", [round(1000 * float(q)) for q in hi_ - lo_], "glass normal", [round(c, 2) for c in gn_], "tilt of the picture against the glass deg %.0f..%.0f" % (min(an), max(an)))
dm_ = G.obj("DOORMIRROR_L", bm, C_GLASS, M.mirror, ROOT, True, 180); dm_.data.transform(Matrix.Translation(gn_ * .0012)); dm_.data.normals_split_custom_set_from_vertices(NN)
# ---------- console: dust that settles along the gaps
def dust_ring(Q_, lift, w, side=-1): L_ = dens(ccw(Q_), 2.0); pp = [fr(x, y, lift).translation for x, y in L_]; n_ = [(fr(x, y).to_3x3() @ V((0, 0, 1))).normalized() for x, y in L_]; film(pp + pp[:1], n_ + n_[:1], w, "DUST_gap", M.dustfx, side, 3, lift=.00012)
for Q_, l_, w_ in ((grow(INS, .80), 1.15, .0030), (grow(MODE, .85), 1.95, .0020), (grow(RET, .85), 1.95, .0020), (grow(MMI, .90), 1.95, .0024), (BEZ, 1.95, .0022), (grow(CLI, .85), 1.15, .0026), (grow(WEL, .65), 1.15, .0024), (mirr(grow(WEL, .65)), 1.15, .0024)): dust_ring(Q_, l_, w_)
