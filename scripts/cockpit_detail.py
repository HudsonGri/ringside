# executed in cockpit_build.py's namespace (stage 3, last step): fair seat shells with one sewn edge, a cloth side bolster and a readable maker's name; clean wiper blades; a wrapped cage node; a finished column stalk
SN_ = ("SEAT_DRIVER", "SEAT_PASSENGER"); AWAY = lambda p: (p - V(C.POS)).normalized()
def lay_line(px):
    """line in the picture -> its length and a function s -> (point, unit normal pointing down onto the shell)"""
    q = np.asarray(px, float); d = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; f = lambda s: np.array([np.interp(s, d, q[:, 0]), np.interp(s, d, q[:, 1])])
    def g(s): a, b = f(max(0, s - 8)), f(min(d[-1], s + 8)); t = (b - a) / max(1e-6, np.hypot(*(b - a))); return f(s), np.array([-t[1], t[0]])
    return d[-1], g
def smooth1(a, k): a = np.asarray(a, float); w = np.ones(k) / k; return np.convolve(np.pad(a, (k // 2, k // 2), mode="edge"), w, "valid")
def edge_px(nm, k=13): L = C.proj(np.array([tuple(p) for p in EDGE_[nm][0]])); L = L if L[0, 0] < L[-1, 0] else L[::-1]; m = (L[:, 0] > -40) & (L[:, 0] < 1960) & (L[:, 1] > 120) & (L[:, 1] < 900); L = L[m]; return np.c_[smooth1(L[:, 0], k), smooth1(L[:, 1], k)]
def in_poly(Q, P):
    x, y = np.asarray(Q).T; c = np.zeros(len(x), bool); P = np.asarray(P)
    for (x0, y0), (x1, y1) in zip(P, np.roll(P, -1, 0)): m = (y0 > y) != (y1 > y); c ^= m & (x < (x1 - x0) * (y - y0) / (y1 - y0 + 1e-12) + x0)
    return c
def poly_dist(Q, P):
    Q, P = np.asarray(Q), np.asarray(P); best = np.full(len(Q), 1e9)
    for a, b in zip(P, np.roll(P, -1, 0)): ab = b - a; t = np.clip(((Q - a) @ ab) / max(1e-9, ab @ ab), 0, 1); best = np.minimum(best, np.hypot(*(Q - a - t[:, None] * ab).T))
    return best
def fair(o, it=220, lo=7.0, hi=16.0):
    """smooth shading normals over a few centimetres, creases kept: plain diffusion whose links are cut once, where the original surface folds by more than lo..hi degrees between neighbours. (deciding anew in every step sharpens the waves into terraces)"""
    me = o.data; n = len(me.vertices); N = np.empty(n * 3, np.float32); me.vertex_normals.foreach_get("vector", N); N = N.reshape(-1, 3).astype(float); E = np.empty(len(me.edges) * 2, np.int32); me.edges.foreach_get("vertices", E); a, b = E.reshape(-1, 2).T; N0 = N.copy(); th = np.degrees(np.arccos(np.clip((N[a] * N[b]).sum(1), -1, 1))); w = np.clip((hi - th) / (hi - lo), 0, 1); dg_ = np.bincount(a, w, n) + np.bincount(b, w, n) + 1e-9
    for _ in range(it):
        S = np.empty_like(N)
        for k in range(3): S[:, k] = np.bincount(a, w * N[b, k], n) + np.bincount(b, w * N[a, k], n)
        N = N * .35 + .65 * np.where(dg_[:, None] > .01, S / dg_[:, None], N); N /= np.maximum(1e-9, np.linalg.norm(N, axis=1, keepdims=True))
    me.normals_split_custom_set_from_vertices([tuple(q) for q in N]); t_ = np.degrees(np.arccos(np.clip((N * N0).sum(1), -1, 1))); print("NOTE DET fair", o.name, "normals turned by deg median", round(float(np.median(t_)), 2), "95%", round(float(np.percentile(t_, 95)), 2), "links cut", int((w < .01).sum()), "of", len(w))
def trued(P, sf, k, lift):
    """a sewn line: the points were found through the lens, so they already lie on one clean line in the picture and stay where they are; only the direction of the lift is smoothed over k samples"""
    nn = []
    for p in P: l, n, _ = sf.near(V(p)); nn.append(n if n.dot(AWAY(l)) < 0 else -n)
    N = [V(n).normalized() for n in np.stack([smooth1([n[c] for n in nn], k) for c in range(3)], 1)]; return [V(p) + n * lift for p, n in zip(P, N)], N
def binding(nm, tr, w_mm=11.5, h=.0013, seam=.70, st=(.0046, .0022, .00054), irr=.06, sink=.00005):
    """one edge: a leather strip folded over the lip and sewn down. its outer side follows the outline of the shell in the picture, found ray by ray and smoothed"""
    LT, g = lay_line(edge_px(nm)); T = [0, .04, .10, .2, .35, .5, .62, seam - .04, seam, seam + .04, .85, .93, 1.0]; S_ = np.arange(3, LT - 3, 3.0); lip = []
    for s in S_:
        p0, dn = g(s); base = tr.px(*(p0 + dn * 14))[0]; q = np.nan
        for d in np.arange(-26, 12, 1.0):
            l = tr.px(*(p0 + dn * d))[0]
            if l and base and (l - base).length < .030: q = d; break
        lip.append(q)
    lip = np.array(lip); ok = ~np.isnan(lip); lip = np.interp(S_, S_[ok], lip[ok]); lip = np.array([np.median(lip[max(0, i - 5):i + 6]) for i in range(len(lip))]); lip = smooth1(lip, 15) + 1.2; rows, SS, NN, arc, last, gaps = [], [], [], 0.0, None, 0; bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    for s, d0 in zip(S_, lip):
        p0, dn = g(s); l0 = tr.px(*(p0 + dn * (d0 + 8)))[0]
        if not l0: gaps += 1; continue
        k = (l0 - V(C.POS)).length * 1.26; pts = []; prev = None
        for t in reversed(T):      # from the shell outwards: where the last pixel misses the lip, the strip simply carries on in its own direction
            l, n = tr.px(*(p0 + dn * (d0 + t * w_mm / k)))
            if not l or (prev and (l - prev[0]).length > .012):
                if len(pts) < 2: pts = None; break
                l = pts[-1][2] + (pts[-1][2] - pts[-2][2]) * .6; n = pts[-1][1]
            n = n if n.dot(AWAY(l)) < 0 else -n; hh = h * (1 - abs(2 * t - 1) ** 7) - (.0007 if abs(t - seam) < .01 else 0) - (.0003 if t == 1.0 else 0); pts.append((l + n * hh, n, l)); prev = (l, n)
        if not pts: gaps += 1; continue
        pts = pts[::-1]
        if last and (pts[6][0] - last[6][0]).length > .020: gaps += 1; rows.append(None)
        arc += (pts[6][0] - last[6][0]).length if last else 0; last = pts; o_ = (pts[0][0] - pts[2][0]).normalized(); w = AWAY(pts[0][0]); ring = [pts[0][0] + o_ * .0010 + w * .0060, pts[0][0] + o_ * .0018 + w * .0022, pts[0][0] + o_ * .0012 + w * .0004] + [q[0] for q in pts]; rows.append([ring, arc]); j = T.index(seam); SS.append(pts[j][0] + pts[j][1] * .0004); NN.append(pts[j][1])
    A3 = np.array([[tuple(p) for p in r[0]] for r in rows if r]); A3 = np.stack([np.stack([smooth1(A3[:, i, c], 7) for c in range(3)], 1) for i in range(A3.shape[1])], 1); it_ = iter(A3); rows = [[[bm.verts.new(p) for p in next(it_)], r[1]] if r else None for r in rows]
    for A_, B_ in zip(rows, rows[1:]):
        if not A_ or not B_: continue
        for i in range(len(A_[0]) - 1):
            f = bm.faces.new((A_[0][i], A_[0][i + 1], B_[0][i + 1], B_[0][i]))
            for q, uv in zip(f.loops, ((i, A_[1]), (i + 1, A_[1]), (i + 1, B_[1]), (i, B_[1]))): q[uvl].uv = (uv[0] * .001, uv[1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if sum(f.normal.dot(AWAY(f.calc_center_median())) * f.calc_area() for f in bm.faces) > 0: bmesh.ops.reverse_faces(bm, faces=bm.faces)
    for o in [o for o in bpy.data.objects if o.name.startswith((nm + "_trim", nm + "_pad", nm + "_stitch"))]: bpy.data.objects.remove(o)
    NN = [V(n).normalized() for n in np.stack([smooth1([q[c] for q in NN], 15) for c in range(3)], 1)]; SS = [V(p) + n * .00045 for p, n in zip(A3[:, 3 + T.index(seam)], NN)]; G.obj(nm + "_trim", bm, C_SEAT, M.bind, ROOT, True, 60); stitch_run(SS, NN, nm + "_stitch", M.stitch_seat, *st, irr=irr, sink=sink); print("NOTE DET binding", nm, "length mm", round(1000 * arc), "rows", len(rows), "gaps", gaps); return LT, g
def wrap_print(s, name, mat, tr, px, off, h, start, font="SairaCondensed-Bold.ttf", lift=.00030, space=1.22):
    """lettering printed on a curved shell: it follows a line in the picture (px, given left to right) at a distance off below it, every vertex dropped onto the surface along the lens ray. h = height of the capitals in pixels, start = where the first letter stands along the line, in pixels"""
    c = bpy.data.curves.new(name, "FONT"); c.body = s; c.size = 1.0; c.align_x = "LEFT"; c.align_y = "BOTTOM_BASELINE"; c.font = FONT(font); c.resolution_u = 4; c.space_character = space; o = bpy.data.objects.new("tmp", c); sc.collection.objects.link(o); bpy.context.view_layer.update(); me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get())); bpy.data.objects.remove(o)
    bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.triangulate(bm, faces=bm.faces)
    for _ in range(4):
        L_ = [e for e in bm.edges if e.calc_length() > .09]
        if L_: bmesh.ops.subdivide_edges(bm, edges=L_, cuts=1); bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    cap_ = max(v.co.y for v in bm.verts); k = h / cap_; q_ = np.asarray(px, float); d_ = np.r_[0, np.cumsum(np.hypot(*np.diff(q_, axis=0).T))]; at_ = lambda s_: np.array([np.interp(s_, d_, q_[:, 0]), np.interp(s_, d_, q_[:, 1])]); miss = 0; dist = []
    for v in bm.verts:
        s_ = start + v.co.x * k; t_ = at_(s_ + 6) - at_(s_ - 6); t_ /= np.hypot(*t_); dn = np.array([-t_[1], t_[0]]); p = at_(s_) + dn * (off + h - v.co.y * k); l, n = tr.px(*p)
        if not l: miss += 1; continue
        d = (l - V(C.POS)).normalized(); n = n if n.dot(d) < 0 else -n; v.co = l + n * lift; dist.append((l - V(C.POS)).length)
    ok = not miss and max(dist) - min(dist) < .16; print("NOTE PAD print", s, "missed", miss, "distance", round(min(dist), 3), round(max(dist), 3), "width px", round(k * max(v.co.x for v in me.vertices)), "" if ok else "LEFT OUT")
    if ok: bmesh.ops.recalc_face_normals(bm, faces=bm.faces); G.obj(name, bm, C_SEAT, mat, ROOT, False)
    else: bm.free()

# ---------- driver's seat: the band between the sewn edge and the fold of the shell becomes a padded cloth bolster
o = bpy.data.objects["SEAT_DRIVER"]; tr = S_SEAT["SEAT_DRIVER"]; me = o.data; LT, g = lay_line(edge_px("SEAT_DRIVER")); SA_ = np.arange(6, LT - 6, 4.0); off_ = []
for s in SA_:
    p0, dn = g(s); prev, turn = None, []
    for d in range(34, 176, 4):
        l, n = tr.px(*(p0 + dn * d))
        if not l: break
        turn.append((math.degrees(n.angle(prev[1])) if prev and (l - prev[0]).length < .02 else 0.0, d)); prev = (l, n)
    off_.append(max(turn)[1] if turn and max(turn)[0] > 6 else np.nan)
off_ = np.array(off_, float); ok_ = ~np.isnan(off_) & (SA_ > 120); cf_ = np.polyfit(SA_[ok_], off_[ok_], 3)
for _ in range(4): rs_ = np.abs(np.polyval(cf_, SA_) - off_); gd_ = ok_ & (rs_ < max(6.0, 2.0 * np.nanmedian(rs_[ok_]))); cf_ = np.polyfit(SA_[gd_], off_[gd_], 3)
q0_ = float(np.polyval(cf_, 130)); off_ = np.where(SA_ > 130, np.polyval(cf_, SA_), q0_ * (.50 + .50 * SA_ / 130)); ok_ = ~np.isnan(off_)
off_ = smooth1(off_, 21); print("NOTE DET fold below the edge, px", [round(float(v)) for v in off_[::12]], "found", int(ok_.sum()), "of", len(ok_))
up_ = [g(s)[0] + g(s)[1] * 13 for s in SA_]; fold = [g(s)[0] + g(s)[1] * (d - 3) for s, d in zip(SA_, off_)]; PG = np.array(up_ + fold[::-1]); W_ = np.array([(o.matrix_world @ v.co)[:] for v in me.vertices]); Q_ = C.proj(W_); cand = np.where(in_poly(Q_, PG))[0]; hit_ = []
for i in cand:
    l, n = tr.px(*Q_[i])
    if l and (l - V(W_[i])).length < .006: hit_.append(i)
hit_ = np.array(hit_, int); dd = poly_dist(Q_[hit_], PG) * np.array([(V(W_[i]) - V(C.POS)).length for i in hit_]) * .00126; mid_ = np.array([g(s)[0] + g(s)[1] * (d * .5 + 6) for s, d in zip(SA_, off_)]); sv_ = SA_[np.argmin(((Q_[hit_][:, None, :] - mid_[None]) ** 2).sum(2), axis=1)]; QU_ = (150, 338, 470, 600); dq_ = np.min([np.abs(sv_ - q) for q in QU_], axis=0) * .00045
hh = .0072 * np.clip(dd / .016, 0, 1) ** .55 * (1 - .75 * np.exp(-(dq_ / .0042) ** 2)); Nv = [me.vertices[i].normal.copy() for i in hit_]
for i, n, h_ in zip(hit_, Nv, hh): me.vertices[i].co += n * (float(h_) if (o.matrix_world.to_3x3() @ n).dot(AWAY(V(W_[i]))) < 0 else -float(h_))
me.materials.append(M.cloth_seat); sl_ = len(me.materials) - 1; own_ = np.zeros(len(me.vertices), bool); own_[hit_] = True; nf = 0
for f in me.polygons:
    if all(own_[v] for v in f.vertices): f.material_index = sl_; nf += 1
me.update(); tr2 = Surf([o]); print("NOTE DET bolster faces", nf, "verts", len(hit_))
fp_, fn_, sp_, sn_ = [], [], [], []
for s, d in zip(SA_, off_):
    p0, dn = g(s); l, n = tr2.px(*(p0 + dn * (d - 3))); m_, n2 = tr2.px(*(p0 + dn * (d - 12)))
    if l and (not fp_ or (l - fp_[-1]).length < .02): fp_.append(l + n * .0004); fn_.append(n)
    if m_ and (not sp_ or (m_ - sp_[-1]).length < .02): sp_.append(m_); sn_.append(n2 if n2.dot(AWAY(m_)) < 0 else -n2)
fp_ = G.resample([V(p) for p in np.c_[tuple(smooth1([q[i] for q in fp_], 9) for i in range(3))]], .003); G.sweep(fp_, G.circle(.0015, 10), "SEAT_DRIVER_piping", C_SEAT, M.bind, ROOT); sp_, sn_ = trued(sp_, tr2, 21, .00022); stitch_run(sp_, sn_, "SEAT_DRIVER_seam", M.stitch_seat, .0044, .0022, .00050, irr=.06, sink=.00005)
fair(o); tr2 = Surf([o])
for q in QU_:      # cross seams that divide the cushion into pads
    p0, dn = g(q); d1 = float(np.interp(q, SA_, off_)); pp, nn = [], []
    for d in np.linspace(13, d1 - 12, max(6, int((d1 - 25) / 3) + 1)):      # from under the sewn edge right up to the lower seam
        l, n = tr2.px(*(p0 + dn * d))
        if l: n = n if n.dot(AWAY(l)) < 0 else -n; pp.append(l); nn.append(n)
    if len(pp) > 5: pp, nn = trued(pp, tr2, 5, .00025); stitch_run(pp, nn, "SEAT_DRIVER_quilt", M.stitch_seat, .0042, .0022, .00048, irr=.06, sink=.00005)
binding("SEAT_DRIVER", tr2); wrap_print("HUDWARE", "SEAT_DRIVER_print", M.print_cloth, tr2, edge_px("SEAT_DRIVER"), 50, 14, 196)
# ---------- passenger's seat: one edge, the same carbon, the maker's name under it
o = bpy.data.objects["SEAT_PASSENGER"]; fair(o); trp = Surf([o]); binding("SEAT_PASSENGER", trp, st=(.0036, .0019, .00043)); wrap_print("HUDWARE", "SEAT_PASSENGER_print", M.print_shell, trp, edge_px("SEAT_PASSENGER"), 40, 19, 250)
# ---------- wipers: the clips that stood up along the blades made the edge look frayed; each blade gets one smooth rubber spine
wbo_ = bpy.data.objects["Window base_Glossy Black_0"]; bm = bmesh.new(); bm.from_mesh(wbo_.data); seen, small, big = set(), [], {0: [], 1: []}; Wm = wbo_.matrix_world
for v0 in bm.verts:
    if v0 in seen: continue
    isl, st_ = [], [v0]; seen.add(v0)
    while st_:
        v = st_.pop(); isl.append(v)
        for e in v.link_edges:
            w = e.other_vert(v)
            if w not in seen: seen.add(w); st_.append(w)
    c = np.array([(Wm @ v.co)[:] for v in isl]); q = C.proj(c)
    if q[:, 0].min() < 1020 or q[:, 0].max() > 1665 or q[:, 1].min() < 238 or q[:, 1].max() > 332: continue
    if np.ptp(c, axis=0).max() < .062: small += isl
    elif np.ptp(c, axis=0).max() > .30 and c[:, 2].max() > .770: big[int(q[:, 0].mean() > 1305)].append((c, q))
bmesh.ops.delete(bm, geom=small, context="VERTS"); bm.to_mesh(wbo_.data); bm.free(); wbo_.data.update(); print("NOTE DET wiper clips removed, vertices", len(small))
for k_, L_ in big.items():
    if not L_: continue
    c, q = np.concatenate([a for a, _ in L_]), np.concatenate([b for _, b in L_]); bins = np.linspace(q[:, 0].min() + 2, q[:, 0].max() - 2, 15); top = []
    for a, b in zip(bins, bins[1:]):
        m = (q[:, 0] >= a - 4) & (q[:, 0] <= b + 4)
        if m.any(): i = np.where(m)[0][np.argmin(q[m, 1])]; top.append((q[i, 0], *c[i]))
    top = np.array(top); xx = np.linspace(top[0, 0] - 4, top[-1, 0] + 4, 60); cf = [np.polyfit(top[:, 0], top[:, i], 2) for i in (1, 2, 3)]; path = [V((np.polyval(cf[0], x), np.polyval(cf[1], x), np.polyval(cf[2], x) + .0010)) for x in xx]; G.sweep(path, lambda s, i: G.rrect(.0085 * min(1, .35 + 8 * min(s, 1 - s)), .0120 * min(1, .35 + 8 * min(s, 1 - s)), .0022, 3), "GLASS_wiper_blade", C_DASH, M.frit, ROOT, up=V((0, 0, 1)), angle=40); print("NOTE DET wiper", k_, "points", len(top), "largest step off the line mm", round(1000 * max(abs(np.polyval(cf[2], t[0]) - t[3]) for t in top), 1))
# ---------- cage node above the wheel: bound with cloth tape, soft fillets where the tubes meet
i_ = min(range(len(R1)), key=lambda i: min((R1[i] - q).length for q in RL)); j_ = idx(RL, R1[i_]); N0 = (R1[i_] + RL[j_]) / 2; RB = fine(CAGE["railL"]); TB = []
for nm_, T_, far in (("roof", R1, .100), ("leg", RL, .084), ("header", HD, .070), ("rail", RB, .078)):
    c_ = min(range(len(T_)), key=lambda i: (T_[i] - N0).length)
    if (T_[c_] - N0).length > .05: print("NOTE DET node: tube", nm_, "is", round(1000 * (T_[c_] - N0).length), "mm away, left out"); continue
    a = b = c_
    while a > 0 and (T_[a - 1] - N0).length < far: a -= 1
    while b < len(T_) - 1 and (T_[b + 1] - N0).length < far: b += 1
    if b - a > 6: TB.append((nm_, T_, a, b))
bmj = bmesh.new()
for nm_, T_, a, b in TB: t_ = G.tube(T_[a:b + 1], TR + .0046, "tmp_node", C_CAGE, M.wrap_cloth, ROOT, 40); bmj.from_mesh(t_.data); bpy.data.objects.remove(t_)
mj = bpy.data.meshes.new("tmp_node"); bmj.to_mesh(mj); bmj.free(); oj = bpy.data.objects.new("tmp_node", mj); sc.collection.objects.link(oj); r_ = oj.modifiers.new("R", "REMESH"); r_.mode = "VOXEL"; r_.voxel_size = .0017; s_ = oj.modifiers.new("S", "SMOOTH"); s_.iterations = 14; s_.factor = .5; bpy.context.view_layer.update(); mn = bpy.data.meshes.new_from_object(oj.evaluated_get(bpy.context.evaluated_depsgraph_get())); bpy.data.objects.remove(oj); mn.materials.clear(); G.obj("CAGE_node_wrap", mn, C_CAGE, M.node_cloth, ROOT, True, 180); print("NOTE DET node at", [round(v, 3) for v in N0], "tubes", [(t[0], t[3] - t[2]) for t in TB], "faces", len(mn.polygons))
for nm_, T_, a, b in TB:
    for e_ in (a, b):
        if 4 < e_ < len(T_) - 5 and (T_[e_] - N0).length > .045: collar(T_, e_, TR + .0056, .0130, "CAGE_node_band", M.tape_black)
# ---------- column stalk: darker, with a turned end cap and a white index ring
st_o = bpy.data.objects["STALKS"]; [st_o.data.materials.__setitem__(i, M.stalk) for i in range(len(st_o.data.materials))]; cs = np.array([(st_o.matrix_world @ v.co)[:] for v in st_o.data.vertices]); cs = cs[cs[:, 0] > -.3602 + .06]; m0 = cs.mean(0); ax_ = np.linalg.svd(cs - m0, full_matrices=False)[2][0]; ax_ = ax_ * np.sign(ax_[0]); t_ = (cs - m0) @ ax_; endp = t_.max(); sel = cs[t_ > endp - .012]; c_end = sel.mean(0) - ax_ * ((sel.mean(0) - m0) @ ax_) + ax_ * endp; r_end = float(np.percentile(np.linalg.norm(np.cross(sel - m0, ax_) - np.cross(c_end - m0, ax_), axis=1), 90)); XE = Mz(V(c_end), V(ax_)); print("NOTE DET stalk end", [round(float(v), 3) for v in c_end], "radius mm", round(1000 * r_end, 1))
G.lathe([(0, .0030), (r_end * .70, .0030), (r_end * .96, .0021), (r_end * 1.05, .0006), (r_end * 1.05, -.0090), (r_end * .99, -.0098)], "STALK_cap", C_DASH, M.key_black, XE, ROOT, 48, 35, caps=False); G.lathe([(r_end * 1.012, -.0128), (r_end * 1.018, -.0124), (r_end * 1.018, -.0114), (r_end * 1.012, -.0110)], "STALK_ring", C_DASH, M.print_white, XE, ROOT, 48, 35, caps=False)
# ---------- radio lead of the driver file (DRV_Lead_coil): its coil ends in an in-line plug that a steel P-clip holds to the shell. the lead does not move here (less than .7 mm over the shot)
A_, B_ = V((-.1704, -.1443, .7402)), V((-.1640, -.1598, .7325)); ax_ = (B_ - A_).normalized(); mid_p = A_.lerp(B_, .5); shl = Surf([bpy.data.objects["SEAT_DRIVER"]]); l_, n_s, d_ = shl.near(mid_p); n_s = n_s if n_s.dot(AWAY(l_)) < 0 else -n_s; Rp = .0065; up_ = max(0.0, Rp + .0010 - d_); PLM = Mz(A_ + n_s * up_ - ax_ * .0022, ax_)
G.lathe([(.0036, -.0036), (.0045, -.0033), (.0054, -.0006), (.0054, .0004)], "SEAT_lead_boot", C_SEAT, M.lead_rubber, PLM, ROOT, 40, 40, caps=False)
G.lathe([(.0048, 0), (Rp - .0004, 0), (Rp, .0004), (Rp, .0046), (Rp - .0007, .0052), (Rp - .0007, .0060), (Rp + .0002, .0066), (Rp + .0002, .0074)], "SEAT_lead_plug", C_SEAT, M.clip_metal, PLM, ROOT, 72, 32, caps=False); G.lathe([(Rp - .0006, .0074), (Rp - .0006, .0158)], "SEAT_lead_plug", C_SEAT, M.anod, PLM, ROOT, 60, 32, caps=False)
G.lathe([(Rp + .0002, .0158), (Rp + .0002, .0206), (Rp - .0006, .0214), (.0044, .0218), (.0032, .0236), (.0030, .0262)], "SEAT_lead_plug", C_SEAT, M.clip_metal, PLM, ROOT, 72, 32, caps=False)
cz_ = PLM @ V((0, 0, .0116)); l_, n2_, d2_ = shl.near(cz_); n2_ = n2_ if n2_.dot(AWAY(l_)) < 0 else -n2_; tx_ = n2_.cross(ax_).normalized(); tx_ = tx_ if C.proj(cz_ + tx_ * .01)[0][0] < C.proj(cz_)[0][0] else -tx_; yy_ = ax_.cross(tx_).normalized(); RM_ = cols(tx_, yy_, ax_, cz_)
G.lathe([(Rp - .0005, -.0038), (Rp + .0007, -.0038), (Rp + .0009, -.0034), (Rp + .0009, .0034), (Rp + .0007, .0038), (Rp - .0005, .0038)], "SEAT_lead_clip", C_SEAT, M.clip_metal, RM_, ROOT, 56, 35, caps=False)
lf_, nf_, _ = shl.near(cz_ + tx_ * .0135 - n2_ * d2_); nf_ = nf_ if nf_.dot(AWAY(lf_)) < 0 else -nf_; sx2 = (tx_ - nf_ * tx_.dot(nf_)).normalized(); TF_ = cols(sx2, nf_.cross(sx2).normalized(), nf_, lf_); G.box((.0170, .0078, .0013), "SEAT_lead_clip", C_SEAT, M.clip_metal, TF_ @ Matrix.Translation((-.0020, 0, .0007)), ROOT, .0004, 2)
G.lathe([(0, .0012), (.0034, .0012), (.0036, .0015), (.0034, .0027), (.0022, .0032), (.0019, .0032), (.0018, .0022), (0, .0022)], "SEAT_lead_screw", C_SEAT, M.steel, TF_ @ Matrix.Translation((.0016, 0, 0)), ROOT, 36, 35); print("NOTE DET lead plug: axis to shell mm", round(1000 * d_, 1), "lifted", round(1000 * up_, 1), "px", C.proj(cz_).round().tolist(), "flange px", C.proj(lf_).round().tolist())
