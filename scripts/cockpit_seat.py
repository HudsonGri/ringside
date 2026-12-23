# executed inside cockpit_build.py's namespace (stage 3a): weave coordinates without stretch, real 2x2 twill, resin edge, moulded trim, labels
import time
def weave_uv(o, xs, slot):
    """uv layer "weave" in metres on the faces of one material: each half of the shell is unwrapped with minimum stretch, scaled to true size, warp turned upright"""
    me = o.data; nf = len(me.polygons); mi = np.empty(nf, np.int32); me.polygons.foreach_get("material_index", mi); ce = np.empty(nf * 3); me.polygons.foreach_get("center", ce); ce = ce.reshape(-1, 3); ls = np.empty(nf, np.int32); me.polygons.foreach_get("loop_start", ls); W = me.uv_layers.get("weave") or me.uv_layers.new(name="weave"); buf = np.empty(len(me.loops) * 2, np.float32); W.data.foreach_get("uv", buf); buf = buf.reshape(-1, 2)
    import hashlib; cv_ = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", cv_); key_ = hashlib.sha1(np.round(cv_, 5).tobytes() + mi.tobytes()).hexdigest()[:16]; cf = f"{R}/cockpit_wip/weave_{o.name}_{key_}.npz"      # the unwrap takes minutes: keep it while the shell is unchanged
    if os.path.exists(cf): W.data.foreach_set("uv", np.load(cf)["uv"].ravel()); me.update(); print("NOTE weave", o.name, "from cache"); return
    for side in (-1, 1):
        ids = np.nonzero((mi == slot) & ((ce[:, 0] - xs) * side > 0))[0]; keep = np.zeros(nf, bool); keep[ids] = True; bm = bmesh.new(); bm.from_mesh(me); fl = bm.faces.layers.int.new("fid"); bm.faces.ensure_lookup_table()
        for f in bm.faces: f[fl] = f.index
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if not keep[f.index]], context="FACES"); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=3e-5); t = bpy.data.meshes.new("uvtmp"); bm.to_mesh(t); bm.free(); t.uv_layers.new(name="w") if not t.uv_layers.get("w") else None; t.uv_layers.active = t.uv_layers["w"]
        q = bpy.data.objects.new("uvtmp", t); sc.collection.objects.link(q); [x.select_set(False) for x in bpy.context.view_layer.objects]; bpy.context.view_layer.objects.active = q; q.select_set(True); t0 = time.time()
        bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
        try: bpy.ops.uv.unwrap(method="MINIMUM_STRETCH", margin=0.0, iterations=40, no_flip=True, fill_holes=True)
        except Exception as e: print("NOTE unwrap fallback", e); bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=0.0)
        bpy.ops.object.mode_set(mode="OBJECT"); t = q.data; lay = t.uv_layers["w"].data; uv = np.empty(len(t.loops) * 2); lay.foreach_get("uv", uv); uv = uv.reshape(-1, 2); fid = np.empty(len(t.polygons), np.int32); t.attributes["fid"].data.foreach_get("value", fid)
        # islands get their own scale and rotation: true metres, +v along the shell's upward direction
        L_ = np.empty(len(t.loops), np.int32); t.loops.foreach_get("vertex_index", L_); co = np.empty(len(t.vertices) * 3); t.vertices.foreach_get("co", co); co = co.reshape(-1, 3); st = np.empty(len(t.polygons), np.int32); t.polygons.foreach_get("loop_start", st); a, b, c = co[L_[st]], co[L_[st + 1]], co[L_[st + 2]]; ua, ub, uc = uv[st], uv[st + 1], uv[st + 2]
        e1, e2 = b - a, c - a; n_ = np.cross(e1, e2); A3 = np.linalg.norm(n_, axis=1) / 2; n_ /= np.maximum(2 * A3[:, None], 1e-15); d1, d2 = ub - ua, uc - ua; A2 = abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / 2; ok = A3 > 1e-10
        lab = G.islands(t)[1]; res = []
        for k in np.unique(lab):
            m = lab == k; s_ = math.sqrt(A3[m].sum() / max(A2[m].sum(), 1e-15)); up = np.array((0, 0, 1.0)) - n_ * n_[:, 2:3]; X = np.linalg.norm(e1, axis=1, keepdims=True); f1 = e1 / np.maximum(X, 1e-12); f2 = np.cross(n_, f1); p2 = np.stack([(e2 * f1).sum(1), (e2 * f2).sum(1)], 1); J11, J21 = d1[:, 0] / np.maximum(X[:, 0], 1e-12), d1[:, 1] / np.maximum(X[:, 0], 1e-12); J12, J22 = (d2[:, 0] - J11 * p2[:, 0]) / np.where(abs(p2[:, 1]) < 1e-12, 1e-12, p2[:, 1]), (d2[:, 1] - J21 * p2[:, 0]) / np.where(abs(p2[:, 1]) < 1e-12, 1e-12, p2[:, 1])
            uu = np.stack([(up * f1).sum(1), (up * f2).sum(1)], 1); du = np.stack([J11 * uu[:, 0] + J12 * uu[:, 1], J21 * uu[:, 0] + J22 * uu[:, 1]], 1); v = (du * A3[:, None])[m & ok].sum(0); an = math.pi / 2 - math.atan2(v[1], v[0]); Rm = np.array(((math.cos(an), -math.sin(an)), (math.sin(an), math.cos(an)))); lm = np.repeat(m, np.diff(np.append(st, len(L_)))); uv[lm] = (uv[lm] @ Rm.T) * s_
            tr = (J11 ** 2 + J12 ** 2 + J21 ** 2 + J22 ** 2) * s_ ** 2; de = abs(J11 * J22 - J12 * J21) * s_ ** 2; dq = np.sqrt(np.maximum(tr ** 2 - 4 * de ** 2, 0)); s1, s2 = np.sqrt((tr + dq) / 2), np.sqrt(np.maximum((tr - dq) / 2, 0)); res.append((A3[m].sum(), s1[m & ok], s2[m & ok], A3[m & ok]))
        cnt = np.diff(np.append(st, len(L_)))
        for i, f in enumerate(fid): buf[ls[f]:ls[f] + cnt[i]] = uv[st[i]:st[i] + cnt[i]]
        s1, s2, w_ = (np.concatenate([r[j] for r in res]) for j in (1, 2, 3)); o1, o2 = np.argsort(s1), np.argsort(s2); q_ = lambda s, od, p: s[od][min(len(s) - 1, int(np.searchsorted(np.cumsum(w_[od]), p * w_.sum())))]; print("NOTE weave", o.name, "side", side, "faces", len(ids), "islands", len(res), "area m2 %.3f" % w_.sum(), "| stretch by area: longest p50 %.3f p95 %.3f, shortest p5 %.3f p50 %.3f | %.1f s" % (q_(s1, o1, .5), q_(s1, o1, .95), q_(s2, o2, .05), q_(s2, o2, .5), time.time() - t0))
        bpy.data.objects.remove(q); bpy.data.meshes.remove(t)
    W.data.foreach_set("uv", buf.ravel()); me.update(); np.savez(cf, uv=buf)
def silhouette(tr, horizontal, lo, hi, step, a, b, near=.050):
    """visible edge of the part of a seat nearest to the lens, in hero pixels: far bolsters that stick out beyond it are ignored"""
    out = []
    for q in np.arange(lo, hi, step):
        row = []
        for z in np.arange(a, b, 2.0 if b > a else -2.0):
            px = (q, z) if horizontal else (z, q); l = tr.px(*px)[0]
            if l: row.append((px, (l - V(C.POS)).length))
        if row: dm_ = min(d for _, d in row); out.append(next(p for p, d in row if d < dm_ + near))
    return out
TRIM_P = [(-.0047, -.0012), (-.0047, .0012), (-.0040, .0030), (-.0024, .0041), (-.0004, .0044), (0, .0039), (.0004, .0044), (.0024, .0041), (.0040, .0030), (.0047, .0012), (.0047, -.0012)]
for o, T in SEATS:
    slot = next(i for i, m in enumerate(o.data.materials) if m.name.startswith("ck_carbon")); xs = -.362 if o.name == "SEAT_DRIVER" else .3808
    weave_uv(o, xs, slot); o.data.materials[slot] = M.carbon_seat_r if o.name == "SEAT_PASSENGER" else M.carbon_seat; tr = S_SEAT[o.name]
    sil = silhouette(tr, False, 238, 818, 3, 760, 20) if o.name == "SEAT_DRIVER" else silhouette(tr, True, 1212, 1919, 3, 330, 817)
    P, N = [], []
    for x, y in sil:
        l, n = tr.px(x - 9, y) if o.name == "SEAT_DRIVER" else tr.px(x, y + 9)
        if l: P.append(l); N.append(n)
    seg = [[0]]      # the silhouette can jump between wings: keep the longest unbroken run
    for i in range(1, len(P)): seg.append([i]) if (P[i] - P[i - 1]).length > .035 else seg[-1].append(i)
    seg = max(seg, key=len); print("NOTE trim runs", o.name, len(P), "->", len(seg), "px", [round(v) for v in sil[seg[0]]], [round(v) for v in sil[min(len(sil) - 1, seg[-1])]]); P, N = [P[i] for i in seg], [N[i] for i in seg]
    P, N = smooth_line(P, N, 14); cut_ = G.resample(P, .0025); kd = __import__("mathutils").kdtree.KDTree(len(P)); [kd.insert(p, i) for i, p in enumerate(P)]; kd.balance(); NN = [N[kd.find(p)[1]] for p in cut_]; cut_, NN = smooth_line(cut_, NN, 8); ribbon([p - n * .0003 for p, n in zip(cut_, NN)], NN, TRIM_P, o.name + "_trim", C_SEAT, M.trim_rubber); globals().setdefault("EDGE_", {})[o.name] = (list(cut_), list(NN)); print("NOTE trim", o.name, len(sil), "px samples, length mm", round(1000 * sum((b - a).length for a, b in zip(cut_, cut_[1:]))))
    # distance to the trim drives resin build-up and dust in the shader
    me = o.data; at = me.attributes.get("edge") or me.attributes.new("edge", "FLOAT", "POINT"); kd = __import__("mathutils").kdtree.KDTree(len(cut_)); [kd.insert(p, i) for i, p in enumerate(cut_)]; kd.balance(); at.data.foreach_set("value", np.array([min(.2, kd.find(v.co)[2]) for v in me.vertices], np.float32))
