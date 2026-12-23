# executed in cockpit_build.py's namespace, last, only with --reel: what the film never sees at arm's length. Written for the behind-the-scenes reel (REEL.md); out/cockpit_r4.blend stays the film's file
import sys as _sys; _sys.path.insert(0, _SD); import cockpit_glass as GLS_
T0_ = _tm.time(); yz_ = lambda y: cols(V((1, 0, 0)), V((0, 0, 1)), V((0, -1, 0)), V((0, y / 1000, 0)))      # drawing plane x-z of the paddle base, normal along the hinge
def shade(o, a=28): o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons)); o.data.set_sharp_from_angle(angle=math.radians(a)); o.data.update()
def cut(o, tools, edge=.00012):
    """machine a part: the tools are subtracted for real, their faces keep their own material"""
    bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=3e-6); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(o.data); bm.free(); n0 = len(o.data.polygons)
    for t_ in tools:
        bm = bmesh.new(); bm.from_mesh(t_.data); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=3e-6); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(t_.data); bm.free(); md = o.modifiers.new("cut", "BOOLEAN"); md.object = t_; md.operation = "DIFFERENCE"; md.solver = "EXACT"; md.material_mode = "TRANSFER"; md.use_self = True
    bpy.context.view_layer.update(); me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get())); o.modifiers.clear(); o.data = me; [bpy.data.objects.remove(t_) for t_ in tools]
    if edge is not None:      # every machined edge is broken by a tenth of a millimetre and worn down to bare metal
        md = o.modifiers.new("edge", "BEVEL"); md.width = edge; md.segments = 1; md.limit_method = "ANGLE"; md.angle_limit = math.radians(38); md.use_clamp_overlap = True; md.material = next((i for i, m_ in enumerate(me.materials) if m_ == ed_), -1); bpy.context.view_layer.update(); me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get())); o.modifiers.clear(); o.data = me
    shade(o); print("NOTE REEL cut", o.name, n0, "->", len(me.polygons), [m.name for m in me.materials])
def tool(polys, z0, z1, mat, M4, parent):
    """closed prisms between z0 and z1 (mm) from outlines in mm"""
    bm = bmesh.new()
    for P in polys:
        P = P if G.poly_area(P) > 0 else list(reversed(P)); a = [bm.verts.new((x / 1000, y / 1000, z0 / 1000)) for x, y in P]; b = [bm.verts.new((x / 1000, y / 1000, z1 / 1000)) for x, y in P]; bm.faces.new(list(reversed(a))); bm.faces.new(b)
        for i in range(len(P)): j = (i + 1) % len(P); bm.faces.new((a[i], a[j], b[j], b[i]))
    bm.transform(M4); return G.obj("REEL_tool", bm, C_DASH, mat, parent, False)
# ---------- 1. the paddles, milled from the solid: relief on both faces, sign cut in, serrated edge; arm on a pinned hinge with two torsion springs, held at rest by a magnet
al_ = M.paddle_alu.copy(); al_.name = "ck_paddle_alu_reel"      # no Bevel shader node here: it needs ray-tracing kernels of its own, minutes to load on every card
ed_ = M.paddle_edge.copy(); ed_.name = "ck_paddle_edge_reel"; pe_ = next(n for n in ed_.node_tree.nodes if n.type == "BSDF_PRINCIPLED"); cx = ed_.node_tree.nodes.new("ShaderNodeVectorMath"); cx.operation = "SCALE"; cx.inputs["Scale"].default_value = .42; l_ = pe_.inputs["Base Color"].links; ed_.node_tree.links.new(l_[0].from_socket, cx.inputs[0]) if l_ else setattr(cx.inputs[0], "default_value", pe_.inputs["Base Color"].default_value[:3]); ed_.node_tree.links.new(cx.outputs[0], pe_.inputs["Base Color"])      # bare edge, less bright than in the film: at 25 cm and this exposure it burned out
circ = lambda x, y, r, n=36: [(x + r * math.cos(2 * math.pi * i / n), y + r * math.sin(2 * math.pi * i / n)) for i in range(n)]
for nm, s in (("R", 1), ("L", -1)):
    e = bpy.data.objects[f"PADDLE_{nm}_PIVOT"]; h = V(e.matrix_local.translation); IH = Matrix.Translation(V((0, 0, LIFT_)) - h); PX, PZ, YC = abs(h.x) * 1000, h.z * 1000, 14.0
    for o in [o for o in bpy.data.objects if o.name.split(".")[0] in (f"PADDLE_{nm}_arm", f"PADDLE_{nm}_back", f"PADDLE_{nm}_mark")]: bpy.data.objects.remove(o)
    bl = bpy.data.objects[f"PADDLE_{nm}"]; bl.data.materials[0] = al_; [bl.data.materials.__setitem__(i, ed_) for i, m_ in enumerate(bl.data.materials) if m_ == M.paddle_edge]; BP_ = [(164, -42), (167.5, -14), (169, 8), (166, 33), (155, 60), (138, 90), (121, 88), (127, 70), (134.5, 53), (147, 30), (150, 4), (150, -42)]; BP_ = BP_ if G.poly_area(BP_) > 0 else list(reversed(BP_)); mir = lambda P: [(s * x, y) for x, y in P]
    pk_ = G.round_poly(G.inset_poly(BP_, 3.3), 1.6, 6); ox_ = lambda y: float(np.interp(y, [-42, -14, 8, 33, 60, 90], [164, 167.5, 169, 166, 155, 138])); ser_ = []
    for y in np.arange(-34, 57, 2.1): d_ = (ox_(y + 1) - ox_(y - 1)) / 2; q = math.hypot(1, d_); ser_.append(circ(ox_(y) + .42 / q, y - .42 * d_ / q, .95, 14))
    w_, a_ = 1.15, 4.3; cx_, cy_ = 133.4, 78.6; sg_ = [(-w_, -a_), (w_, -a_), (w_, -w_), (a_, -w_), (a_, w_), (w_, w_), (w_, a_), (-w_, a_), (-w_, w_), (-a_, w_), (-a_, -w_), (-w_, -w_)] if s > 0 else [(-a_, -w_), (a_, -w_), (a_, w_), (-a_, w_)]; sg_ = [(cx_ + x, cy_ + y) for x, y in sg_]
    zf, zb = -53.7, -58.8; cut(bl, [tool([mir(pk_)], zf - .75, zf + 1, al_, IH, e), tool([mir(pk_)], zb - 1, zb + .75, al_, IH, e), tool([mir(p) for p in ser_], zb - 1, zf + 1, ed_, IH, e), tool([mir(sg_)], zf - 1.55, zf - .5, M.paddle_ink, IH, e), tool([mir(sg_)], zb + .5, zb + 1.55, M.paddle_ink, IH, e)])
    path_ = [V((s * x / 1000, y / 1000, z / 1000)) - h for x, y, z in ((153.5, 15, -48.3), (146, 15, -49.8), (134, 15, -56.5), (118, 15, -60.5), (102, 14.5, -58.5), (90, 14, -52.8), (PX, YC, PZ))]; arm = G.sweep(G.smooth_path(path_, .0025, .010), lambda t, i: G.rrect(.0050 - .0006 * t, .026 - .012 * min(1, t * 1.5), .0011, 4), f"PADDLE_{nm}_arm", C_DASH, al_, e, up=V((0, 1, 0)), angle=30); mv_ = Matrix.Translation(-h)
    st_ = lambda x0, x1, y, r, n=12: [(x1 + r * math.cos(a), y + r * math.sin(a)) for a in np.linspace(-math.pi / 2, math.pi / 2, n)] + [(x0 + r * math.cos(a), y + r * math.sin(a)) for a in np.linspace(math.pi / 2, 3 * math.pi / 2, n)]; cut(arm, [tool([mir(st_(120, 133, 15, 3.2)), mir(circ(109, 14.8, 2.9))], -80, -40, ed_, mv_, e)])
    ax_ = lambda y=0.0: cols(V((1, 0, 0)), V((0, 0, -1)), V((0, 1, 0)), V((s * PX / 1000, y / 1000, PZ / 1000))); mm3 = lambda P: [(a / 1000, b / 1000) for a, b in P]
    G.lathe(mm3([(2.5, -7), (6.7, -7), (7.3, -6.4), (7.3, 6.4), (6.7, 7), (2.5, 7)]), f"PADDLE_{nm}_boss", C_DASH, al_, mv_ @ ax_(YC), e, 48, 30, caps=False)
    ck_ = [(77.5, -81), (100.5, -98.5), (106.5, -85), (105, -70), (94, -61.5)] + [(PX + 7.8 * math.cos(a), PZ + 7.8 * math.sin(a)) for a in np.linspace(math.radians(-22), math.radians(202), 26)] + [(69.8, -66)]
    for y in (YC + 15.6, YC - 15.6):
        P_ = mir(ck_); P_ = P_ if G.poly_area(P_) > 0 else list(reversed(P_)); hl_ = mir(circ(89.5, -78.5, 4.6)); hl_ = hl_ if G.poly_area(hl_) < 0 else list(reversed(hl_)); o = flat([[(x / 1000, z / 1000) for x, z in P_], [(x / 1000, z / 1000) for x, z in hl_]], .0020, f"PADDLE_{nm}_yoke", al_, yz_(y), C_DASH, .0006, pb_, 0); o.data.materials.append(ed_)
        for p in o.data.polygons:
            if .2 < abs(p.normal.y) < .97: p.material_index = 1
    G.lathe(mm3([(0, 18.6), (1.5, 18.6), (1.6, 20.9), (3.3, 20.9), (4.1, 20.2), (4.1, 17.7), (2.5, 17.7), (2.5, -17.7), (3.9, -17.7), (3.9, -19.2), (0, -19.2)]), f"PADDLE_{nm}_pin", C_DASH, M.steel, ax_(YC), pb_, 40, 30)
    for k in (1, -1):      # torsion springs: hook over the arm, four turns round the pin, long leg down the cheek
        yy = lambda y: YC + k * (y - YC); th = np.linspace(75, 180 + 360 * 4, 150); H_ = [(PX + 15.5, 16.8, PZ - .8), (PX + 14.6, 21.2, PZ + .9), (PX + 11, 22.0, PZ + 2.1)] + [(PX + 5.0 * math.cos(math.radians(a)), 22.0 + 5.0 * i / 149, PZ + 5.0 * math.sin(math.radians(a))) for i, a in enumerate(th)] + [(PX - 5.0, 27.0, PZ - 8), (PX - 4.2, 27.0, PZ - 17), (PX - 1.5, 27.0, PZ - 18.5)]; G.sweep([V((s * x / 1000, yy(y) / 1000, z / 1000)) for x, y, z in H_], G.circle(.00052, 9), f"PADDLE_{nm}_spring", C_DASH, M.steel, pb_, angle=80)
    BR_ = Matrix.Translation((s * .0985, YC / 1000, -.0668)); G.box((.0120, .0280, .0072), f"PADDLE_{nm}_bridge", C_DASH, al_, BR_, pb_, .0007, 3); G.lathe(mm3([(0, 5.4), (4.2, 5.4), (4.5, 5.1), (4.5, 3.4), (0, 3.4)]), f"PADDLE_{nm}_magnet", C_DASH, M.chrome if hasattr(M, "chrome") else M.steel, BR_, pb_, 40, 30); G.lathe(mm3([(0, 5.7), (4.4, 5.7), (4.7, 6.0), (4.7, 7.0), (0, 7.0)]), f"PADDLE_{nm}_striker", C_DASH, M.steel, mv_ @ BR_, e, 40, 30)
    ft = cols(V((.80, 0, -s * .60)), V((0, 1, 0)), V((s * .60, 0, .80)), V((s * .0800, .0140, -.1030))); G.box((.0265, .0352, .0045), f"PADDLE_{nm}_yokebase", C_DASH, al_, ft @ Matrix.Translation((0, 0, .0152)), pb_, .0007, 3)
for o in [o for o in bpy.data.objects if o.name.startswith("PADDLE_foot_bolt")]: n_ = (V((.60 if (o.matrix_world @ o.data.vertices[0].co).x > SC_.x else -.60, 0, .80))); o.data.transform(Matrix.Translation(o.matrix_local.to_3x3().inverted() @ n_ * .0045)); o.data.update()
# ---------- 2. sewing thread: every stitch becomes three strands laid round each other
def rethread(o, r_=None):
    me = o.data; par = list(range(len(me.vertices)))
    def f_(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for ed in me.edges: a, b = f_(ed.vertices[0]), f_(ed.vertices[1]); par[a] = b
    I_ = {}; [I_.setdefault(f_(i), []).append(i) for i in range(len(par))]; co = np.array([v.co[:] for v in me.vertices]); bm = bmesh.new(); n = 0
    for ids in I_.values():
        P = co[ids]; c = P.mean(0); u, sv, vt = np.linalg.svd(P - c, full_matrices=False); t = (P - c) @ vt[0]; w = (P - c) @ vt[1]; L_ = np.ptp(t)
        if len(ids) < 12 or L_ < .0012 or L_ > .012 or np.ptp(w) > L_ * .6: continue
        r = min(np.ptp(w), .0011) / 2 if r_ is None else r_; z_ = (P - c) @ vt[2]; bins = np.linspace(t.min() + r * .4, t.max() - r * .4, 14); wt = [np.exp(-.5 * ((t - b) / (L_ * .13)) ** 2) for b in bins]; Q = [V((c + vt[0] * b + vt[1] * float((w * q).sum() / q.sum()) + vt[2] * float((z_ * q).sum() / q.sum())).tolist()) for b, q in zip(bins, wt)]; F = G.frames(Q, V(vt[2].tolist())); m = len(Q)
        for k in range(3):
            R_ = []
            for i, p in enumerate(Q): a = 2 * math.pi * (k / 3 + 1.35 * i / (m - 1)); T_, N_, B_ = F[i]; z = r * .50; cc = p + N_ * z * math.cos(a) + B_ * z * math.sin(a); tp = .75 if i in (0, m - 1) else 1; R_.append([bm.verts.new(cc + (N_ * math.cos(b) + B_ * math.sin(b)) * r * .60 * tp) for b in np.linspace(0, 6.283, 8)[:-1]])
            for x, y in zip(R_, R_[1:]):
                for i in range(7): bm.faces.new((x[i], x[(i + 1) % 7], y[(i + 1) % 7], y[i]))
            bm.faces.new(R_[0]); bm.faces.new(R_[-1])
        n += 1
    if not n: bm.free(); return 0
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(me); bm.free(); me.polygons.foreach_set("use_smooth", [True] * len(me.polygons)); me.update(); return n
ST_N = {o.name: rethread(o) for o in list(bpy.data.objects) if o.type == "MESH" and "stitch" in o.name.lower() and not o.name.startswith("SEAT") and not o.name.endswith("_hole") and len(o.data.vertices) < 400000}; print("NOTE REEL threads", ST_N)
# ---------- 3. seen from the bonnet: a dull seat shell (the lamp SUN stood in its clear coat), a mirror back of structured black plastic
for m_ in [M.carbon_seat_r, M.carbon_seat]:
    for n in m_.node_tree.nodes:
        if n.type == "BSDF_PRINCIPLED": n.inputs["Coat Weight"].default_value = .06; [m_.node_tree.links.remove(l) for l in list(n.inputs["Coat Weight"].links)]; [m_.node_tree.links.remove(l) for l in list(n.inputs["Coat Roughness"].links)]; n.inputs["Coat Roughness"].default_value = .45; n.inputs["Specular IOR Level"].default_value = .10
for nm in ("MIRROR_HOUSING", "MIRROR_ARM"):
    o = bpy.data.objects.get(nm)
    if o: [o.data.materials.__setitem__(i, M.frame_matt) for i, m_ in enumerate(o.data.materials) if m_ == M.satin]
# ---------- 4. the rev counter at arm's length: sharper picture, behind it the grid of the panel (0.32 mm), which fades out beyond half a metre
sm_ = M.scr_cluster; nt = sm_.node_tree; pb = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"); mp_ = [l.from_node for n in nt.nodes if n.type == "TEX_IMAGE" and n.image and n.image.source == "SEQUENCE" for l in n.inputs[0].links]
for q in mp_:
    if q.type == "MAPPING": q.inputs["Location"].default_value = [v * .30 for v in q.inputs["Location"].default_value]
def nn(kind, ins={}, **a):
    q = nt.nodes.new("ShaderNode" + kind); [setattr(q, k, v) for k, v in a.items()]
    for k, v in ins.items(): nt.links.new(v, q.inputs[k]) if hasattr(v, "links") else setattr(q.inputs[k], "default_value", v)
    return q
ma = lambda op, a, b=0.0: nn("Math", {0: a, 1: b}, operation=op).outputs[0]; uv_ = nn("UVMap").outputs[0]; xy_ = nn("SeparateXYZ", {0: uv_}).outputs; fx, fy = ma("FRACT", ma("MULTIPLY", xy_[0], 1024.0)), ma("FRACT", ma("MULTIPLY", xy_[1], 512.0)); bar = lambda a, b: ma("MULTIPLY", ma("GREATER_THAN", fx, a), ma("LESS_THAN", fx, b)); row = ma("LESS_THAN", fy, .84); rgb = nn("CombineXYZ", {0: ma("MULTIPLY", bar(.02, .31), row), 1: ma("MULTIPLY", bar(.34, .64), row), 2: ma("MULTIPLY", bar(.67, .96), row)}).outputs[0]
near_ = nn("MapRange", {"Value": nn("CameraData").outputs["View Distance"], "From Min": .34, "From Max": .52, "To Min": .62, "To Max": 0.0}).outputs[0]; mx_ = nn("Mix", {0: near_}, data_type="VECTOR"); i_ = [q for q in mx_.inputs if q.enabled]; i_[1].default_value = (1, 1, 1); nt.links.new(nn("VectorMath", {0: rgb, "Scale": 3.1}, operation="SCALE").outputs[0], i_[2]); s_ = pb.inputs["Emission Color"]; old_ = s_.links[0].from_socket; nt.links.new(nn("VectorMath", {0: old_, 1: [q for q in mx_.outputs if q.enabled][0]}, operation="MULTIPLY").outputs[0], s_)
# ---------- 5. the pane from outside: a clear, weak, sharp mirror image instead of a milky one; black edge print that only an outside ray sees; mud with relief
gm = M.glass_wind.node_tree; gl_ = next(n for n in gm.nodes if n.type in ("BSDF_GLOSSY", "BSDF_ANISOTROPIC")); mixn = gl_.outputs[0].links[0].to_node; fac = mixn.inputs[0].links[0].from_socket
def gn(kind, ins={}, **a):
    q = gm.nodes.new("ShaderNode" + kind); [setattr(q, k, v) for k, v in a.items()]
    for k, v in ins.items(): gm.links.new(v, q.inputs[k]) if hasattr(v, "links") else setattr(q.inputs[k], "default_value", v)
    return q
inc_ = gn("VectorTransform", {0: gn("NewGeometry").outputs["Incoming"]}, vector_type="VECTOR", convert_from="WORLD", convert_to="OBJECT").outputs[0]; outs = gn("Math", {0: gn("VectorMath", {0: inc_, 1: (0, .35, .93)}, operation="DOT_PRODUCT").outputs[1], 1: 0.0}, operation="GREATER_THAN").outputs[0]; k_ = gn("MapRange", {"Value": outs, "To Min": 1.0, "To Max": .30}); ro = gn("MapRange", {"Value": outs, "To Min": gl_.inputs["Roughness"].default_value, "To Max": 0.0}); gm.links.new(gn("Math", {0: fac, 1: k_.outputs[0]}, operation="MULTIPLY").outputs[0], mixn.inputs[0]); gm.links.new(ro.outputs[0], gl_.inputs["Roughness"])
for i in [i for i in bpy.data.images if str(i.get("glass_src", "")).startswith("dirt_")]: bpy.data.images.remove(i)
GLS_.TEX.insert(0, os.path.expanduser("~/ring/cockpit_wip/tex_reel")); dk = bpy.data.objects["DIRT_glass_wind"]; dk["reel"] = 1; GLS_.dirt(); print("NOTE REEL edge print", GLS_.frit(dk)); print("NOTE REEL stage %.1f s" % (_tm.time() - T0_))
# ---------- 6. console trim and switch box meet the leather in one clean line
BV6 = __import__("mathutils").bvhtree.BVHTree; pw3 = __import__("mathutils").interpolate.poly_3d_calc; LEA = bpy.data.objects["Interior_Interior_0"]; fzv = np.vectorize(fz); s01 = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
def per_(A, s):
    """smooth a closed row of samples (n, or n x k) with a Gaussian of s steps"""
    x = np.arange(-int(4 * s), int(4 * s) + 1); k = np.exp(-.5 * (x / s) ** 2); k /= k.sum(); m = len(x); B = np.asarray(A, float).reshape(len(A), -1); return np.stack([np.convolve(np.r_[c[-m:], c, c[:m]], k, "same")[m:-m] for c in B.T], 1).reshape(np.shape(A))
def near6(A, Q):
    """for the points Q (n x 2): signed distance from the closed outline A (negative inside) and the place on the outline that is nearest"""
    B = np.roll(A, -1, 0); D = np.full(len(Q), 1e9); W = np.zeros(len(Q)); ins = np.zeros(len(Q), bool); s0 = 0.0
    for a, b in zip(A, B):
        ab = b - a; l = math.hypot(*ab); t = np.clip(((Q - a) @ ab) / (l * l + 1e-12), 0, 1); e = np.hypot(*(Q - a - t[:, None] * ab).T); m = e < D; D[m] = e[m]; W[m] = s0 + t[m] * l; s0 += l
        up = (a[1] > Q[:, 1]) != (b[1] > Q[:, 1]); ins ^= up & (Q[:, 0] < (b[0] - a[0]) * (Q[:, 1] - a[1]) / ((b[1] - a[1]) or 1e-12) + a[0])
    return np.where(ins, -D, D), W
def tree6(F): m = F.inverted() @ LEA.matrix_local; return BV6.FromPolygons([(m @ v.co) * 1000 for v in LEA.data.vertices], [tuple(p.vertices) for p in LEA.data.polygons])
def press(o, F, low, box, lim=3.0):
    """lower the leather o along -z of the frame F by low(C) mm (C: n x 3, mm in F) and split it finely there. The coarse base mesh lives from its smooth normals: every corner keeps the one it had, so that the leather looks as before and neither facets nor folds show"""
    me = o.data; MK = F.inverted() @ o.matrix_local; R3 = MK.to_3x3().normalized(); me.calc_loop_triangles(); P0 = [v.co.copy() for v in me.vertices]; CN = [n.vector.copy() for n in me.corner_normals]; TL = [tuple(t.loops) for t in me.loop_triangles]; TV = [tuple(t.vertices) for t in me.loop_triangles]; bt = BV6.FromPolygons(P0, TV)
    def ky(C): k = C.index(min(C)); return tuple(C[k:] + C[:k])
    OLD = {ky([P0[v].to_tuple() for v in p.vertices]): {P0[me.loops[i].vertex_index].to_tuple(): CN[i] for i in p.loop_indices} for p in me.polygons}; bm = bmesh.new(); bm.from_mesh(me); loc = lambda: np.array([(MK @ v.co)[:] for v in bm.verts]) * 1000; inbox = lambda c: c[:, 0].max() > box[0] and c[:, 0].min() < box[1] and c[:, 1].max() > box[2] and c[:, 1].min() < box[3] and c[:, 2].max() > -45 and c[:, 2].min() < 45
    for _ in range(10):
        bm.verts.index_update(); bm.normal_update(); C = loc(); cand, S_, own = [], [], []
        for f in bm.faces:
            c = C[[v.index for v in f.verts]]
            if not inbox(c) or (R3 @ f.normal).z < .1: continue
            le = {e: float(np.linalg.norm(C[e.verts[0].index] - C[e.verts[1].index])) for e in f.edges}; e_ = [e for e, l in le.items() if l > lim]
            if not e_: continue
            n = min(60, int(max(le.values()) / lim) + 2); i, j = np.mgrid[0:n + 1, 0:n + 1]; m = i + j <= n; u, v = (i[m] / n)[:, None], (j[m] / n)[:, None]
            for k in range(1, len(c) - 1): S_.append(c[0] + u * (c[k] - c[0]) + v * (c[k + 1] - c[0])); own.append(np.full(len(u), len(cand)))
            cand.append(e_)
        if not cand: break
        mx = np.zeros(len(cand)); np.maximum.at(mx, np.concatenate(own), np.abs(low(np.concatenate(S_)))); E = {e for k, es in enumerate(cand) if mx[k] > .02 for e in es}
        if not E: break
        bmesh.ops.subdivide_edges(bm, edges=list(E), cuts=1, use_grid_fill=True); bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
    bm.verts.index_update(); bm.normal_update(); C = loc(); L = low(C); upv = {v.index for f in bm.faces if (R3 @ f.normal).z > .1 for v in f.verts}; L = np.array([l if i in upv and abs(l) > .003 else 0.0 for i, l in enumerate(L)]); NN = []; new = 0
    for f in bm.faces:
        q = [v.co.to_tuple() for v in f.verts]; ref = OLD.get(ky(q)); mid = f.calc_center_median(); new += ref is None
        for v, p in zip(f.verts, q):
            if ref: n = ref[p]
            else:
                pt = v.co.lerp(mid, .02); h = min(bt.find_nearest_range(pt, 3e-4) or [bt.find_nearest(pt)], key=lambda r: (r[1].dot(f.normal) < 0, r[3])); w = [max(0.0, x) for x in pw3([P0[k] for k in TV[h[2]]], v.co)]; n = sum((CN[k] * x for k, x in zip(TL[h[2]], w)), V((0, 0, 0))).normalized()
            NN.append(n[:])
    Mb = MK.inverted()
    for v in bm.verts:
        if L[v.index]: c = C[v.index]; v.co = Mb @ (V((c[0], c[1], c[2] - L[v.index])) / 1000)
    bm.to_mesh(me); bm.free(); me.update(); me.normals_split_custom_set(NN); return dict(moved=int((L != 0).sum()), new_faces=new, down_mm=round(float(L.max()), 2), up_mm=round(float(-L.min()), 2))
OA = np.array(OUTR, float); OS = np.r_[0, np.cumsum(np.hypot(*(np.roll(OA, -1, 0) - OA).T))]; ST = np.arange(0, OS[-1], 1.0); PT = np.stack([np.interp(ST, OS, np.r_[OA[:, i], OA[0, i]]) for i in (0, 1)], 1); TN = np.roll(PT, -1, 0) - np.roll(PT, 1, 0); TN /= np.hypot(*TN.T)[:, None]; ON = np.stack([TN[:, 1], -TN[:, 0]], 1)
def rel6():
    """how high the leather stands beside the trim, measured from the trim's face (its upper edge is at 1.1, its underside at -1.4 mm)"""
    T_ = tree6(KC_); R_ = np.full(len(ST), -99.0)
    for o_ in (-1.2, -.6, 0, .6, 1.2):
        for i, (x, y) in enumerate((PT + ON * o_).tolist()): h = T_.ray_cast(V((x, y, 30)), V((0, 0, -1)))[0]; R_[i] = max(R_[i], h.z - fz(x, y)) if h and h.z - fz(x, y) > -12 else R_[i]
    return R_
low_ = PT[:, 1] < 126; R0 = rel6(); A6 = np.clip(R0 + 1.6, 0, 5) * (1 - s01(126, 148, PT[:, 1])); A6 = per_(np.max([np.roll(A6, k) for k in range(-6, 7)], 0), 4.0)      # at the top the trim runs under the toggle frame: nothing to do there
def low6(C): d, s = near6(OA, C[:, :2]); return np.interp(s, np.r_[ST, OS[-1]], np.r_[A6, A6[0]]) * np.clip(1 - (np.maximum(d, .4) - .4) / 18, 0, 1) ** 3 * (1 - s01(9, 16, np.abs(C[:, 2] - fzv(C[:, 0], C[:, 1])))) * (d > -9)
print("NOTE REEL leather rolls under the trim", press(LEA, KC_, low6, (-125, 125, -120, 160)), "height beside the trim mm before %.1f .. %.1f, now %.1f .. %.1f" % (R0[low_ & (R0 > -90)].min(), R0[low_].max(), *(lambda r: (r[low_ & (r > -90)].min(), r[low_].max()))(rel6())))
tr_ = bpy.data.objects["CONSOLE_trim"]; TT = BV6.FromPolygons([(KC_.inverted() @ tr_.matrix_local @ v.co) * 1000 for v in tr_.data.vertices], [tuple(p.vertices) for p in tr_.data.polygons]); bpy.data.objects.remove(bpy.data.objects["CONSOLE_trim_gasket"]); oc_ = G.resample([V((x, y, 0)) for x, y in OUTR + OUTR[:1]], 1.5)[:-1]; oc_ = [(p.x, p.y) for p in oc_]
hz6 = per_(np.array([(lambda h: h.z if h else fz(*p) + 1.1)(TT.ray_cast(V((*q, 30)), V((0, 0, -1)))[0]) for p, q in zip(oc_, insv(oc_, [1.6] * len(oc_)))]), 2.0); G.sweep([KC_ @ V((x / 1000, y / 1000, (h - 2.95) / 1000)) for (x, y), h in zip(insv(oc_, [.35] * len(oc_)), hz6)], G.circle(.00085, 10), "CONSOLE_trim_gasket", C_DASH, M.rubber, ROOT, closed=True)      # dense, so that it follows the curve of the trim instead of cutting its corners
# the switch box stands on a thin rubber gasket. The dash under it is six coarse faces: the gasket lies on one smooth surface laid through them
hs_ = bpy.data.objects["SWP_housing"]; HP = np.array([((PW.inverted() @ hs_.matrix_local @ v.co) * 1000)[:] for v in hs_.data.vertices]); nr = len(HP) // 5; BU = [HP[:nr], HP[nr:2 * nr]]; LH = np.r_[0, np.cumsum(np.linalg.norm(np.roll(BU[0], -1, 0) - BU[0], axis=1))]; ns = int(LH[-1]); sq = np.arange(ns) * LH[-1] / ns; b6, u6 = (np.stack([np.interp(sq, LH, np.r_[A[:, i], A[0, i]]) for i in range(3)], 1) for A in BU); TP = tree6(PW)
def ray6(Q): return np.array([(lambda h: h.z if h else np.nan)(TP.ray_cast(V((x, y, 30)), V((0, 0, -1)))[0]) for x, y in Q[:, :2].tolist()])
o6 = (b6 - u6)[:, :2]; o6 /= np.hypot(*o6.T)[:, None]; KS = (-8, -4, -1, 1, 3, 5, 9, 13, 17); smp = np.concatenate([b6[:, :2] + o6 * k for k in KS]); wt = np.repeat([1.0 if -2 < k < 6 else .45 for k in KS], ns); zz = ray6(smp); ok = np.isfinite(zz); TM = [(i, j) for i in range(5) for j in range(5 - i)]; dsg = lambda x, y: np.stack([(x / 85) ** i * (y / 35) ** j for i, j in TM], 1); cf = np.linalg.lstsq(dsg(*smp[ok].T) * wt[ok, None], zz[ok] * wt[ok], rcond=None)[0]; zs6 = lambda Q: dsg(Q[:, 0], Q[:, 1]) @ cf; t6 = np.ones(ns)
for _ in range(12): p6 = u6 + (b6 - u6) * t6[:, None]; t6 = t6 + (zs6(p6) - p6[:, 2]) / (b6 - u6)[:, 2]
p6 = u6 + (b6 - u6) * t6[:, None]; ex, ey = np.array([[.5, 0, 0]]), np.array([[0, .5, 0]]); n6 = np.stack([zs6(p6 - ex) - zs6(p6 + ex), zs6(p6 - ey) - zs6(p6 + ey), np.ones(ns)], 1); n6 /= np.linalg.norm(n6, axis=1)[:, None]; g6 = np.roll(p6, -2, 0) - np.roll(p6, 2, 0); a6 = np.cross(g6, n6); a6 /= np.linalg.norm(a6, axis=1)[:, None]; a6 *= np.sign((a6 * (p6 - p6.mean(0))).sum(1))[:, None]
PF_ = [(-1.7, -1.4), (2.4, -2.6), (2.4, .55), (2.27, .88), (2.0, 1.12), (1.6, 1.24), (.4, 1.32), (-1.7, 1.32)]; bm = bmesh.new(); RR6 = [[bm.verts.new(PW @ (V((p6[i] + a6[i] * a + n6[i] * b).tolist()) / 1000)) for a, b in PF_] for i in range(ns)]
for a, b in zip(RR6, RR6[1:] + RR6[:1]):
    for i in range(len(PF_)): j = (i + 1) % len(PF_); bm.faces.new((a[i], a[j], b[j], b[i]))
bmesh.ops.recalc_face_normals(bm, faces=bm.faces); gk = M.rubber.copy(); gk.name = "ck_gasket"; next(n for n in gk.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Specular IOR Level"].default_value = .07; G.obj("SWP_housing_flange", bm, C_KIT, gk, ROOT, True, 40); [bpy.data.objects.remove(o) for o in [o for o in bpy.data.objects if o.name.startswith("SWP_housing_joint")]]
def low7(C): d = near6(p6[:, :2], C[:, :2])[0]; q = C[:, 2] - zs6(C); return q * (1 - s01(4.5, 16, d)) * s01(-13, -5, d) * (1 - s01(3, 5, np.abs(q)))
lp6 = p6 + a6 * 2.4; r0_ = ray6(lp6) - zs6(lp6); print("NOTE REEL dash brought onto the smooth surface beside the gasket", press(LEA, PW, low7, (-110, 110, -60, 60)), "it was off by mm %.2f .. %.2f" % (np.nanmin(r0_), np.nanmax(r0_))); TP = tree6(PW); rs6 = ray6(lp6) - zs6(lp6); lf6 = p6[:, 0] < p6[:, 0].min() + 8; print("NOTE REEL gasket stations", ns, "dash against its smooth surface at the gasket's outer edge mm %.2f .. %.2f" % (np.nanmin(rs6), np.nanmax(rs6)), "| left end %.2f .. %.2f" % (np.nanmin(rs6[lf6]), np.nanmax(rs6[lf6])), "| no dash under it at", int(np.isnan(rs6).sum()), "stations")
