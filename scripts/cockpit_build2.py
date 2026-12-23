# executed inside cockpit_build.py's namespace (stage 2): dash, console, displays, kit, glazing, body, materials of the base shell
FONT = lambda n: bpy.data.fonts.load(os.path.join(R, "assets/fonts", n), check_existing=True)
def text(s, size, M4, name, mat, col=C_DASH, font="SairaCondensed-SemiBold.ttf", ext=0.00004, align="CENTER", parent=ROOT):
    c = bpy.data.curves.new(name, "FONT"); c.body = s; c.size = size; c.align_x = align; c.align_y = "CENTER"; c.extrude = ext; c.font = FONT(font); c.resolution_u = 3; o = bpy.data.objects.new("tmp", c); sc.collection.objects.link(o); bpy.context.view_layer.update()
    me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get())); bpy.data.objects.remove(o); me.transform(M4); me.materials.clear(); return G.obj(name, me, col, mat, parent, False)
def flat(splines, ext, name, mat, M4, col=C_DASH, bevel=.0004, parent=ROOT, res=2):
    """2D outlines (first = outer, rest = holes) -> bevelled plate, thickness 2*ext centred on local z=0"""
    c = bpy.data.curves.new(name, "CURVE"); c.dimensions = "2D"; c.fill_mode = "BOTH"; c.extrude = max(ext - bevel, 0); c.bevel_depth = bevel; c.bevel_resolution = res; c.offset = -bevel
    for p in splines:
        s = c.splines.new("POLY"); s.points.add(len(p) - 1); s.use_cyclic_u = True
        for q, a in zip(s.points, p): q.co = (a[0], a[1], 0, 1)
    o = bpy.data.objects.new("tmp", c); sc.collection.objects.link(o); bpy.context.view_layer.update(); me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get())); bpy.data.objects.remove(o); me.transform(M4); me.materials.clear(); return G.obj(name, me, col, mat, parent, True, 35)
def frame_of(px, pl, xref=V((1, 0, 0))):
    P = [on_plane(p, pl) for p in px]; o = sum(P, V()) / len(P); n = pl[1].normalized(); x = (xref - n * n.dot(xref)).normalized(); y = n.cross(x); return Matrix(((x.x, y.x, n.x, o.x), (x.y, y.y, n.y, o.y), (x.z, y.z, n.z, o.z), (0, 0, 0, 1))), [((p - o).dot(x), (p - o).dot(y)) for p in P]
def key(px, pl, h, name, mat, r=.002, col=C_DASH, **k):
    M4, P = frame_of(px, pl); P = P if G.poly_area(P) > 0 else list(reversed(P)); P = G.round_poly(P, r) if r else P; return G.pillow(P, h, name, col, mat, M4, ROOT, **k), M4, P
def ell(a, b, n=40, x=0, y=0): return [(x + a * math.cos(2 * math.pi * k / n), y + b * math.sin(2 * math.pi * k / n)) for k in range(n)]
def T3(M4, x=0, y=0, z=0): return M4 @ Matrix.Translation((x, y, z))
def quad(M4, w, h, name, mat, col, parent=ROOT, uv=(0, 0, 1, 1), z=0):
    bm = bmesh.new(); l = bm.loops.layers.uv.new("UVMap"); v = [bm.verts.new((sx * w / 2, sy * h / 2, z)) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; f = bm.faces.new(v)
    for lp, q in zip(f.loops, ((uv[0], uv[1]), (uv[2], uv[1]), (uv[2], uv[3]), (uv[0], uv[3]))): lp[l].uv = q
    bm.transform(M4); return G.obj(name, bm, col, mat, parent, False)
def conform(px, off, name, mat, planes, step=4.0, thick=.0016, col=C_DASH):
    """panel that follows the faceted console top: polygon in hero pixels, triangulated, dropped on the upper envelope of the facet planes"""
    from mathutils.geometry import delaunay_2d_cdt
    B2 = []; n = len(px)
    for a, b in zip(px, px[1:] + px[:1]): m = max(1, int(math.dist(a, b) / step)); B2 += [(a[0] + (b[0] - a[0]) * k / m, a[1] + (b[1] - a[1]) * k / m) for k in range(m)]
    xs, ys = [p[0] for p in px], [p[1] for p in px]; I = []
    def inside(x, y): return sum(((a[1] > y) != (b[1] > y)) and x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0] for a, b in zip(px, px[1:] + px[:1])) % 2 == 1
    y = min(ys) + step / 2
    while y < max(ys):
        x = min(xs) + step / 2
        while x < max(xs):
            if inside(x, y) and min(math.dist((x, y), b) for b in B2) > step * .6: I.append((x, y))
            x += step
        y += step
    vv = [V(p) for p in B2 + I]; ed = [(k, (k + 1) % len(B2)) for k in range(len(B2))]; r = delaunay_2d_cdt(vv, ed, [], 1, 1e-6); q = [env(p.x, p.y, planes, off) for p in r[0]]; bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap"); bv = [bm.verts.new(p) for p in q]
    for f in r[2]:
        try: bm.faces.new([bv[i] for i in f])
        except ValueError: pass
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); up = sum((f.normal for f in bm.faces), V());
    if up.dot(planes[0][1]) < 0: bmesh.ops.reverse_faces(bm, faces=bm.faces)
    be = [e for e in bm.edges if e.is_boundary]; ex = bmesh.ops.extrude_edge_only(bm, edges=be); dn = [g for g in ex["geom"] if isinstance(g, bmesh.types.BMVert)]
    for g in dn: g.co -= planes[0][1] * thick
    x = (V((1, 0, 0)) - planes[0][1] * planes[0][1].x).normalized(); yv = planes[0][1].cross(x)
    for f in bm.faces:
        for lp in f.loops: lp[uvl].uv = (lp.vert.co.dot(x), lp.vert.co.dot(yv))
    return G.obj(name, bm, col, mat, ROOT, True, 30)
def env(x, y, planes, off=0):
    d = V(C.ray(x, y)); p = V(C.POS); t, i = max(((o - p).dot(n) / d.dot(n), i) for i, (o, n) in enumerate(planes)); return p + d * t + planes[i][1] * off

# ================================================================= 5. centre console
P0 = plane_px([(1110, 771), (1165, 773), (1088, 748), (1180, 757), (1120, 617), (1213, 641), (1097, 652), (1226, 657)])
PL = plane_px([(1060, 652), (1085, 652), (1052, 690), (1072, 690), (1045, 715), (1062, 712)]); PR = plane_px([(1240, 690), (1232, 708), (1222, 735), (1212, 748), (1247, 697)])
print("NOTE console planes", [tuple(round(c, 3) for c in p[1]) for p in (P0, PL, PR)])
FAC = [P0, PL, PR]
stalks = take(io, [3228, 9587], "STALKS", C_DASH); paddles = take(io, [9376, 4188], "PADDLES", C_DASH)      # own objects: rounded off and given their own finish below
knobs = take(io, [12669, 12402, 12022, 13574], "x_knobs"); bpy.data.objects.remove(knobs)
tog = island_ids(io, lambda a, b, n: a[0] > -.10 and b[0] < .10 and a[1] > .548 and b[1] < .592 and a[2] > .582 and b[2] < .622 and n < 90); print("NOTE toggle islands", len(tog))
if tog: bpy.data.objects.remove(take(io, tog, "x_toggles"))
trim_px = [(1098, 590), (1024, 721), (1046, 744), (1104, 781), (1222, 781), (1236, 766), (1277, 631), (1287, 592), (1281, 606), (1252, 607), (1108, 578)]
def cut_hole(o, M4, P, depth=.03, nmin=.1):
    """bisect the base mesh along a polygon and drop the faces inside it (nmin: how much a face must look along the polygon normal)"""
    bm = bmesh.new(); bm.from_mesh(o.data); inv = M4.inverted(); rmax = max(math.hypot(*p) for p in P) * 1.5; n = M4.to_3x3() @ V((0, 0, 1))
    for a, b in zip(P, P[1:] + P[:1]):
        near = [f for f in bm.faces if (lambda c: math.hypot(c.x, c.y) < rmax + .05 and abs(c.z) < depth)(inv @ f.calc_center_median()) and f.normal.dot(n) > nmin]; e = V((b[0] - a[0], b[1] - a[1], 0)); nr = M4.to_3x3() @ V((e.y, -e.x, 0)).normalized(); g = list({x for f in near for x in (*f.verts, *f.edges)}) + near; bmesh.ops.bisect_plane(bm, geom=g, dist=1e-6, plane_co=M4 @ V((a[0], a[1], 0)), plane_no=nr)
    def ins(c): return sum(((a[1] > c.y) != (b[1] > c.y)) and c.x < (b[0] - a[0]) * (c.y - a[1]) / (b[1] - a[1]) + a[0] for a, b in zip(P, P[1:] + P[:1])) % 2 == 1
    bad = [f for f in bm.faces if (lambda c: abs(c.z) < depth and ins(c))(inv @ f.calc_center_median()) and f.normal.dot(n) > nmin]; bmesh.ops.delete(bm, geom=bad, context="FACES"); bm.to_mesh(o.data); bm.free(); return len(bad)
Mt_, Pt_ = frame_of(trim_px, P0); Pt_ = Pt_ if G.poly_area(Pt_) > 0 else list(reversed(Pt_)); Pt_ = G.inset_poly(Pt_, .0015); pass      # the cut is made by cockpit_console.py, with the real outline
conform(trim_px, .0010, "CONSOLE_trim", M.carbon_trim, FAC, 4.0)
b3 = [env(*p, FAC, .0011) for p in trim_px]; G.sweep(G.resample(b3 + [b3[0]], .003), G.circle(.0007, 8), "CONSOLE_trim_seam", C_DASH, M.seam, ROOT)
plate_px = [(1131, 597), (1240, 620), (1233, 646), (1175, 773), (1106, 778), (1057, 747), (1067, 734), (1112, 607)]
key(plate_px, P0, .0032, "CONSOLE_plate", M.alu, .0025, bevel=.0009, base=-.001)
for p in ((1115, 638), (1209, 657), (1077, 741), (1168, 764)):
    M4, _ = frame_of([p, (p[0] + 1, p[1])], P0); G.lathe([(0, .0032), (.0034, .0032), (.0036, .0036), (.0034, .0044), (.0021, .0046), (.0019, .0036), (0, .0036)], "CONSOLE_screw", C_DASH, M.bolt, M4, ROOT, 28)
# brake lever slot, start button under its flip cover
key([(1122, 606), (1134, 600), (1208, 611), (1226, 628), (1217, 635), (1205, 628), (1135, 617), (1124, 613)], P0, .0040, "CONSOLE_epb_well", M.dark_void, .0015, bevel=.0004, base=0); key([(1126, 606), (1136, 602), (1207, 613), (1222, 627), (1216, 631), (1206, 625), (1136, 614)], P0, .0085, "CONSOLE_epb", M.satin, .0018, bevel=.0014, crown=.0004, base=.002)
key([(1143, 625), (1181, 631), (1190, 641), (1180, 670), (1166, 677), (1143, 672), (1133, 652)], P0, .0050, "CONSOLE_start_bezel", M.satin, .0022, bevel=.0010, base=0)
o, MB, _ = key([(1148, 650), (1176, 654), (1172, 666), (1147, 662)], P0, .0072, "CONSOLE_start_button", M.satin, .0025, bevel=.0010, dish=.0006, base=.003)
def loc(M4, px, pl): inv = M4.inverted(); q = [tuple((inv @ on_plane(p, pl)).xy) for p in px]; return q if G.poly_area(q) > 0 else list(reversed(q))
MS, _ = frame_of([(1145, 628), (1179, 633), (1187, 642), (1180, 665), (1169, 672), (1143, 668), (1135, 650)], P0); oc = G.round_poly(loc(MS, [(1145, 628), (1179, 633), (1187, 642), (1180, 665), (1169, 672), (1143, 668), (1135, 650)], P0), .0028, 5); wn = G.round_poly(loc(MS, [(1150, 650.5), (1174, 654), (1171, 664.5), (1149, 661.5)], P0), .0014, 4)
flat([oc, list(reversed(wn))], .0032, "CONSOLE_start_cover", M.red_cover, T3(MS, 0, 0, .0092) @ Matrix.Rotation(math.radians(3), 4, "X"), bevel=.0015, res=4); G.box((.020, .0034, .0050), "CONSOLE_start_lip", C_DASH, M.red_cover, T3(MS, .001, max(p[1] for p in oc) - .0020, .0125), ROOT, .0012)
for s_, dy in (("START", .0030), ("ENGINE", 0), ("STOP", -.0030)): text(s_, .0027, T3(MB, 0, dy * .9, .00722), "CONSOLE_start_txt", M.label)
# drive selector pod and knob
key([(1081, 702), (1116, 679), (1158, 683), (1192, 697), (1187, 733), (1159, 739), (1093, 730)], P0, .0066, "CONSOLE_mode_pod", M.satin, .004, bevel=.0014, base=0)
KC = V((0, .3800, .5290)); MK, _ = frame_of([(1135, 702), (1136, 702)], P0); G.lathe([(0, .004), (.0205, .004), (.0205, .0085), (.0192, .0098), (.0178, .0100), (.0172, .0115), (.0172, .0200), (.0165, .0214), (.0150, .0220), (.0122, .0216), (.0112, .0196), (.0070, .0190), (0, .0188)], "CONSOLE_mode_knob", C_DASH, M.rubber, MK, ROOT, 160, knurl=(54, .0007, .0118, .0198)); G.lathe([(.0125, .0216), (.0136, .0223), (.0147, .0220)], "CONSOLE_mode_ring", C_DASH, M.alu_dark, MK, ROOT, 96, caps=False)
for a, s_ in ((-1, "<"), (1, ">")): text(s_, .006, T3(MK, a * .0245, .001, .0067), "CONSOLE_mode_arrow", M.label)
key([(1078, 741), (1090, 738), (1108, 743), (1105, 752), (1094, 754), (1082, 750)], P0, .0064, "CONSOLE_retL", M.satin, .0018, bevel=.0012, base=.002, crown=.0003); o, Mr, _ = key([(1111, 744), (1139, 749), (1160, 757), (1158, 764), (1147, 768), (1132, 760), (1109, 753)], P0, .0064, "CONSOLE_retR", M.satin, .0018, bevel=.0012, base=.002, crown=.0003); text("RETURN", .0050, T3(Mr, -.002, .0005, .0070), "CONSOLE_ret_txt", M.label)
# menu keys, four a side
colL = [[(1055.5, 644.5), (1090, 642), (1086, 659), (1051.5, 659.5)], [(1050, 663), (1084, 662), (1080.5, 678.5), (1045.5, 679)], [(1044, 682.5), (1078, 682), (1073.5, 699), (1038, 699.5)], [(1037, 703), (1071.5, 702.5), (1063, 722), (1046, 719.5)]]
colR = [[(1230, 674.5), (1257, 688.5), (1252, 703.5), (1222.5, 689.5)], [(1220, 693), (1250, 707), (1243, 722), (1212, 707)], [(1206.5, 713.5), (1240.5, 727), (1232.5, 742), (1200, 730)], [(1197.5, 734.5), (1230, 746), (1221, 759), (1190, 750.5)]]
for cs_, pl, names in ((colL, PL, ("NAV", "INFO", "CAR", "SETUP")), (colR, PR, ("RADIO", "MEDIA", "NAME", "TEL"))):
    for px, nm in zip(cs_, names): o, M4, _ = key(px, pl, .0046, "CONSOLE_key_" + nm, M.satin, .0022, bevel=.0014, crown=.0005, base=0); text(nm, .0074, T3(M4, 0, .0002, .0054), "CONSOLE_txt_" + nm, M.label)
MV, _ = frame_of([(1256, 662), (1257, 662)], PR); G.lathe([(0, 0), (.0112, 0), (.0112, .003), (.0098, .004), (.0098, .0135), (.0090, .0148), (.0050, .0143), (0, .0141)], "CONSOLE_vol_knob", C_DASH, M.rubber, MV, ROOT, 112, knurl=(38, .0006, .0045, .0132))
# climate pod
key([(1103, 566), (1118, 553), (1200, 546), (1245, 562), (1285, 583), (1271, 604), (1250, 603), (1108, 575)], P0, .0060, "CONSOLE_climate_pod", M.satin, .004, bevel=.0015, base=-.004)
MC, _ = frame_of([(1195, 569), (1196, 569)], P0); G.lathe([(0, .004), (.0172, .004), (.0172, .0072), (.0160, .0082), (.0146, .0086), (.0143, .0100), (.0143, .0190), (.0134, .0205), (.0095, .0208), (.0088, .0198), (0, .0195)], "CONSOLE_climate_knob", C_DASH, M.rubber, MC, ROOT, 144, knurl=(48, .0006, .0105, .0185)); G.lathe([(.0088, .0201), (.0096, .0212), (.0106, .0208)], "CONSOLE_climate_ring", C_DASH, M.alu_dark, MC, ROOT, 80, caps=False)
for px in ([(1133, 562), (1148, 556), (1170, 556), (1163, 563), (1146, 569)], [(1130, 572), (1146, 571), (1166, 568), (1164, 576), (1148, 580)], [(1215, 571), (1230, 566), (1243, 571), (1237, 580), (1222, 586)], [(1243, 583), (1258, 578), (1270, 584), (1262, 594), (1249, 598)]): key(px, P0, .0098, "CONSOLE_climate_rocker", M.satin, .0016, bevel=.0014, crown=.0006, base=.002)
for (x, y), s_ in (((1118, 565), "AUTO"), ((1181, 588), "OFF"), ((1213, 594), "A/C"), ((1268, 592), "MAX")): M4, _ = frame_of([(x, y), (x + 1, y)], P0); text(s_, .0044, T3(M4, 0, 0, .0062), "CONSOLE_climate_txt", M.label)
# seven toggles between guard fins
TX = V((1, 0, 0)); TN = V((0, -.62, .785)).normalized(); TY = TN.cross(TX); TO = V((0, .5630, .5968)); MT = Matrix(((TX.x, TY.x, TN.x, TO.x), (TX.y, TY.y, TN.y, TO.y), (TX.z, TY.z, TN.z, TO.z), (0, 0, 0, 1))); PT_ = .0246
side = Matrix(((0, 0, 1, 0), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1)))        # local (a,b,h) -> (x=h, y=a, z=b): profiles drawn in y-z, extruded along x
G.box((.176, .030, .006), "TOGGLE_bed", C_DASH, M.satin, T3(MT, 0, -.002, -.003), ROOT, .0015)
for i in range(8): G.pillow(G.round_poly([(-.0135, -.002), (.0125, -.002), (.0130, .0065), (.0060, .0112), (-.0010, .0104), (-.0130, .0028)], .0018, 3), .0014, "TOGGLE_fin", C_DASH, M.satin, T3(MT, -.0861 + PT_ * i, 0, 0) @ side, ROOT, bevel=.0005, base=-.0014)
for i, s_ in enumerate(("WIN", "ESC", "LIFT", "HAZ", "DEF", "LOCK", "WIN")):
    x = -.0738 + PT_ * i; tilt = Matrix.Rotation(math.radians(random.choice((-3, 2, 0, 4))), 4, "X"); L = T3(MT, x, .001, .001) @ tilt
    G.pillow(G.round_poly([(-.0095, -.001), (.0102, -.001), (.0112, .0032), (.0046, .0083), (-.0008, .0087), (-.0092, .0044)], .0016, 3), .0092, "TOGGLE_rocker", C_DASH, M.satin, L @ side, ROOT, bevel=.0007, base=-.0092); G.box((.0168, .0040, .0011), "TOGGLE_tip", C_DASH, M.alu, L @ Matrix.Translation((0, .0063, .0068)) @ Matrix.Rotation(math.radians(-37), 4, "X"), ROOT, .0004, 2)
    lb = T3(MT, x, -.0168, .0042) @ Matrix.Rotation(math.radians(-14), 4, "X"); G.box((.0196, .0110, .0050), "TOGGLE_label", C_DASH, M.satin, lb, ROOT, .0012, 2); text(s_, .0048, T3(lb, 0, 0, .00265), "TOGGLE_txt", M.label)
# centre display: sits proud of whatever the base recess does
sp = [(1174, 459), (1306, 478), (1292, 534), (1167, 513)]; h_ = [S.px(*p)[0] for p in sp]; print("NOTE screen hits", [p and tuple(round(c, 3) for c in p) for p in h_]); SN = V((0, -.80, .60)).normalized()
def tft(px, n, name, mat, bezel, lift, col=C_DASH):
    best = None
    for a in np.linspace(0, 1, 9):
        for b in np.linspace(0, 1, 7):
            u = [px[0][k] * (1 - a) * (1 - b) + px[1][k] * a * (1 - b) + px[2][k] * a * b + px[3][k] * (1 - a) * b for k in (0, 1)]; q = S.px(*u)[0]
            if q: d = q.dot(n); best = d if best is None or d > best else best
    pl = (n * (best + lift), n); M4, P = frame_of(px, pl); w = (abs(P[1][0] - P[0][0]) + abs(P[2][0] - P[3][0])) / 2; hh = (abs(P[0][1] - P[3][1]) + abs(P[1][1] - P[2][1])) / 2; print("NOTE", name, "size mm", round(w * 1000), round(hh * 1000), "at", tuple(round(c, 3) for c in M4.translation))
    quad(M4, w, hh, name, mat, col, z=.0002); flat([G.rrect(w + 2 * bezel, hh + 2 * bezel, .004), list(reversed(G.rrect(w - .001, hh - .001, .0015)))], .0012, name + "_bezel", M.piano, T3(M4, 0, 0, .0003), col); G.box((w + 2 * bezel, hh + 2 * bezel, .008), name + "_back", col, M.satin, T3(M4, 0, 0, -.0050), ROOT, .001); return M4, w, hh
tft(sp, SN, "SCREEN_CENTER", M.scr_center, .006, .0015)

# ================================================================= 6. instrument cluster
disp = B["Display_Display_0"]; lab, fl, co = G.islands(disp.data); v = co[lab == 60]; mn, mx = v.min(0), v.max(0); u_, s_, vt = np.linalg.svd(v - v.mean(0), full_matrices=False); n = V(vt[2]); n = n if n.y < 0 else -n; print("NOTE cluster bbox", mn.round(3), mx.round(3), "normal", [round(c, 3) for c in n])
cu = take(disp, [60], "SCREEN_CLUSTER", C_DASH); me = cu.data; me.materials.clear(); me.materials.append(M.scr_cluster); uvl = me.uv_layers.active or me.uv_layers.new(name="UVMap"); wv, hv = mx[0] - mn[0], mx[2] - mn[2]; k = wv / hv / 2.0
for lp in me.loops: c = me.vertices[lp.vertex_index].co; uvl.data[lp.index].uv = ((c.x - mn[0]) / wv, .5 + ((c.z - mn[2]) / hv - .5) / max(1.0, k) if k > 1 else (c.z - mn[2]) / hv)
bpy.data.objects.remove(disp)

# ================================================================= 7. vents, switch pack, script, seams
def vent(px, fit, name, wheel=0):
    pl = fit if isinstance(fit, tuple) else plane_px(fit); M4, P = frame_of(px, pl); P = P if G.poly_area(P) > 0 else list(reversed(P)); Pr = G.round_poly(P, .003); k = sum(cut_hole(o, M4, P) for o in (io, dm)); print("NOTE vent", name, "cut", k, "mm", round(1000 * (max(p[0] for p in P) - min(p[0] for p in P))), round(1000 * (max(p[1] for p in P) - min(p[1] for p in P))))
    x0, x1, y0, y1 = min(p[0] for p in P), max(p[0] for p in P), min(p[1] for p in P), max(p[1] for p in P); out = G.inset_poly(Pr, -.0017)
    flat([out, list(reversed(G.inset_poly(Pr, .0009)))], .0022, name + "_frame", M.frame_matt, T3(M4, 0, 0, .0004), bevel=.0007, res=3)
    bm = bmesh.new(); a = [bm.verts.new((*p, 0)) for p in G.inset_poly(Pr, .0010)]; b = [bm.verts.new((p[0] * .9, p[1] * .9, -.045)) for p in Pr]; m = len(a)
    for i in range(m): bm.faces.new((a[i], a[(i + 1) % m], b[(i + 1) % m], b[i]))
    bm.faces.new(b); bm.transform(M4); G.obj(name + "_duct", bm, C_DASH, M.dark_void, ROOT, True, 40)
    prof = [(-.0065, -.0004), (-.0055, .0010), (.0055, .0008), (.0065, 0), (.0055, -.0008), (-.0055, -.0010)]; n_ = 5
    def span(y): # horizontal extent of the polygon at height y
        xs = [a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) for a, b in zip(P, P[1:] + P[:1]) if (a[1] > y) != (b[1] > y)]; return min(xs), max(xs)
    for i in range(n_):
        y = y0 + (y1 - y0) * (i + .5) / n_; l, r = span(y); Q = [M4 @ V((q, y, -.0062)) for q in np.linspace(l + .0006, r - .0006, 5)]; G.sweep(Q, [(a * math.cos(.30) - b * math.sin(.30), a * math.sin(.30) + b * math.cos(.30)) for a, b in prof], name + "_blade", C_DASH, M.slat, ROOT, up=M4.to_3x3() @ V((0, 0, 1)), angle=50)
        if i == n_ // 2: G.box((.0105, .0040, .0050), name + "_tab", C_DASH, M.vent_tab, T3(M4, (l + r) / 2, y, .0010), ROOT, .0012)
    for i in range(7): x = x0 + (x1 - x0) * (i + .5) / 7; G.box((.0012, (y1 - y0) * .92, .012), name + "_vane", C_DASH, M.plastic, T3(M4, x, 0, -.022), ROOT, .0003, 1)
    if wheel: Mw = T3(M4, (x1 + .0085) if wheel > 0 else (x0 - .0085), 0, -.0045) @ Matrix.Rotation(math.pi / 2, 4, "Y"); G.lathe([(0, -.0020), (.0088, -.0020), (.0094, -.0014), (.0094, .0014), (.0088, .0020), (0, .0020)], name + "_wheel", C_DASH, M.rubber, Mw, ROOT, 120, knurl=(40, .0006, -.0013, .0013))
vent([(1186, 380), (1245, 388), (1239, 429), (1181, 422)], [(1176, 378), (1250, 385), (1243, 437), (1190, 433), (1215, 380)], "VENT_L", -1); vent([(1268, 391), (1332, 397), (1328, 438), (1262, 431)], [(1262, 390), (1338, 398), (1331, 445), (1290, 442), (1300, 394)], "VENT_R", 1); VF = (V((.613, .856, .703)), V((.13, -.95, .29)).normalized()); vent([(1746, 416), (1790, 420), (1788, 457), (1742, 453)], VF, "VENT_FAR")
try:
    pl = plane_px([(1042, 440), (1100, 444), (1098, 470), (1050, 468), (1070, 455)])
    for i in range(3):
        a, b = 1042 + 20.5 * i, 1042 + 20.5 * (i + 1) - 2.5; o, M4, _ = key([(a, 438 + i * 1.4), (b, 439 + i * 1.4), (b - 1, 471 + i * 1.4), (a + 1, 470 + i * 1.4)], pl, .0045, "SWITCH_bezel", M.slat, .002, bevel=.0012, base=-.004); key([(a + 3, 443 + i * 1.4), (b - 3, 444 + i * 1.4), (b - 4, 466 + i * 1.4), (a + 4, 465 + i * 1.4)], pl, .0078, "SWITCH_rocker", M.sw_rock, .0015, bevel=.0014, base=0, dish=.0008); text(("PIT", "FUEL", "CAM")[i], .0070, T3(M4, -.0004, -.0046, .0075), "SWITCH_txt", M.print_white, C_DASH, "SairaCondensed-Bold.ttf")
except Exception as e: print("NOTE switch pack failed", e)
with bpy.data.libraries.load(f"{R}/assets/bk/script_logo.blend") as (s, d): d.objects = s.objects
lg = [o for o in d.objects if o][0]; sc.collection.objects.link(lg); bpy.context.view_layer.update(); me = bpy.data.meshes.new_from_object(lg.evaluated_get(bpy.context.evaluated_depsgraph_get())); bpy.data.objects.remove(lg)
vs = np.array([v.co[:] for v in me.vertices]); c0 = (vs.min(0) + vs.max(0)) / 2; pl = plane_px([(1470, 480), (1560, 494), (1500, 512), (1545, 480), (1475, 505)]); M4, _ = frame_of([(1512, 495), (1513, 495)], pl); k = .124 / (vs[:, 0].max() - vs[:, 0].min()); me.transform(Matrix.Scale(k, 4) @ Matrix.Translation((-c0[0], -c0[1], -vs[:, 2].min()))); dn_ = M4.to_3x3() @ V((0, 0, 1))
for v in me.vertices:      # drop every vertex on the dash skin so the lettering follows its crown
    q = M4 @ V((v.co.x, v.co.y, 0)); l, n = S.ray(q + dn_ * .04, -dn_); v.co = (l or q) + dn_ * (.0005 + v.co.z * 1.6)
me.update(); me.materials.clear(); G.obj("DASH_script", me, C_DASH, M.chrome, ROOT, True, 40)
def surf_path(px, off=.0004, step=2.0, tgt=None):
    """polyline in hero pixels -> smoothed curve lying on the cabin surface, with surface normals"""
    q = G.spline([V((x, y, 0)) for x, y in px], step); P, N = [], []
    for p in q:
        l, n = (tgt or S).px(p.x, p.y)
        if l and (not P or (l - P[-1]).length < .05): P.append(l); N.append(n)
    for _ in range(3): P = [P[0]] + [(a + b * 2 + c) / 4 for a, b, c in zip(P, P[1:], P[2:])] + [P[-1]]; N = [N[0]] + [((a + b * 2 + c) / 4).normalized() for a, b, c in zip(N, N[1:], N[2:])] + [N[-1]]
    return [p + n * off for p, n in zip(P, N)], N
def stitches(px, name="DASH_stitch", rows=(0,), L=.0044, gap=.0020, r=.00042, mat=None, seam=True, tgt=None, col=C_DASH):
    P, N = surf_path(px, tgt=tgt); s = [0]
    for a, b in zip(P, P[1:]): s.append(s[-1] + (b - a).length)
    def at(d): i = max(0, min(len(s) - 2, int(np.searchsorted(s, d)) - 1)); t = (d - s[i]) / max(1e-9, s[i + 1] - s[i]); return P[i].lerp(P[i + 1], t), N[i], (P[i + 1] - P[i]).normalized()
    bm = bmesh.new()
    for row in rows:
        d = gap + random.uniform(0, .002)
        while d + L < s[-1]:
            a, n, t = at(d); b, n2, _ = at(d + L); w = n.cross(t).normalized(); a, b = a + w * row, b + w * row; sk = w * .00035; pts = [a - n * .0005 - sk, a + n * .00018 - sk * .6, (a + b) / 2 + n * .00050, b + n * .00018 + sk * .6, b - n * .0005 + sk]; F = G.frames(pts, n); R_ = [[bm.verts.new(p + F[i][1] * r * math.cos(q) + F[i][2] * r * math.sin(q)) for q in np.linspace(0, 6.283, 7)[:-1]] for i, p in enumerate(pts)]
            for x, y in zip(R_, R_[1:]):
                for q in range(6): bm.faces.new((x[q], x[(q + 1) % 6], y[(q + 1) % 6], y[q]))
            d += L + gap + random.uniform(-.0002, .0002)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); G.obj(name, bm, col, mat or M.stitch, ROOT, True, 180)
    if seam: G.sweep(P, G.circle(.00055, 6), name + "_seam", col, M.seam, ROOT)
stitches([(1377, 498), (1450, 505), (1560, 522), (1660, 544), (1755, 567)], rows=(-.0028, .0028)); stitches([(1146, 350), (1250, 369), (1390, 379), (1560, 392), (1720, 403), (1788, 404)], rows=(.0035,), seam=False); stitches([(1003, 262), (1050, 276), (1086, 318), (1106, 352), (1108, 372)], rows=(0,), seam=False)

# overhead console between the visors, vanity mirror, glovebox door gap and lock
OP = (S.px(1200, 86)[0], V((0, -.34, -.94)).normalized()); key([(1093, 79), (1106, 72), (1302, 72), (1320, 80), (1313, 97), (1297, 103), (1108, 102), (1095, 95)], OP, .0055, "OH_pod", M.satin, .006, bevel=.0024, base=-.004)
el_ = lambda cx, cy, a, b: [(cx + a * math.cos(t), cy + b * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 29)[:-1]]
for cx in (1124, 1290): key(el_(cx, 89, 18, 8.5), OP, .0066, "OH_lamp_ring", M.piano, 0, bevel=.0010, base=.003); key(el_(cx, 89, 15.5, 7.2), OP, .0078, "OH_lamp", M.lens, 0, bevel=.0016, crown=.0010, base=.004)
for cx, s_ in ((1182, "I"), (1201, "SOS"), (1220, "II")): _, M4, _ = key([(cx - 8, 82), (cx + 8, 82), (cx + 8, 97), (cx - 8, 97)], OP, .0072, "OH_key", M.plastic, .0014, bevel=.0010, crown=.0003, base=.003); text(s_, .0044, T3(M4, 0, 0, .0077) @ Matrix.Rotation(math.pi, 4, "Z") if False else T3(M4, 0, 0, .0077), "OH_txt", M.label)
try: VP = plane_px([(1588, 86), (1655, 94), (1648, 105), (1598, 100), (1624, 95)]); key([(1583, 82), (1668, 92), (1674, 109), (1588, 101)], VP, .0034, "VISOR_vanity", M.satin, .004, bevel=.0014, base=-.001)
except Exception as e: print("NOTE vanity mirror skipped", e)
gl_, gn_ = S.px(1432, 562)
if gl_: Mk = Matrix.Translation(gl_) @ V((0, 0, 1)).rotation_difference(gn_).to_matrix().to_4x4(); G.lathe([(0, .0012), (.0058, .0012), (.0060, .0020), (.0074, .0020), (.0078, .0012), (.0078, 0)], "DASH_glovebox_lock", C_DASH, M.anod, Mk, ROOT, 48, caps=False); G.box((.0012, .0062, .0010), "DASH_glovebox_key", C_DASH, M.seam, T3(Mk, 0, 0, .0011), ROOT, .0002, 1)

# ================================================================= 8. mirror, lap timer, cable, cameras
gm = [mglass.matrix_world @ v.co for v in mglass.data.vertices]; gc = sum(gm, V()) / len(gm); gn = sum((p.normal * p.area for p in mglass.data.polygons), V()).normalized(); gn = gn if gn.y < 0 else -gn; print("NOTE mirror glass centre", [round(c, 3) for c in gc], "normal", [round(c, 3) for c in gn])
for o in (mglass, mirror): bpy.data.objects.remove(o)
rest_ = island_ids(io, lambda a, b, n: a[0] > -.16 and b[0] < .14 and a[1] > .54 and b[1] < .71 and a[2] > .86 and b[2] < 1.002); print("NOTE mirror leftovers", len(rest_))
if rest_: bpy.data.objects.remove(take(io, rest_, "x_mirror_bits"))
MC0 = V(C.POS) + V(C.ray(1237, 151)) * ((.612 - C.POS[1]) / C.ray(1237, 151)[1]); gn = (V((-.30, -.02, .90)) - MC0).normalized() * .62 + V((.10, -1, -.02)).normalized() * .38; gn.normalize()      # aimed so the driver sees the rear window and the lens sees the helmet
mx_ = (V((1, 0, 0)) - gn * gn.x).normalized(); my_ = gn.cross(mx_); MM = Matrix(((mx_.x, my_.x, gn.x, MC0.x), (mx_.y, my_.y, gn.y, MC0.y), (mx_.z, my_.z, gn.z, MC0.z), (0, 0, 0, 1)))
def sup(a, b, e=2.7, n=96): return [(a * abs(math.cos(t)) ** (2 / e) * (1 if math.cos(t) > 0 else -1), b * abs(math.sin(t)) ** (2 / e) * (1 if math.sin(t) > 0 else -1)) for t in np.linspace(0, 2 * math.pi, n + 1)[:-1]]
def loft(rings, name, mat, M4, col, parent=ROOT, cap0=False, cap1=True, angle=50):
    bm = bmesh.new(); RR = [[bm.verts.new((x, y, z)) for x, y in p] for p, z in rings]
    for a, b in zip(RR, RR[1:]):
        for k in range(len(a)): bm.faces.new((a[k], a[(k + 1) % len(a)], b[(k + 1) % len(a)], b[k]))
    if cap1: bm.faces.new(RR[-1])
    if cap0: bm.faces.new(RR[0])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.transform(M4); return G.obj(name, bm, col, mat, parent, True, angle)
A_, B_ = .0995, .0345
loft([(sup(A_ - .0050, B_ - .0050), -.0012), (sup(A_ - .0042, B_ - .0042), .0016), (sup(A_ - .0022, B_ - .0022), .0026), (sup(A_ - .0004, B_ - .0004), .0014), (sup(A_, B_), -.0020), (sup(A_, B_), -.0080), (sup(A_ * .985, B_ * .96), -.0150), (sup(A_ * .92, B_ * .84), -.0230), (sup(A_ * .74, B_ * .62), -.0290), (sup(A_ * .40, B_ * .32), -.0320)], "MIRROR_HOUSING", M.satin, MM, C_KIT)
bm = bmesh.new(); ring = [bm.verts.new((x, y, 0)) for x, y in sup(A_ - .0047, B_ - .0047)]; prev = ring
for j in range(1, 7): t = 1 - j / 7; cur = [bm.verts.new((x * t, y * t, .0011 * (1 - t * t))) for x, y in sup(A_ - .0047, B_ - .0047)]; [bm.faces.new((prev[k], prev[(k + 1) % 96], cur[(k + 1) % 96], cur[k])) for k in range(96)]; prev = cur
bm.faces.new(prev); mg = G.obj("MIRROR_GLASS", bm, C_KIT, M.mirror, ROOT, True, 180); mg.matrix_local = MM @ Matrix.Translation((0, 0, -.0011))   # origin = glass centre, +Z out of the glass: rotate it to re-aim
G.tube(G.smooth_path([MM @ V((0, .010, -.028)), MM @ V((0, .036, -.034)), V((MC0.x, MC0.y + .055, MC0.z + .075))], .004, .015), .0075, "MIRROR_ARM", C_KIT, M.satin, ROOT); bpy.data.objects.remove(mstalk)
S_GL = Surf([B["Front Window_Window Glass_0"]])
# data logger / second camera clamped to the right cage leg
RR = G.resample(CAGE["railR"], .0025); iq = idx(RR, (.600, .582, .855)); cl = RR[iq]; ct = (RR[iq + 4] - RR[iq - 4]).normalized(); cen = V(C.POS) + V(C.ray(1794, 388)) * .66; bn = (V((.10, -.15, .93)) - cen).normalized(); by = (-ct - bn * bn.dot(-ct)).normalized(); bx = by.cross(bn); MX = Matrix(((bx.x, by.x, bn.x, cen.x), (bx.y, by.y, bn.y, cen.y), (bx.z, by.z, bn.z, cen.z), (0, 0, 0, 1)))
# a compact camcorder in a clear housing, lens to the road: we look at its back door and left flank
cen = V(C.POS) + V(C.ray(1812, 388)) * .70; bn = V((-.34, -.93, .05)).normalized(); bx = V((.09, .03, 1)).cross(bn).normalized(); by = bn.cross(bx); MX = Matrix(((bx.x, by.x, bn.x, cen.x), (bx.y, by.y, bn.y, cen.y), (bx.z, by.z, bn.z, cen.z), (0, 0, 0, 1))); W_, H_, D_ = .066, .092, .080; print("NOTE second camera at", [round(c, 3) for c in cen], "clamp", [round(c, 3) for c in cl])
G.box((W_, H_, D_), "BOX_SHELL", C_KIT, M.clear, MX, ROOT, .0085, 6); G.box((W_ - .0056, H_ - .0056, D_ - .0056), "BOX_SHELL_in", C_KIT, M.clear, MX, ROOT, .0062, 6)
ring = lambda go, gi, z, e, nm, m: flat([G.rrect(W_ + go, H_ + go, .0092, 7), list(reversed(G.rrect(W_ - gi, H_ - gi, .0060, 6)))], e, nm, m, T3(MX, 0, 0, z), C_KIT, min(.0009, e * .45))
ring(.0052, .0120, D_ / 2 - .0030, .0036, "BOX_DOOR", M.satin); ring(.0008, .0046, D_ / 2 - .0082, .0010, "BOX_SEAL", M.rubber); ring(.0030, .0050, D_ / 2 - .0112, .0018, "BOX_RIB", M.satin); ring(.0024, .0050, -.0060, .0016, "BOX_RIB", M.satin); ring(.0030, .0040, -D_ / 2 + .0040, .0040, "BOX_NOSE", M.satin)
ax_x = Matrix.Rotation(math.pi / 2, 4, "Y")      # local z -> x: pins and hinges
for y, L_, r_, m_ in ((H_ / 2 + .0062, .040, .0034, M.steel), (-H_ / 2 - .0030, .048, .0036, M.satin)): G.lathe([(0, -L_ / 2), (r_, -L_ / 2), (r_, L_ / 2), (0, L_ / 2)], "BOX_PIN", C_KIT, m_, T3(MX, 0, y, D_ / 2 - .0050) @ ax_x, ROOT, 28)
for sx in (-1, 1): G.box((.0070, .0130, .0150), "BOX_LUG", C_KIT, M.satin, T3(MX, sx * .0170, H_ / 2 + .0067, D_ / 2 - .0060), ROOT, .0018)
LV = T3(MX, 0, H_ / 2 + .0105, D_ / 2 - .0230) @ Matrix.Rotation(math.radians(5), 4, "X"); G.box((.0270, .0050, .0460), "BOX_LATCH", C_KIT, M.satin, LV, ROOT, .0020); G.box((.0190, .0022, .0280), "BOX_LATCH_pad", C_KIT, M.rubber, LV @ Matrix.Translation((0, .0030, -.0040)), ROOT, .0008)
for k in range(6): G.box((.0170, .0013, .0015), "BOX_LATCH_rib", C_KIT, M.satin, LV @ Matrix.Translation((0, .0045, -.0150 + .0042 * k)), ROOT, .0005, 1)
G.box((.0090, .0036, .0080), "BOX_LOCK", C_KIT, M.red_cover, LV @ Matrix.Translation((0, .0036, .0165)), ROOT, .0010)
Mc = T3(MX, -.0010, -.0030, .0028); G.box((.0440, .0640, .0560), "BOX_CAM", C_KIT, M.plastic, Mc, ROOT, .0060, 5); G.box((.0300, .0660, .0200), "BOX_CAM_spine", C_KIT, M.satin, T3(Mc, 0, 0, -.0060), ROOT, .0040); G.pillow(G.rrect(.0350, .0250, .0020), .0020, "BOX_CAM_lcd", C_KIT, M.piano, T3(Mc, 0, .0120, .0280), ROOT, bevel=.0006, base=-.001)
for x, y, r_ in ((-.0120, -.0120, .0036), (0, -.0120, .0036), (.0120, -.0120, .0036), (0, -.0230, .0062)): G.lathe([(0, 0), (r_, 0), (r_, .0010), (r_ * .82, .0016), (0, .0014)], "BOX_CAM_key", C_KIT, M.satin, T3(Mc, x, y, .0278), ROOT, 32)
G.lathe([(0, 0), (.0010, 0), (.0010, .0006), (0, .0008)], "BOX_CAM_tally", C_KIT, M.led_red, T3(Mc, .0150, .0275, .0280), ROOT, 14); G.lathe([(0, 0), (.0195, 0), (.0195, .0100), (.0180, .0112), (.0172, .0060), (0, .0060)], "BOX_CAM_lens", C_KIT, M.satin, T3(Mc, 0, .0080, -.0280) @ Matrix.Rotation(math.pi, 4, "Y"), ROOT, 48); G.box((.0012, .0300, .0260), "BOX_CAM_label", C_KIT, M.alu_dark, T3(Mc, -.0222, -.0060, .0020), ROOT, .0004, 1); text("4K50", .0062, T3(Mc, -.0231, -.0060, .0020) @ Matrix.Rotation(-math.pi / 2, 4, "Y"), "BOX_CAM_txt", M.label_white, C_KIT)
arm0 = MX @ V((W_ / 2 + .0143, -H_ * .30, -.006)); G.box((.0140, .0260, .0260), "BOX_FOOT", C_KIT, M.alu_dark, T3(MX, W_ / 2 + .0072, -H_ * .30, -.006), ROOT, .0025); G.tube([arm0, arm0.lerp(cl, .55), cl - (cl - arm0).normalized() * (TR + .0053)], .0065, "BOX_ARM", C_KIT, M.alu_dark, ROOT, 24); i4 = 5; G.lathe([(TR + .0002, -.0125), (TR + .0046, -.0125), (TR + .0052, -.0119), (TR + .0052, .0119), (TR + .0046, .0125), (TR + .0002, .0125), (TR + .0002, -.0125)], "BOXMOUNT_clamp", C_KIT, M.alu_dark, Matrix.Translation(cl) @ V((0, 0, 1)).rotation_difference(ct).to_matrix().to_4x4(), ROOT, 64, 35, caps=False); bolt(cl + (cen - cl).normalized().orthogonal() * (TR + .0050), (cen - cl).normalized().orthogonal(), .0042, .006, "BOXMOUNT_bolt", col=C_KIT)

# ================================================================= 9. extinguisher, stickers, harness ends
def extinguisher(base, top_):
    t = (V(top_) - V(base)); L = t.length; Q = V((0, 0, 1)).rotation_difference(t.normalized()).to_matrix().to_4x4(); X = Matrix.Translation(V(base)) @ Q @ Matrix.Rotation(2.55, 4, "Z"); r = .0430; H = L - .058; prof = [(0, .004), (.030, 0), (.044, .003), (r, .016)] + [(r, .016 + (H - .052) * k / 8) for k in range(1, 9)] + [(r * math.cos(a) * .72 + r * .28, H - .036 + .036 * math.sin(a)) for a in np.linspace(.2, 1.5, 7)] + [(.017, H + .001), (.017, H + .008)]
    o = G.lathe(prof, "EXT_BOTTLE", C_KIT, M.ext_red, X, ROOT, 80, 50); me = o.data; uvl = me.uv_layers.active; inv = X.inverted()
    for lp in me.loops: p = inv @ me.vertices[lp.vertex_index].co; a = math.atan2(p.y, p.x) / (2 * math.pi) % 1.0; uvl.data[lp.index].uv = (a, p.z / H)
    for p in me.polygons:   # unwrap the seam
        us = [uvl.data[i].uv.x for i in p.loop_indices]
        if max(us) - min(us) > .5:
            for i in p.loop_indices:
                if uvl.data[i].uv.x < .5: uvl.data[i].uv.x += 1
    G.lathe([(.0150, H + .002), (.0195, H + .003), (.0195, H + .017), (.0150, H + .019), (.0130, H + .030), (0, H + .031)], "EXT_VALVE", C_KIT, M.alu_dim, X, ROOT, 40)
    for z, a, l_ in ((H + .034, .10, .085), (H + .050, -.10, .100)): G.box((l_, .018, .0042), "EXT_LEVER", C_KIT, M.satin, X @ Matrix.Translation((.022, 0, z)) @ Matrix.Rotation(a, 4, "Y"), ROOT, .0014)
    G.lathe([(0, 0), (.0135, 0), (.0140, .003), (.0140, .009), (.0128, .010), (0, .0098)], "EXT_GAUGE", C_KIT, M.steel_dim, X @ Matrix.Translation((-.004, -.018, H + .012)) @ Matrix.Rotation(math.pi / 2, 4, "X"), ROOT, 40); G.lathe([(0, .0100), (.0118, .0100)], "EXT_DIAL", C_KIT, M.label_white, X @ Matrix.Translation((-.004, -.018, H + .012)) @ Matrix.Rotation(math.pi / 2, 4, "X"), ROOT, 32); G.lathe([(.0125, -.003), (.0165, 0), (.0125, .003)], "EXT_RING", C_KIT, M.steel_dim, X @ Matrix.Translation((.048, -.012, H + .046)) @ Matrix.Rotation(1.3, 4, "X"), ROOT, 36)
    cq = inv @ V(C.POS); ac_ = math.atan2(cq.y, cq.x); print("NOTE WHEEL extinguisher: lens at", round(math.degrees(ac_)), "deg round the bottle")      # buckles and strap ends face the lens, the mounting plate stands behind the bottle and shows on both sides
    for z in (H * .24, H * .72):
        ring = [X @ V(((r + .0012) * math.cos(a), (r + .0012) * math.sin(a), z)) for a in np.linspace(0, 2 * math.pi, 73)[:-1]]; G.sweep(ring, G.rrect(.0016, .0190, .0006, 2), "EXT_BAND", C_KIT, M.strap_grey, ROOT, closed=True, up=ring[0] - X @ V((0, 0, z)), angle=35); G.box((.014, .032, .024), "EXT_BUCKLE", C_KIT, M.strap_grey, X @ Matrix.Rotation(ac_ + .62, 4, "Z") @ Matrix.Translation((r + .005, 0, z)), ROOT, .002); G.box((.004, .046, .012), "EXT_BUCKLE_LEVER", C_KIT, M.steel_dim, X @ Matrix.Rotation(ac_ + .62, 4, "Z") @ Matrix.Translation((r + .013, .012, z)) @ Matrix.Rotation(.18, 4, "Z"), ROOT, .0012)
    G.box((.004, .108, H * .92), "EXT_BRACKET", C_KIT, M.alu_dark, X @ Matrix.Rotation(ac_ + math.pi, 4, "Z") @ Matrix.Translation((r + .003, 0, H * .48)), ROOT, .001)
extinguisher((.262, .700, .205), (.232, .768, .492))
def stick(px, w, cell, asp, name, rot=0, off=.0004, tgt=None, res=14):
    """printed label that wraps onto whatever surface lies under a hero pixel"""
    tg = tgt or S; l, n = tg.px(*px)
    if not l: print("NOTE sticker missed", name); return
    x = V((1, 0, 0)); x = (x - n * n.dot(x)).normalized() if abs(n.x) < .9 else V((0, 1, 0)); y = n.cross(x).normalized(); x = y.cross(n); M4 = Matrix(((x.x, y.x, n.x, l.x), (x.y, y.y, n.y, l.y), (x.z, y.z, n.z, l.z), (0, 0, 0, 1))) @ Matrix.Rotation(math.radians(rot), 4, "Z"); i, j, cw, ch = cell; u0, v1 = i * .25, 1 - j * .25; h = w * asp
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap"); g = []
    for a in range(res + 1):
        row = []
        for b in range(res + 1):
            q = M4 @ V(((a / res - .5) * w, (b / res - .5) * h, 0)); p, nn = tg.ray(q + n * .03, -n); p = p if p and (p - q).length < .03 else q; row.append(bm.verts.new(p + (nn if nn and nn.dot(n) > .2 else n) * off))
        g.append(row)
    for a in range(res):
        for b in range(res):
            f = bm.faces.new((g[a][b], g[a + 1][b], g[a + 1][b + 1], g[a][b + 1]))
            for lp, (s_, t_) in zip(f.loops, ((a, b), (a + 1, b), (a + 1, b + 1), (a, b + 1))): lp[uvl].uv = (u0 + cw / 2048 * s_ / res, v1 - ch / 2048 * (1 - t_ / res))
    return G.obj(name, bm, C_KIT, M.sticker, ROOT, True, 180)
stick((1500, 78), .098, (0, 0, 512, 250), 250 / 512, "STICKER_warning", 1.5); stick((1800, 72), .036, (3, 0, 512, 300), 300 / 512, "STICKER_scrut", 0, tgt=Surf([bpy.data.objects["CAGE_roof2"]]))
for sx, x0 in ((-1, -.454), (1, -.270)):   # shoulder straps from the shell slots round the harness bar and back through a three-bar slide
    hb = V((x0 + .002 * sx, HBY, .660)); a0 = V((x0, -.190, .801)); th = np.linspace(math.radians(78), math.radians(-215), 22); wrap = [hb + V((0, math.cos(t) * (TR + .0014), math.sin(t) * (TR + .0014))) for t in th]
    P_ = [a0 + V((0, .012, .002)), a0, a0 + V((0, -.018, -.010))] + [hb + V((0, -.004, TR + .070)), hb + V((0, .0015, TR + .030))] + wrap; strap(G.spline(P_, .006), .050, "BELT_shoulder", up=V((0, -1, .3))); tail = [wrap[-1], hb + V((0, -.030, .032)), hb + V((.004, -.031, .052)), hb + V((.006, -.040, .030)), hb + V((.008, -.044, -.05))]; strap(G.spline(tail, .006), .050, "BELT_tail", up=V((0, -1, .3)))
    Ms = Matrix.Translation(hb + V((0, -.012, TR + .036))) @ Matrix.Rotation(math.radians(84), 4, "X"); flat([G.rrect(.066, .040, .005), list(reversed([(x, y + .010) for x, y in G.rrect(.053, .008, .002)])), list(reversed([(x, y - .010) for x, y in G.rrect(.053, .008, .002)]))], .0018, "BELT_slide", M.steel, Ms, C_SEAT, .0008)
for sx in (-1, 1):   # lap anchors: eyebolt, tabbed end and webbing disappearing into the side slots of the driver's shell
    e = V((-.362 + sx * .285, .085, .235)); bolt(e, (sx, 0, .25), .0075, .012, "BELT_eye", col=C_SEAT); strap(G.spline([e + V((0, .004, .010)), e + V((-sx * .006, .030, .055)), e + V((-sx * .020, .058, .105))], .008), .050, "BELT_lap", up=V((sx, 0, .3)))

S_SEAT = {o.name: Surf([o]) for o, T in SEATS}
def on_seat(nm, px): return S_SEAT[nm].px(*px)
for p in ((128, 640), (352, 768)):      # small button-heads in finishing washers: the pad's fixings through the driver's shell
    l, n = on_seat("SEAT_DRIVER", p)
    if l: bolt(l + n * .0008, n, .0038, .0030, "SEAT_bolt", col=C_SEAT, washer=False); G.lathe([(0, 0), (.0098, 0), (.0096, .0006), (.0078, .0017), (.0060, .0014), (0, .0012)], "SEAT_washer", C_SEAT, M.satin, Matrix.Translation(l - n * .0002) @ V((0, 0, 1)).rotation_difference(n).to_matrix().to_4x4(), ROOT, 48)
stick((99, 470), .030, (1, 1, 512, 220), 220 / 512, "STICKER_seat", -74, tgt=S_SEAT["SEAT_DRIVER"])
SW = BVHTree.FromPolygons([v.co[:] for v in wheel_base.data.vertices], [list(p.vertices) for p in wheel_base.data.polygons])
for sx, names in ((-1, ("PIT", "RADIO", "WASH")), (1, ("+", "MAP", "-"))):
    for y, nm in zip((.0065, -.0065, -.0195), names):
        l, n, i_, d_ = SW.ray_cast(V((sx * .1045, y - .006, .12)), V((0, 0, -1)))
        if not l: continue
        n = n if n.z > 0 else -n; x = (V((1, 0, 0)) - n * n.x).normalized(); yv = n.cross(x); Mk = Matrix(((x.x, yv.x, n.x, l.x), (x.y, yv.y, n.y, l.y), (x.z, yv.z, n.z, l.z), (0, 0, 0, 1))); G.pillow(G.rrect(.0170, .0098, .0028, 5), .0026, "WHEEL_key", C_DASH, M.satin, Mk, PIV, bevel=.0009, crown=.0004, base=-.004); text(nm, .0046, T3(Mk, 0, 0, .0031), "WHEEL_txt", M.label, parent=PIV)

# ================================================================= 10. glazing, body, base-shell materials
def planar_uv(o, ax=(0, 2)):
    me = o.data; uvl = me.uv_layers.active or me.uv_layers.new(name="UVMap"); c = np.array([v.co[:] for v in me.vertices]); a, b = c.min(0), c.max(0)
    for lp in me.loops: q = me.vertices[lp.vertex_index].co; uvl.data[lp.index].uv = ((q[ax[0]] - a[ax[0]]) / (b[ax[0]] - a[ax[0]]), (q[ax[1]] - a[ax[1]]) / (b[ax[1]] - a[ax[1]]))
def setmat(o, m): o.data.materials.clear(); o.data.materials.append(m)
for n, m, ax, nn in (("Front Window_Window Glass_0", M.glass_wind, (0, 1), "GLASS_WINDSCREEN"), ("Door Windows_Window Glass_0", M.glass_side, (1, 2), "GLASS_DOORS"), ("Back Side Windows_Window Glass_0", M.glass_side, (1, 2), "GLASS_QUARTER"), ("Back Window_Window Glass_0", M.glass_side, (0, 1), "GLASS_REAR")):
    o = B[n]; planar_uv(o, ax); setmat(o, m); mv(o, C_GLASS); o.name = nn; G.weld(o, 1e-5, 60)
mats = {"Body": M.paint, "Carbon": M.carbon, "Dark_Metal": M.alu_dark, "Aluminum": M.alu, "Mirror": M.mirror, "Undercarriage": M.plastic, "Chrome": M.chrome, "Glossy_Black": M.piano, "Interior": M.leather_low, "Darker_Metal": M.plastic, "Mesh": M.plastic, "Floor_Grid": M.alu_dark, "Sticker": M.satin, "Emblem": M.chrome, "Front_Light_Lens": M.piano, "Glass_Lights": M.piano, "Front_Light": M.piano, "Wheel_Screw": M.steel}
for o in list(sc.objects):
    if o.type != "MESH" or o.name not in B or o.name.startswith("GLASS"): continue
    nm = o.data.materials[0].name if o.data.materials else ""
    if nm.startswith("ck_"): continue
    setmat(o, mats.get(nm, M.plastic))
for n in ("Seam_Logo on Seats_0", "Sticker_Sticker_0"):
    if n in bpy.data.objects: bpy.data.objects.remove(bpy.data.objects[n])
def regions(o, rules, default, crease=None):
    """assign materials per face from centre + normal rules (first match wins). crease: angle in degrees that splits the mesh into panels;
    each panel then takes the one material that covers most of its area, so borders follow real edges and not the triangulation"""
    me = o.data; me.materials.clear(); ms = [default] + [m for m, _ in rules]; [me.materials.append(m) for m in ms]
    mi = np.array([next((i + 1 for i, (m, f) in enumerate(rules) if f(p.center, p.normal)), 0) for p in me.polygons])
    if crease:
        bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table(); lab = np.full(len(bm.faces), -1); k = 0; lim = math.radians(crease)
        for f in bm.faces:
            if lab[f.index] >= 0: continue
            st = [f]; lab[f.index] = k
            while st:
                for e in st.pop().edges:
                    if len(e.link_faces) == 2 and e.calc_face_angle(9) < lim:
                        for h in e.link_faces:
                            if lab[h.index] < 0: lab[h.index] = k; st.append(h)
            k += 1
        bm.free(); ar = np.array([p.area for p in me.polygons]); v_ = np.bincount(lab * len(ms) + mi, ar, minlength=k * len(ms)).reshape(k, -1); new = v_.argmax(1)[lab]; print("NOTE panels", o.name, k, "area moved to its panel's material %.3f m2 of %.3f" % (ar[new != mi].sum(), ar.sum())); mi = new
    me.polygons.foreach_set("material_index", mi.astype(np.int32)); me.update()
for o in (io, dm): G.weld(o, 2e-5, 32)
regions(io, [
    (M.carpet, lambda c, n: c.z < .30 and c.y > -.30),
    (M.headliner, lambda c, n: c.z > .925 or (abs(c.x) > .50 and c.z > .775 and c.y < 1.20)),
    (M.satin, lambda c, n: abs(c.x) < .10 and .50 < c.y < .76 and .555 < c.z < .665),
    (M.leather_console, lambda c, n: abs(c.x) < .150 and c.y < .72 and .28 < c.z < .665),
    (M.plastic, lambda c, n: -.145 < c.x < .150 and c.y > .735 and .640 < c.z < .712),
    (M.leather, lambda c, n: c.y > .66 and c.z > .690),
    (M.suede_dark, lambda c, n: c.y < -.20)], M.leather_low, 22)
regions(dm, [(M.leather, lambda c, n: c.x < -.15 and c.y > .60 and c.z > .64), (M.leather_console, lambda c, n: abs(c.x) < .13 and .30 < c.y < .72 and c.z > .48), (M.carpet, lambda c, n: c.z < .20), (M.headliner, lambda c, n: c.z > .80)], M.plastic, 22)
# trim lines on the wheel are cut into the mesh first, so material borders are straight seams and not a staircase of old polygons
G.weld(wheel_base, 2e-5, 40); bm = bmesh.new(); bm.from_mesh(wheel_base.data)
for co_, no_, box_ in (((.1315, 0, 0), (1, 0, 0), lambda c: abs(c.y) < .100 and c.x > .09), ((-.1315, 0, 0), (1, 0, 0), lambda c: abs(c.y) < .100 and c.x < -.09), ((0, -.1290, 0), (0, 1, 0), lambda c: abs(c.x) < .095 and c.y < -.085)):
    fs = [f for f in bm.faces if box_(f.calc_center_median())]; bmesh.ops.bisect_plane(bm, geom=list({x for f in fs for x in (*f.verts, *f.edges)}) + fs, dist=1e-5, plane_co=co_, plane_no=no_)
bm.to_mesh(wheel_base.data); bm.free()
def on_rim(c): return abs(c.x) > .1315 if abs(c.y) < .075 else c.y < -.1290 if abs(c.x) < .075 and c.y < 0 else math.hypot(c.x, c.y) > .118
regions(wheel_base, [(M.wheel_rim, lambda c, n: on_rim(c)), (M.alu_dark, lambda c, n: abs(c.x) < .062 and c.y < -.112 + .283 * abs(c.x) + (.004 if n.z > .7 else -.002)), (M.leather_hub, lambda c, n: abs(c.x) < .072)], M.satin)      # the valley under the airbag cover: y -.112 in the middle, rising to the sides
bg_ = bpy.data.objects.get("Interior_Sticker_0") or badge; 
G.weld(wheel_base, 2e-5, 40)
def refine(o, levels=2, crease=36, scrap=10):
    """round off the coarse polygons of a base part: tris back to quads, hard edges and trim lines creased, Catmull-Clark"""
    old = BVHTree.FromPolygons([v.co[:] for v in o.data.vertices], [list(p.vertices) for p in o.data.polygons]); bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.join_triangles(bm, faces=list(bm.faces), angle_face_threshold=math.radians(22), angle_shape_threshold=math.radians(55), cmp_materials=True)
    left_ = set(bm.faces); scraps = []      # loose bits of fewer than 10 faces are debris of old lettering
    while left_:
        f0 = left_.pop(); st, isl_ = [f0], [f0]
        while st:
            for e in st.pop().edges:
                for g in e.link_faces:
                    if g in left_: left_.discard(g); st.append(g); isl_.append(g)
        if len(isl_) < scrap: scraps += isl_
    bmesh.ops.delete(bm, geom=scraps, context="FACES")
    cl = bm.edges.layers.float.get("crease_edge") or bm.edges.layers.float.new("crease_edge")
    for e in bm.edges: e[cl] = 1.0 if len(e.link_faces) != 2 or e.calc_face_angle(0) > math.radians(crease) or e.link_faces[0].material_index != e.link_faces[1].material_index else 0.0
    bm.to_mesh(o.data); bm.free(); md = o.modifiers.new("ss", "SUBSURF"); md.levels = md.render_levels = levels; bpy.context.view_layer.update(); me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get())); o.modifiers.clear(); o.data = me; G.shade(me, 38); d = np.array([old.find_nearest(v.co)[3] for v in me.vertices]) * 1000
    rim_ = np.array([math.hypot(v.co.x, v.co.y) > .140 for v in me.vertices]); print("NOTE refined", o.name, len(me.polygons), "faces; moved mm p95 %.2f max %.2f, rim p95 %.2f max %.2f" % (np.percentile(d, 95), d.max(), np.percentile(d[rim_], 95), d[rim_].max()))
refine(wheel_base)
for o_, m_ in ((stalks, M.satin), (paddles, M.alu_dark)): setmat(o_, m_); G.weld(o_, 2e-5, 40); refine(o_, 2, 32, 0)
sh = [(0, .036), (.021, .030), (.0265, .012), (.021, -.020), (0, -.036), (-.021, -.020), (-.0265, .012), (-.021, .030)]; c_ = sum((v.co for v in badge.data.vertices), V()) / len(badge.data.vertices); zf = max(v.co.z for v in badge.data.vertices); bpy.data.objects.remove(badge)
sp_ = [(0, .020), (.0145, .0165), (.0150, .002), (.0095, -.012), (0, -.0205), (-.0095, -.012), (-.0150, .002), (-.0145, .0165)]; MBd = Matrix.Translation((c_.x, c_.y, c_.z)); print("NOTE badge at wheel-local", [round(q, 4) for q in c_], "zmax", round(zf, 4))
gold = M.chrome.copy(); gold.name = "ck_gold"; [setattr(n.inputs["Base Color"], "default_value", (.72, .45, .14, 1)) for n in gold.node_tree.nodes if n.type == "BSDF_PRINCIPLED" and not n.inputs["Base Color"].links]; bdg = Matrix.Translation((c_.x, c_.y, zf - .0012)) @ Matrix.Rotation(math.radians(-14), 4, "X")
G.pillow(G.round_poly(sp_, .003, 4), .0030, "WHEEL_BADGE", C_DASH, M.piano, bdg, PIV, bevel=.0008, base=-.004); flat([G.round_poly(sp_, .003, 4), list(reversed(G.inset_poly(G.round_poly(sp_, .003, 4), .0012)))], .0007, "WHEEL_BADGE_RIM", gold, bdg @ Matrix.Translation((0, 0, .0030)), C_DASH, .0002, PIV); text("V12", .0105, bdg @ Matrix.Translation((0, .003, .0031)), "WHEEL_BADGE_TXT", gold, C_DASH, "SairaExtraCondensed-Bold.ttf", .0002, parent=PIV)
# every surviving base object joins the deliverable: cabin shell to CK_BASE, the rest of the car to CK_BODY
for o in list(sc.objects):
    if o.type == "MESH" and o.name not in COL.all_objects: mv(o, C_BASE if o.name.startswith(("Interior", "Inner door", "Window base")) else C_BODY)
# pivots for the parts that shiver on their mounts (mesh data stays in car coordinates, so object-space textures do not move)
def pivot(name, at, names, col=C_KIT):
    e = bpy.data.objects.new(name, None); col.objects.link(e); e.empty_display_size = .03; e.parent = ROOT; e.matrix_local = Matrix.Translation(at); inv = Matrix.Translation(-V(at)); k = 0
    for o in list(C_KIT.objects):
        if o is not e and any(o.name.startswith(n) for n in names): m = o.matrix_local.copy(); o.parent = e; o.matrix_parent_inverse = Matrix.Identity(4); o.matrix_local = inv @ m; k += 1
    return k
print("NOTE pivots", pivot("MIRROR_PIVOT", V((MC0.x, MC0.y + .055, MC0.z + .070)), ("MIRROR_HOUSING", "MIRROR_GLASS", "MIRROR_ARM", "TIMER_", "SCREEN_TIMER", "CABLE_BOOT")), pivot("BOX_PIVOT", cl, ("BOX_",)))
n_ = 0
for o in COL.all_objects:
    if o.type == "MESH": n_ += len(o.data.polygons)
print("NOTE objects", len(COL.all_objects), "faces", n_)
