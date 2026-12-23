# executed in cockpit_build.py's namespace (stage 3f): what a season of racing bolts, wires, sticks and drops into a cabin. positions are hero pixels; the plane or path is then fitted to the real surface
rng = random.Random(27)
def cap_screw(m, r=.0026, h=.0018, mat=None, name="CB_screw", col=C_KIT): return G.lathe([(0, 0), (r, 0), (r * .98, h * .35), (r * .72, h * .85), (r * .46, h), (r * .42, h * .35), (0, h * .35)], name, col, mat or M.bolt, m @ Matrix.Rotation(rng.random() * 3, 4, "Z"), ROOT, 26)
def saddle(p, n, t, r, name="CB_saddle", mat=None):
    """alloy strap over a pipe, one screw each side"""
    b = n.cross(t).normalized(); c = p + n * r; arc = [c + (n * math.sin(a) + b * math.cos(a)) * (r + .0004) for a in np.linspace(0, math.pi, 16)]; path = [p + b * (r + .0095) + n * .0004, p + b * (r + .0022) + n * .0004] + arc + [p - b * (r + .0022) + n * .0004, p - b * (r + .0095) + n * .0004]; nn = [n, n] + [(q - c).normalized() for q in arc] + [n, n]; ribbon(path, nn, [(-.0042, 0), (.0042, 0), (.0042, .0010), (-.0042, .0010)], name, C_KIT, mat or M.alu)
    for s in (-1, 1): cap_screw(cols(t, b, n, p + b * s * (r + .0062) + n * .0013), .0021, .0014)
def film(P, N, w, name, mat, side=1, k=4, tgt=None, lift=.0005):
    """thin strip lying on the surface next to a path; uv.y runs 0 at the path to 1 at its far side"""
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap"); rows = []; s = 0.0; d_ = []
    for i, p in enumerate(P):
        t = (P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]).normalized(); q = N[i].cross(t).normalized() * side; s += (p - P[i - 1]).length if i else 0; d_.append(s); row = []
        for j in range(k + 1): a = p + q * w * j / k; l, m = (tgt or SX).ray(a + N[i] * .014, -N[i]); l = l if l and (l - a).length < .010 else a; row.append(bm.verts.new(l + (m if m and m.dot(N[i]) > .3 else N[i]) * lift))
        rows.append(row)
    for i in range(len(rows) - 1):
        for j in range(k):
            f = bm.faces.new((rows[i][j], rows[i + 1][j], rows[i + 1][j + 1], rows[i][j + 1]))
            for lp, (a, b) in zip(f.loops, ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))): lp[uvl].uv = (d_[a], b / k)
    o = G.obj(name, bm, C_KIT, mat, ROOT, True, 180); o.visible_shadow = False; return o
def debris(poly, n, size, name, mat, fibres=0, tgt=None):
    """crumbs and lint lying where they fell"""
    bm = bmesh.new(); xs, ys = [p[0] for p in poly], [p[1] for p in poly]; done = 0; tries = 0
    def ins(x, y): return sum(((a[1] > y) != (b[1] > y)) and x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0] for a, b in zip(poly, poly[1:] + poly[:1])) % 2 == 1
    while done < n + fibres and tries < 20 * (n + fibres):
        tries += 1; x, y = rng.uniform(min(xs), max(xs)), rng.uniform(min(ys), max(ys)); l, m = (tgt or SX).px(x, y) if ins(x, y) else (None, None)
        if not l or m.z < .35 or (lambda q: abs(q.x) < .024 and .004 < q.y < .060)(KC_.inverted() @ l): continue      # never on the start cover
        if done < n:
            r = min(size[1], max(size[0], rng.lognormvariate(math.log(size[0] * 1.5), .55))); q = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=r)["verts"]; R_ = Matrix.Rotation(rng.random() * 6, 3, V((rng.random(), rng.random(), 1)).normalized()); sc_ = V((rng.uniform(.7, 1.5), rng.uniform(.6, 1.1), rng.uniform(.4, .8)))
            for v in q: v.co = l + m * r * .35 + R_ @ V([c * k * rng.uniform(.8, 1.2) for c, k in zip(v.co, sc_)])
        else:
            t = m.orthogonal().normalized(); t.rotate(Matrix.Rotation(rng.random() * 6.28, 3, m)); b = m.cross(t); L = rng.uniform(.004, .015); cv = rng.uniform(-1.6, 1.6); P = [l + t * (L * k / 7) + b * cv * L * (k / 7) ** 2 * .6 + m * (.0002 + .0010 * math.sin(k / 7 * 3.1) * rng.random()) for k in range(8)]; rr = rng.uniform(.00005, .00011); F = G.frames(P, m); R_ = [[bm.verts.new(p + F[i][1] * rr * math.cos(a) + F[i][2] * rr * math.sin(a)) for a in (0, 2.09, 4.19)] for i, p in enumerate(P)]
            for u, v in zip(R_, R_[1:]):
                for k in range(3): bm.faces.new((u[k], u[(k + 1) % 3], v[(k + 1) % 3], v[k]))
        done += 1
    return G.obj(name, bm, C_KIT, mat, ROOT, True, 60)
SX = Surf([o for o in COL.all_objects if o.type == "MESH" and (o.name.startswith("Interior_") or any(c in (C_DASH,) for c in o.users_collection)) and len(o.data.polygons) > 20 and "glass" not in o.name.lower() and not o.name.startswith("SCREEN")])
# ---------- guarded switches
def toggle(m, on=True, guard=False, name="SW"):
    G.lathe([(0, 0), (.0064, 0), (.0064, .0005), (0, .0005)], name + "_washer", C_KIT, M.zinc, m, ROOT, 30); G.lathe([(0, .0005), (.0058, .0005), (.0058, .0025), (0, .0025)], name + "_nut", C_KIT, M.steel, m @ Matrix.Rotation(rng.random(), 4, "Z"), ROOT, 6, 20); G.lathe([(.0042, .0025), (.0042, .0052), (.0036, .0058), (.0019, .0058), (.0017, .0050)], name + "_bush", C_KIT, M.steel, m, ROOT, 28, caps=False)
    G.lathe([(.0013, 0), (.0016, .0040), (.0026, .0110), (.0029, .0130), (.0026, .0146), (.0014, .0155), (0, .0157)], name + "_bat", C_KIT, M.bat_steel, m @ Matrix.Translation((0, 0, .0048)) @ Matrix.Rotation(math.radians(-15 if on else 15), 4, "X"), ROOT, 24)
    if guard:
        G.box((.0136, .0330, .0009), name + "_guard", C_KIT, M.guard_red, m @ Matrix.Translation((0, .0010, .0004)), ROOT, .0003, 2)
        for s in (-1, 1): G.box((.0011, .0060, .0072), name + "_guard", C_KIT, M.guard_red, m @ Matrix.Translation((s * .0073, .0150, .0036)), ROOT, .0004, 2)
        G.lathe([(0, -.0084), (.0009, -.0084), (.0009, .0084), (0, .0084)], name + "_pin", C_KIT, M.steel, m @ Matrix.Translation((0, .0155, .0058)) @ Matrix.Rotation(math.pi / 2, 4, "Y"), ROOT, 12); g = m @ Matrix.Translation((0, .0155, .0058)) @ Matrix.Rotation(math.radians(-104 if on else 0), 4, "X")
        G.box((.0126, .0300, .0011), name + "_guard", C_KIT, M.guard_red, g @ Matrix.Translation((0, -.0140, .0098)), ROOT, .0004, 2); G.box((.0126, .0011, .0070), name + "_guard", C_KIT, M.guard_red, g @ Matrix.Translation((0, -.0285, .0066)), ROOT, .0004, 2)
        for s in (-1, 1): G.box((.0011, .0300, .0110), name + "_guard", C_KIT, M.guard_red, g @ Matrix.Translation((s * .0060, -.0140, .0046)), ROOT, .0004, 2)
        for k in range(5): G.box((.0090, .0006, .0004), name + "_guard", C_KIT, M.guard_red, g @ Matrix.Translation((0, -.0215 - .0013 * k, .0105)), ROOT, .0002, 1)
# ---------- the one race panel: a carbon housing that grows out of the passenger-side dash face, black anodised plate flush in it, engraved legends, all wiring behind.
# after the Huracan Super Trofeo EVO: red master and fire controls first, then switches, then sealed keys
def cutc(w, h, c, r=.0015): return G.round_poly([(-w / 2 + c, -h / 2), (w / 2 - c, -h / 2), (w / 2, -h / 2 + c), (w / 2, h / 2 - c), (w / 2 - c, h / 2), (-w / 2 + c, h / 2), (-w / 2, h / 2 - c), (-w / 2, -h / 2 + c)], r, 3)
PWn = V((0, -.69, .72)).normalized(); W_, H2 = .1480, .0540; pw = fit([(1594, 440), (1716, 446), (1716, 494), (1594, 488)], .0075, n=PWn); PW = face((on_plane((1655, 465), pw), pw[1])); rim, lip = cutc(W_ + .0070, H2 + .0070, .0105), cutc(W_ + .0012, H2 + .0012, .0082)
def housing(name, mat):
    """skirt from the leather up to the rim, a 3 mm flat rim, then the step down to the plate; uv in metres for the weave"""
    base = []; pr = 0.0; bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap")
    for x, y in rim:
        q = PW @ V((x * 1.050, y * 1.13, .0)); l, n = S.ray(q + PWn * .03, -PWn); base.append((l if l and (l - q).length < .05 else q - PWn * .02) - PWn * .0008)
    top = [PW @ V((x, y, -.0006)) for x, y in rim]; r2 = [PW @ V((x * .9965, y * .991, .0002)) for x, y in rim]; inn = [PW @ V((x, y, .0002)) for x, y in lip]; dn = [PW @ V((x, y, -.0030)) for x, y in lip]; R_ = [[bm.verts.new(p) for p in r] for r in (base, top, r2, inn, dn)]; n = len(rim); s = [0.0]
    for k in range(n): s.append(s[-1] + (top[(k + 1) % n] - top[k]).length)
    hh = [0, .016, .0168, .0204, .0236]
    for i in range(4):
        for k in range(n):
            f = bm.faces.new((R_[i][k], R_[i][(k + 1) % n], R_[i + 1][(k + 1) % n], R_[i + 1][k]))
            for lp, (u, v) in zip(f.loops, ((k, i), (k + 1, i), (k + 1, i + 1), (k, i + 1))): lp[uvl].uv = (s[u], hh[v])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); o = G.obj(name, bm, C_KIT, mat, ROOT, True, 28); G.sweep([p + PWn * .0009 for p in base], G.circle(.00055, 6), name + "_joint", C_KIT, M.seam, ROOT, closed=True); return o
housing("SWP_housing", M.frame_matt); PL = PW @ Matrix.Translation((0, 0, -.0012)); flat([cutc(W_, H2, .0080)], .0009, "SWP_plate", M.swp_plate, PL, C_KIT, .0004, res=3); Z0 = .0009
def eng(s, x, y, h=.0040, name="SWP_text"): return text(s, h, PL @ Matrix.Translation((x, y, Z0 + .00004)), name, M.label_white, C_KIT, "SairaCondensed-SemiBold.ttf", ext=.00001)
def rule(x, y0, y1): G.box((.00035, y1 - y0, .00004), "SWP_rule", C_KIT, M.gp_mark, PL @ Matrix.Translation((x, (y0 + y1) / 2, Z0 + .00002)), ROOT, .00001, 1)
for x in (-.0665, .0665):
    for y in (-.0225, .0225): X_ = PL @ Matrix.Translation((x, y, Z0)) @ Matrix.Rotation(rng.random() * 3, 4, "Z"); G.lathe([(0, -.0003), (.0010, -.0003), (.0011, .00012), (.0024, .00016), (.0027, -.0001)], "SWP_screw", C_KIT, M.bolt, X_, ROOT, 26)
# battery master: red rotary key on a black base, spark triangle engraved below
KC = PL @ Matrix.Translation((-.0530, .0065, Z0)); G.lathe([(0, 0), (.0118, 0), (.0118, .0022), (.0108, .0036), (.0100, .0038), (0, .0038)], "CUTOFF_base", C_KIT, M.satin, KC, ROOT, 64); KK = KC @ Matrix.Rotation(math.radians(90), 4, "Z"); G.lathe([(.0072, .0040), (.0072, .0066), (.0064, .0074), (0, .0074)], "CUTOFF_key", C_KIT, M.guard_red, KK, ROOT, 48); G.box((.0200, .0052, .0085), "CUTOFF_key", C_KIT, M.guard_red, KK @ Matrix.Translation((0, 0, .0118)), ROOT, .0016, 3); quad(PL @ Matrix.Translation((-.0530, -.0128, Z0 + .00006)), .0086, .0075, "SWP_decal", M.sticker, C_KIT, uv=cell(2, 0, 460, 400)); eng("MASTER", -.0530, -.0205)
# fire system: recessed red push with a hinged clear guard
FB = PL @ Matrix.Translation((-.0295, .0065, Z0)); G.lathe([(.0098, 0), (.0098, .0016), (.0088, .0024), (.0072, .0024), (.0070, .0004)], "FIRE_ring", C_KIT, M.steel, FB, ROOT, 64, caps=False); G.lathe([(.0068, .0002), (.0068, .0030), (.0062, .0037), (0, .0034)], "FIRE_push", C_KIT, M.guard_red, FB, ROOT, 56, 50); quad(PL @ Matrix.Translation((-.0295, -.0128, Z0 + .00006)), .0076, .0076, "SWP_decal", M.sticker, C_KIT, uv=cell(1, 0, 400, 400)); eng("FIRE", -.0295, -.0205)
rule(-.0150, -.0190, .0190)
for k, t_ in enumerate(("IGN", "FUEL")): x = -.0030 + .0190 * k; toggle(PL @ Matrix.Translation((x, -.0015, Z0)), True, True); eng(t_, x, -.0205)
rule(.0275, -.0190, .0190)
for k, (t_, led) in enumerate((("FAN", M.led_green), ("LIGHTS", M.led_green), ("WIPER", None), ("RAIN", None))):      # sealed 12 mm keys: steel collar, black cap, light ring
    x, y = .0400 + .0175 * (k % 2), (.0128, -.0090)[k // 2]; B_ = PL @ Matrix.Translation((x, y, Z0)); G.lathe([(.0066, 0), (.0066, .0012), (.0060, .0018), (.0050, .0018), (.0049, .0008)], "KEY_collar", C_KIT, M.steel, B_, ROOT, 48, caps=False); G.lathe([(.0048, .0012), (.0043, .0015), (.0041, .0012)], "KEY_ring", C_KIT, led or M.led_off, B_, ROOT, 48, caps=False); G.lathe([(.0040, .0008), (.0040, .0019), (.0036, .0023), (0, .0020)], "KEY_cap", C_KIT, M.satin, B_, ROOT, 40, 50); eng(t_, x, y - .0100, .0034)
# ---------- extinguisher pipe: two straight runs with one swept bend, saddle clips at equal spacing, one nozzle
a_, b_, c_ = [(lambda l, n: l + n * .0085)(*S.px(*p)) for p in ((1394, 526), (1560, 566), (1668, 600))]; a0 = a_ - (b_ - a_).normalized() * .050; c1 = c_ + (c_ - b_).normalized() * .060; fp = G.smooth_path([a0, b_, c1], .004, .030); G.tube(fp, .0032, "PIPE", C_KIT, M.pipe_steel, ROOT, 24); fl = [0.0]
for u, v in zip(fp, fp[1:]): fl.append(fl[-1] + (v - u).length)
def fpt(d): i = max(1, min(len(fp) - 2, int(np.searchsorted(fl, d)))); return fp[i], (fp[i + 1] - fp[i - 1]).normalized()
for d in (.075, .175, .275):
    p, t_ = fpt(d); l, n, _ = S.near(p); n = (p - l).normalized(); g_ = (p - l).length; G.lathe([(0, 0), (.0052, 0), (.0052, .0010), (.0030, .0014), (.0030, g_ - .0032)], "PIPE_post", C_KIT, M.anod, Mz(l, n), ROOT, 26, caps=False); saddle(p - n * .0032, n, t_, .0033, "PIPE_clip", M.anod)
p, t_ = fpt(.125); G.lathe([(.0034, -.0095), (.0056, -.0095), (.0056, .0095), (.0034, .0095)], "PIPE_tee", C_KIT, M.anod, Mz(p, t_), ROOT, 6, 20, caps=False); nd_ = V((-.10, -.62, -.78)).normalized(); nd_ = (nd_ - t_ * nd_.dot(t_)).normalized(); G.lathe([(.0030, .0050), (.0030, .0100), (.0046, .0106), (.0046, .0170), (.0034, .0186), (.0012, .0186), (.0010, .0170)], "PIPE_nozzle", C_KIT, M.anod, Mz(p, nd_), ROOT, 32, caps=False)
# ---------- footwell: dimple-died plate, power box, circular connectors, looms
pb = fit([(1470, 590), (1590, 606), (1476, 676)], .014); BP = face((on_plane((1508, 622), pb), pb[1])); hs = [(-.100 + .040 * i + (.020 if j % 2 else 0), -.062 + .0345 * j) for j in range(5) for i in range(6 if not j % 2 else 5)]; hs = [h for h in hs if abs(h[0]) < .094 and abs(h[1]) < .080 and not (abs(h[0] - .002) < .070 and abs(h[1] - .010) < .052)]
flat([G.rrect(.216, .176, .012, 8)] + [list(reversed(G.circle(.0128, 28, h[0], h[1]) if False else ell(.0128, .0128, 28, h[0], h[1]))) for h in hs], .0009, "KICK_plate", M.alu_dim, BP, C_KIT, .0004, res=2)
for h in hs: G.lathe([(.0168, .0009), (.0150, .0007), (.0136, -.0004), (.0124, -.0030), (.0118, -.0052)], "KICK_dimple", C_KIT, M.alu_dim, BP @ Matrix.Translation((h[0], h[1], 0)), ROOT, 30, caps=False)
for sx in (-1, 1):
    for sy in (-1, 1): cap_screw(BP @ Matrix.Translation((sx * .098, sy * .078, .0009)), .0044, .0030)
PD = BP @ Matrix.Translation((.002, .010, .0009)); G.box((.128, .088, .026), "PDM_box", C_KIT, M.pdm_case, PD @ Matrix.Translation((0, 0, .0150)), ROOT, .0030, 3); [G.box((.0034, .080, .0070), "PDM_fin", C_KIT, M.pdm_case, PD @ Matrix.Translation((.0200 + .0078 * i, 0, .0310)), ROOT, .0008, 2) for i in range(6)]
quad(PD @ Matrix.Translation((-.0240, -.0080, .02815)), .066, .054, "PDM_label", M.sticker_dim, C_KIT, uv=cell(2, 1, 512, 420)); [G.lathe([(.0019, 0), (.0016, .0012), (0, .0017)], "PDM_led", C_KIT, (M.led_green, M.led_green, *[M.led_off] * 6)[i], PD @ Matrix.Translation((-.0550 + .0082 * i, .0330, .0280)), ROOT, 16) for i in range(8)]
for sx in (-1, 1):
    for sy in (-1, 1): cap_screw(PD @ Matrix.Translation((sx * .0585, sy * .0385, .0280)), .0028, .0020)
up_ = (BP.to_3x3() @ V((0, 1, 0))).normalized(); on_ = pb[1].normalized(); dest = [surf_path([(1572, 584), (1576, 588)], .008)[0][0], surf_path([(1520, 566), (1524, 570)], .008)[0][0], surf_path([(1470, 552), (1474, 556)], .008)[0][0]]
for k, (x, r, m_, bd) in enumerate(((.040, .0060, M.loom, M.anod), (-.002, .0070, M.braid, M.anod_red), (-.042, .0052, M.loom, M.anod))):
    o0 = PD @ V((x, .0440, .0150)); CX = Mz(o0, up_); G.lathe([(.0125, 0), (.0125, .0030), (.0108, .0034), (.0108, .0060), (.0128, .0064), (.0128, .0185), (.0116, .0195), (.0090, .0200)], "CONN_shell", C_KIT, bd, CX, ROOT, 160, 32, knurl=(26, .0005, .0066, .0180), caps=False); G.lathe([(.0092, .0195), (.0094, .0290), (.0080, .0360), (r + .0012, .0440), (r + .0008, .0540), (r, .0550)], "CONN_boot", C_KIT, M.shrink, CX, ROOT, 32, caps=False); G.sweep(G.spline([o0 + up_ * .046, o0 + up_ * .075 + on_ * .004, o0.lerp(dest[k], .62) + on_ * (.030 + .008 * k) + V((0, 0, .012)), dest[k]], .005), G.circle(r, 16), "LOOM_foot", C_KIT, m_, ROOT, angle=80); q = o0 + up_ * .062 + on_ * .0028; G.tube([q, q + up_ * .009], r + .0006, "LOOM_flag", C_KIT, M.shrink_y, ROOT, 20)
# ---------- driver's door: padded card, stitched seams, pull strap, speaker, pocket
dc = (V((-.660, .550, .580)), V((.985, -.10, .14)).normalized()); DX, DP_ = frame_of([(470, 330), (744, 377), (764, 500), (700, 528), (470, 596)], dc, V((0, 1, 0))); DP_ = DP_ if G.poly_area(DP_) > 0 else list(reversed(DP_)); G.pillow(G.round_poly(DP_, .018, 7), .0070, "DOOR_card", C_DASH, M.suede_dark, DX, ROOT, bevel=.0045, crown=.0010, base=-.0120)
CDS = Surf([bpy.data.objects["DOOR_card"]]); stitches([(640, 372), (690, 378), (734, 388)], "DOOR_stitch", rows=(-.0028, .0028), tgt=CDS); stitches([(646, 452), (700, 456), (748, 462)], "DOOR_stitch", rows=(-.0028, .0028), tgt=CDS)
a_, b_ = CDS.px(700, 392)[0], CDS.px(716, 446)[0]
if a_ and b_:
    nd = dc[1]; pp = [a_ + nd * .0015, a_.lerp(b_, .10) + nd * .010, a_.lerp(b_, .50) + nd * .030, a_.lerp(b_, .90) + nd * .010, b_ + nd * .0015]; strap(G.spline(pp, .004), .026, "DOOR_pull", M.mesh_black, .0022, up=nd, col=C_DASH)
    for e in (a_, b_): G.box((.032, .030, .0022), "DOOR_pull_plate", C_DASH, M.anod, face((e + nd * .0030, nd), V((0, 1, 0))), ROOT, .0008, 2); bolt(e + nd * .0040, nd, .0042, .0040, "DOOR_pull_bolt", M.bolt, C_DASH)
# ---------- window net on the driver's side: webbing grid, border strap, rod and buckle
nx_ = -.792
def nety(y, z): return V((nx_ + .030 * math.sin((y + .28) * 5.2) * (1 - abs(z - .84) / .25), y, z))
for i in range(7): y = -.270 + .066 * i; strap([nety(y, z) for z in np.linspace(.690, .985, 14)], .0125, "NET", M.mesh_black, .0016, up=V((1, 0, 0)), col=C_KIT)
for k in range(5): z = .705 + .066 * k; strap([nety(y, z) + V((.0018, 0, 0)) for y in np.linspace(-.285, .140, 22)], .0125, "NET", M.mesh_black, .0016, up=V((1, 0, 0)), col=C_KIT)
G.tube([nety(y, .990) for y in np.linspace(-.30, .16, 14)], .0050, "NET_rod", C_KIT, M.anod, ROOT, 16)
# ---------- pedals: drilled pads over the standard ones, and a rest for the left foot
for x, y, z, w, h, nm in ((-.512, .966, .262, .078, .096, "BRAKE"), (-.420, 1.010, .250, .056, .150, "GAS"), (-.640, 1.000, .262, .074, .170, "REST")):
    PX = face((V((x, y - .020, z)), V((0, -.87, .49)))); hl = [(-.0125 * (c - 1) * 2 / 2 * 1.5 if nm != "GAS" else -.010 + .020 * c, -h / 2 + .018 + .021 * r_) for r_ in range(int((h - .024) / .021)) for c in range(3 if nm != "GAS" else 2)]; flat([G.rrect(w, h, .010, 7)] + [list(reversed(ell(.0056, .0056, 20, a, b))) for a, b in hl], .0022, "PEDAL_" + nm, M.pedal, PX, C_DASH, .0007, res=2)
    for a, b in hl: G.lathe([(.0078, .0022), (.0070, .0036), (.0058, .0034), (.0055, .0015)], "PEDAL_grip", C_DASH, M.pedal, PX @ Matrix.Translation((a, b, 0)), ROOT, 22, caps=False)
# ---------- dust that never gets vacuumed out of corners, crumbs and lint
def dusty(px, w, side, step=2.5, off=.0002, tgt=None):
    P, N = surf_path(px, off, step, tgt or SX)
    if len(P) > 3: film(P, N, w, "DUST", M.dustfx, side)
dusty([(1206, 285), (1262, 287), (1330, 293), (1400, 302), (1470, 310), (1540, 319), (1606, 329), (1660, 339)], .030, -1); dusty([(1150, 268), (1190, 275), (1210, 279)], .020, -1)
for side in (-1, 1): dusty([(1433, 364), (1440, 350), (1456, 330), (1470, 318), (1540, 322), (1620, 332), (1660, 340), (1680, 355), (1700, 380)], .0028, side); dusty([(1433, 366), (1520, 373), (1610, 381), (1700, 387)], .0028, side)
dusty([(1385, 404), (1450, 406), (1560, 408), (1660, 411), (1722, 415)], .014, -1); dusty([(1150, 352), (1240, 369), (1330, 378), (1450, 386), (1600, 395), (1735, 402)], .0065, 1)
debris([(1150, 278), (1640, 330), (1720, 392), (1440, 384), (1150, 350)], 4, (.00012, .0003), "CRUMBS", M.grit, 0); debris([(1060, 520), (1310, 500), (1345, 560), (1190, 790), (1000, 770)], 9, (.00010, .0003), "CRUMBS_console", M.grit, 0); debris([(1385, 408), (1735, 415), (1735, 470), (1385, 460)], 20, (.00010, .0004), "CRUMBS_face", M.grit, 0); debris([(1150, 278), (1640, 330), (1720, 392), (1440, 384), (1150, 350)], 0, (.0002, .0009), "LINT", M.fibre, 1); debris([(1060, 520), (1310, 500), (1345, 560), (1190, 790), (1000, 770)], 0, (.0002, .0009), "LINT_console", M.fibre, 2)
stick((1418, 424), .032, (3, 0, 512, 300), .586, "STK_scrut", rot=0, tgt=SX)
print("NOTE CABIN panel at", [round(c, 3) for c in PW.translation], "power box", [round(c, 3) for c in PD.translation])
