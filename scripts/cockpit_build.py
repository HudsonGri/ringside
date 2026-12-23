"""Builds COCKPIT from scenes/ego_base.blend.  blender -b scenes/ego_base.blend -P scripts/cockpit_build.py -- OUT.blend [--stage N]
Everything is in the car frame (metres, +Y forward, +X right, origin on the ground at mid-wheelbase) and parented to EGO_ROOT.
Placement was read off the solved hero camera: cockpit_cam.py turns a hero pixel into a ray, S.px() drops it on the base mesh."""
import bpy, bmesh, sys, os, math, random, glob, json
import numpy as np
from mathutils import Vector, Matrix, Euler, Quaternion
from mathutils.bvhtree import BVHTree
from mathutils import noise as NZ
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cockpit_geo as G, cockpit_cam as C
random.seed(7); np.random.seed(7)
R = os.path.expanduser("~/ring"); A = sys.argv[sys.argv.index("--") + 1:]; OUT = A[0]; STAGE = int(A[A.index("--stage") + 1]) if "--stage" in A else 9
sc = bpy.context.scene; ROOT = bpy.data.objects["EGO_ROOT"]
COL = bpy.data.collections.new("COCKPIT"); sc.collection.children.link(COL)
def sub(n): c = bpy.data.collections.new(n); COL.children.link(c); return c
C_BASE, C_CAGE, C_SEAT, C_DASH, C_KIT, C_GLASS, C_BODY = (sub("CK_" + n) for n in ("BASE", "CAGE", "SEATS", "DASH", "KIT", "GLASS", "BODY"))
V = Vector
def mv(o, col):
    for c in list(o.users_collection): c.objects.unlink(o)
    col.objects.link(o); o.parent = ROOT; o.matrix_parent_inverse = Matrix.Identity(4)
try: import cockpit_mats as M; M.init(R)
except ImportError as e:
    print("no material library yet:", e)
    class _M:
        def __getattr__(self, n):
            m = bpy.data.materials.get(n) or bpy.data.materials.new(n); return m
    M = _M()

# ================================================================= 1. base clean-up
B = {o.name: o for o in sc.objects if o.type == "MESH"}
io, dm = B["Interior_Interior_0"], B["Interior_Darker Metal_0"]
def stamp(o):
    """write every face's island number onto the mesh once, before any cut: labels recomputed later would be numbered differently"""
    fl = G.islands(o.data)[1].astype(np.int32); a = o.data.attributes.new("isl", "INT", "FACE"); a.data.foreach_set("value", fl)
def isl(o): a = o.data.attributes["isl"]; q = np.empty(len(a.data), np.int32); a.data.foreach_get("value", q); return q
def take(o, ids, name, col=C_BASE):
    fl = isl(o); gone = [i for i in ids if not (fl == i).any()]
    if gone: raise RuntimeError(f"take {name}: islands {gone} are not in {o.name}")
    n = G.split_faces(o, np.isin(fl, ids), name, col); mv(n, col); return n
def island_ids(o, test):
    fl = isl(o); co = np.array([v.co[:] for v in o.data.vertices]); g = {}
    for k, p in zip(fl.tolist(), o.data.polygons): q = g.setdefault(k, [0, set()]); q[0] += 1; q[1].update(p.vertices)
    out = []
    for k, (n, vs) in g.items():
        v = co[list(vs)]
        if test(v.min(0), v.max(0), n): out.append(k)
    return out
for o in (io, dm, B["Display_Display_0"]): stamp(o)
drop = []
drop.append(take(io, [2158, 14693, 16082, 8309, 1522, 18698], "x_seat_cushions")); drop.append(take(dm, [2876, 1514], "x_seat_shells"))
for n in ("Interior_Logo on Seats_0", "Motor_Engine_0", "Wheels_Hubcap_0", "Wheels_Wheel Screw_0", "Wheels_Wheel Screw_0.001", "Wheels_Carbon_0", "Tires_Tires_0", "Tires_Tires_0.001", "Tires_Tires_0.002", "Tires_Tires_0.003",
          "Tires_Tires 2_0", "Brake disk new_Brake disk_0", "Brake_Body_0", "Brake_Brake 2_0", "Brake_Brake wire_0", "Brake_Carbon_0", "Taillights_Red Lights_0", "Taillights_Chrome_0", "Taillights_Aluminum_0", "Taillights_Carbon_0",
          "Taillights_Orange Lights_0", "Taillights_Dark Metal_0", "Taillights Glass_Glass Lights_0", "Exhaust_Exhaust_0", "Lamborghini_Gold_0", "Back Fins_Carbon_0", "Undercarriage_Undercarriage_0"): drop.append(B[n])
# front-trunk innards that nobody can see
drop.append(take(io, island_ids(io, lambda a, b, n: a[1] > 1.40), "x_frunk"))
for o in drop: bpy.data.objects.remove(o)
B = {o.name: o for o in sc.objects if o.type == "MESH"}
# steering wheel assembly: rim island + everything riding on its disc
SA = V((0, -0.964, 0.265)).normalized(); SC = V((-0.3602, 0.4774, 0.7133))            # axis towards the driver, rim centre: the values the driver rig is solved to, do not change
wheel_ids = [8605, 4852, 4958, 5147, 5183, 7026, 7067, 8321, 8348, 8382, 8488]
wheel_base = take(io, wheel_ids, "WHEEL_BASE", C_DASH); badge = B["Interior_Sticker_0"]; print("NOTE wheel faces", len(wheel_base.data.polygons), "bbox", *[tuple(round(f(v.co[i] for v in wheel_base.data.vertices), 3) for i in range(3)) for f in (min, max)])
COLUMN = bpy.data.objects.new("STEER_COLUMN", None); C_DASH.objects.link(COLUMN); COLUMN.empty_display_size = .05; COLUMN.parent = ROOT      # fixed: carries the column axis
SPIV = bpy.data.objects.new("STEER_PIVOT", None); C_DASH.objects.link(SPIV); SPIV.empty_display_size = .1; SPIV.parent = COLUMN; SPIV.rotation_mode = "XYZ"      # local +Y runs forward down the column: animate rotation_euler[1] = -radians(steer_deg)  (steer_deg + = left), as assemble.py does
PIV = bpy.data.objects.new("WHEEL_SPACE", None); C_DASH.objects.link(PIV); PIV.empty_display_size = .03; PIV.parent = SPIV; PIV.matrix_local = Matrix.Rotation(math.pi / 2, 4, "X")      # fixed: wheel meshes and their textures live here (x right, y up the rim, z to the driver)
SX = V((1, 0, 0)); SY = SA.cross(SX).normalized(); STEER_M = Matrix(((SX.x, SY.x, SA.x, SC.x), (SX.y, SY.y, SA.y, SC.y), (SX.z, SY.z, SA.z, SC.z), (0, 0, 0, 1))); COLUMN.matrix_local = STEER_M @ Matrix.Rotation(-math.pi / 2, 4, "X")   # local: x right, y up the rim, z towards the driver
def to_wheel(o):
    """re-express a car-frame mesh in wheel-local coordinates and parent it to the pivot"""
    o.data.transform(STEER_M.inverted()); o.parent = PIV; o.matrix_parent_inverse = Matrix.Identity(4); o.matrix_local = Matrix.Identity(4)
for o in (wheel_base, badge):
    if o is badge: mv(o, C_DASH)
    to_wheel(o)
mirror = take(io, [11109], "MIRROR_BASE", C_KIT); mstalk = take(io, [12928], "MIRROR_STALK", C_KIT); mglass = B["Rear mirror_Mirror_0"]
# surface queries against the untouched cabin
class Surf:
    def __init__(s, objs):
        vs, ps = [], []; n = 0
        for o in objs: vs += [o.matrix_world @ v.co for v in o.data.vertices]; ps += [[n + i for i in p.vertices] for p in o.data.polygons]; n = len(vs)
        s.t = BVHTree.FromPolygons(vs, ps)
    def ray(s, o, d): l, n, i, dist = s.t.ray_cast(V(o), V(d).normalized()); return (l, (n if n.dot(V(d)) < 0 else -n)) if l else (None, None)
    def px(s, x, y): return s.ray(C.POS, C.ray(x, y))
    def near(s, p): l, n, i, d = s.t.find_nearest(V(p)); return l, n, d
bpy.context.view_layer.update()
S = Surf([io, dm, B["Window base_Glossy Black_0"], B["Seam_Logo on Seats_0"], B["Inner door left_Interior_0"], B["Inner door right_Interior_0"], B["Inner door left_Dark Metal_0"], B["Inner door right_Dark Metal_0"]])
def plane_px(px, k=None):
    """least-squares plane through the surface points under hero pixels -> (origin, normal)"""
    P = [S.px(*p)[0] for p in px]; P = np.array([list(p) for p in P if p]); c = P.mean(0); n = np.linalg.svd(P - c)[2][2]; n = V(n); n = n if n.dot(V(C.POS) - V(c)) > 0 else -n; return V(c), n
def on_plane(px, pl):
    o, n = pl; d = V(C.ray(*px)); p = V(C.POS); return p + d * ((o - p).dot(n) / d.dot(n))

# ================================================================= 2. seats (Racing Bucket, Rasta CG, BlenderKit RF)
def seats():
    with bpy.data.libraries.load(f"{R}/assets/bk/bucket_rasta.blend") as (s, d): d.objects = s.objects
    src = [o for o in d.objects if o and o.type == "MESH" and not o.name.startswith("Roundcube")][0]; sc.collection.objects.link(src); bpy.context.view_layer.update()
    me = bpy.data.meshes.new_from_object(src.evaluated_get(bpy.context.evaluated_depsgraph_get())); me.transform(Matrix.Rotation(math.pi, 4, "Z") @ src.matrix_world); names = [m.name for m in me.materials]
    v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", v); v = v.reshape(-1, 3); piv = V(((v[:, 0].min() + v[:, 0].max()) / 2, (v[:, 1].min() + v[:, 1].max()) / 2, v[:, 2].min()))
    for o in d.objects:
        if o: bpy.data.objects.remove(o)
    mm = {"Velvet": M.suede, "Carbon Fiber": M.carbon, "Velvet_Dark": M.suede_dark, "SEAMS": M.piping}; out = []
    for n, (x, y, z, t, w, s) in (("SEAT_DRIVER", (-.362, .112, .115, -6.5, -1.5, .98)), ("SEAT_PASSENGER", (.3808, .3782, .0988, 2.4, -2.4, .9054))):
        q = me.copy(); T = Matrix.Translation((x, y, z)) @ Matrix.Rotation(math.radians(w), 4, "Z") @ Matrix.Rotation(math.radians(t), 4, "X") @ Matrix.Scale(s, 4) @ Matrix.Translation(-piv); q.transform(T); mi_ = np.zeros(len(q.polygons), np.int32); q.polygons.foreach_get("material_index", mi_); q.materials.clear()      # clear() zeroes the per-face indices: keep them
        if n == "SEAT_DRIVER":      # deepen the middle of the shell to the driver's real back (HANS, slouched torso); wings and their silhouette stay
            c = np.empty(len(q.vertices) * 3); q.vertices.foreach_get("co", c); c = c.reshape(-1, 3); d = np.interp(c[:, 2], [.40, .48, .55, .62, .70, .78, .88, 1.0], [0, -.020, -.070, -.118, -.105, -.068, -.040, -.030])
            sm = lambda a, b, u: (lambda k: k * k * (3 - 2 * k))(np.clip((u - a) / (b - a), 0, 1)); wd = 1 - sm(.10, .245, abs(c[:, 0] - x)); c[:, 1] += d * wd
            # low headrest: the roof tube passes over it with room to spare; z above .86 is squeezed to a .958 top
            t_ = np.clip(c[:, 2] - .86, 0, None); c[:, 2] = np.where(c[:, 2] > .86, .86 + .36 * t_ + .64 * .03 * (1 - np.exp(-t_ / .03)), c[:, 2])
            # shoulder-belt slots spread to x = -.362 +/- .092 (HANS spacing), and a 24 mm recess between the wings for the HANS collar
            u_ = c[:, 0] - (x - .007); zb = sm(.62, .72, c[:, 2]) * (1 - sm(.875, .95, c[:, 2])); au = abs(u_)
            def lut(sh):      # shift of |u|: slots move out by sh and open 12 mm wider, smoothed so nothing creases
                g_ = np.linspace(0, .30, 601); y_ = np.interp(g_, [0, .028, .098, .215], [0, sh - .006, sh + .006, 0]); k_ = np.exp(-(np.arange(-24, 25) * .0005 / .0042) ** 2 / 2); return g_, np.convolve(np.pad(y_, 24, mode="edge"), k_ / k_.sum(), "valid")
            c[:, 0] += np.sign(u_) * np.where(u_ < 0, np.interp(au, *lut(.023)), np.interp(au, *lut(.035))) * zb * sm(0, .012, au)
            c[:, 1] -= .024 * (1 - sm(.078, .115, abs(c[:, 0] - x))) * sm(.760, .800, c[:, 2]) * (1 - sm(.925, .957, c[:, 2])); q.vertices.foreach_set("co", c.ravel()); q.update()
        for k in names: q.materials.append(mm.get(k, M.suede_dark))
        # the shell's rolled flange is bare carbon: carry the weave from the shell over the outward half of the rim
        ic, iv = names.index("Carbon Fiber"), names.index("Velvet_Dark"); ce, nn = np.empty(len(q.polygons) * 3), np.empty(len(q.polygons) * 3); q.polygons.foreach_get("center", ce); q.polygons.foreach_get("normal", nn); ce, nn = ce.reshape(-1, 3), nn.reshape(-1, 3)
        from mathutils import kdtree; src = np.nonzero(mi_ == ic)[0]; kd = kdtree.KDTree(len(src)); [kd.insert(ce[i], int(i)) for i in src]; kd.balance(); sd = np.sign(ce[:, 0] - x)
        fl_ = [i for i in np.nonzero((mi_ == iv) & (nn[:, 0] * sd > -.30))[0] if kd.find(ce[i])[2] < .080]; mi_[fl_] = ic; print("NOTE carbon flange", n, len(fl_), "of", int((mi_ == iv).sum()) + len(fl_))
        q.polygons.foreach_set("material_index", mi_)
        o = bpy.data.objects.new(n, q); C_SEAT.objects.link(o); o.parent = ROOT; G.shade(q, 40); o["seat_matrix"] = [c for r in T for c in r]; out.append((o, T))
    return out
SEATS = seats()

# ================================================================= 3. roll cage
TR, TR2 = .0225, .019
HY = -.165                                                                       # main hoop plane; the harness bar is set back between the legs to clear the shells
CAGE = {}
def mir(P): return [V((-p[0], p[1], p[2])) for p in P]
hoopL = [V((-.585, HY - .02, .20)), V((-.585, HY - .02, .70)), V((-.545, HY, .885)), V((-.415, HY + .01, 1.045))]
hoop = hoopL + list(reversed(mir(hoopL)))
CAGE["hoop"] = G.smooth_path(hoop, .012, [0, .10, .14, .10, .10, .14, .10, 0])
# roof side rails -> front corner -> A-pillar leg (left leg read off the reference: 700,140 > 762,260 > 758,330)
legL = [V((-.455, HY + .012, 1.030)), V((-.470, .12, 1.036)), V((-.490, .335, 1.000)), V((-.560, .515, .930)), V((-.606, .590, .845)), V((-.622, .640, .740)), V((-.640, .800, .560)), V((-.640, .860, .220))]
CAGE["railR"] = mir(G.smooth_path(legL, .010, [0, .25, .12, .16, .12, .12, .12, 0]))
# driver's side: the A-pillar leg starts at the front node, and the door-top rail runs low and wide under the cant rail so the helmet has 35+ mm all round
CAGE["legL"] = G.smooth_path([V((-.489, .333, 1.000)), V((-.560, .515, .930)), V((-.606, .590, .845)), V((-.622, .640, .740)), V((-.640, .800, .560)), V((-.640, .860, .220))], .010, [0, .16, .12, .12, .12, 0])
CAGE["railL"] = G.smooth_path([V((-.512, HY + .004, .926)), V((-.573, -.050, .9610)), V((-.573, .170, .9600)), V((-.557, .340, .9450)), V((-.551, .478, .944))], .010, [0, .10, .20, .20, 0])
head = [V((-.505, .360, .992)), V((-.40, .342, 1.026)), V((-.2, .336, 1.038)), V((.2, .336, 1.038)), V((.40, .342, 1.026)), V((.505, .360, .992))]
CAGE["header"] = G.spline(head, .010)
HBY = HY - .108                                                                   # harness bar behind the driver's shell (outer skin reaches y -.231)
CAGE["harness"] = G.smooth_path([V((-.585, HY - .02, .660)), V((-.532, HBY + .006, .660)), V((-.470, HBY, .660)), V((-.190, HBY, .660)), V((-.115, HY - .066, .660)), V((.44, HY - .066, .660)), V((.52, HY - .022, .660)), V((.585, HY - .02, .660))], .012, .05)
CAGE["diag"] = G.smooth_path([V((-.566, HY - .016, .935)), V((-.480, -.244, .898)), V((-.262, -.250, .791)), V((-.180, -.224, .750)), V((-.060, HY - .062, .690))], .012, [0, .10, .10, .12, 0])      # bent round the back of the shell
# roof X-brace: diagonal 1 carries the head padding and runs past the lens, diagonal 2 is the big soft tube top left
CAGE["roof1"] = G.smooth_path([V((-.494, .385, .987)), V((-.334, .302, 1.034)), V((-.196, .197, 1.049)), V((.235, HY + .004, 1.049))], .010, [0, .5, .8, 0])
CAGE["roof2"] = G.smooth_path([V((-.455, HY - .004, .985)), V((-.30, -.105, 1.018)), V((-.12, .010, 1.046)), V((.0, .086, 1.047)), V((.33, .285, 1.040)), V((.494, .385, .987))], .010, [0, .4, .6, .5, .5, 0])
CAGE["backL"] = G.smooth_path([V((-.40, HY, 1.035)), V((-.40, -.44, .93))], .012); CAGE["backR"] = mir(CAGE["backL"])
CAGE["doorL"] = G.smooth_path([V((-.600, HY, .500)), V((-.655, .30, .44)), V((-.640, .845, .420))], .012, .3); CAGE["doorR"] = mir(CAGE["doorL"])
for k, P in CAGE.items(): G.tube(P, TR2 if k in ("backL", "backR", "doorL", "doorR") else TR, "CAGE_" + k, C_CAGE, M.cage_paint, ROOT)
def weld_bead(P, axis_pt, axis_dir, r0, r1):
    pass
def collar(P, i, r, w, name, mat, col=C_CAGE):   # short sleeve around a tube path at index i
    j = max(1, int(w / 2 / (P[1] - P[0]).length)); return G.tube(P[max(0, i - j):i + j + 1], r, name, col, mat, ROOT)
def ziptie(P, i, r, name=None, w=.0048, tail=.022, spin=None, mat=None):
    """nylon tie round a tube path at index i: strap + ratchet head + cut tail"""
    a, b = P[max(0, i - 1)], P[min(len(P) - 1, i + 1)]; T = (b - a).normalized(); T = (T + V((random.uniform(-.16, .16), random.uniform(-.16, .16), random.uniform(-.16, .16)))).normalized(); N = T.orthogonal().normalized(); N = Quaternion(T, spin if spin is not None else random.uniform(0, 6.28)) @ N; Bn = T.cross(N); p = P[i]
    ring = [p + (N * math.cos(t) + Bn * math.sin(t)) * (r + .0009) for t in np.linspace(0, 2 * math.pi, 49)[:-1]]; bm = bmesh.new(); q = [(-w / 2, 0), (w / 2, 0), (w / 2, .0011), (-w / 2, .0011)]; rs = []
    for v in ring: out = (v - p).normalized(); rs.append([bm.verts.new(v + T * x + out * z) for x, z in q])
    for k in range(len(rs)):
        for m in range(4): bm.faces.new((rs[k][m], rs[k][(m + 1) % 4], rs[(k + 1) % len(rs)][(m + 1) % 4], rs[(k + 1) % len(rs)][m]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); o1 = G.obj("ziptie", bm, C_CAGE, mat or M.nylon, ROOT, True, 40)
    hd = p + N * (r + .0024); Mx = Matrix(((Bn.x, T.x, N.x, hd.x), (Bn.y, T.y, N.y, hd.y), (Bn.z, T.z, N.z, hd.z), (0, 0, 0, 1))); o2 = G.box((.0066, .0072, .0046), "ziphead", C_CAGE, mat or M.nylon, Mx, ROOT, .0008, 2)
    t0 = hd + Bn * .003; pts = [t0, t0 + Bn * tail * .4 + N * .001, t0 + Bn * tail + N * random.uniform(.002, .007)]; o3 = G.sweep(G.spline(pts, .004), [(-.0006, -w / 2 * .85), (.0006, -w / 2 * .85), (.0006, w / 2 * .85), (-.0006, w / 2 * .85)], "ziptail", C_CAGE, mat or M.nylon, ROOT, up=N)
    return [o1, o2, o3]
def foam(P, i0, i1, r0, r1, name, cut=.0035):
    """split foam sleeve with rough-cut ends"""
    Q = P[i0:i1 + 1]; lump = lambda t, i: .0030 * NZ.noise(V((math.cos(t) * 1.3, math.sin(t) * 1.3, i * .035))) + .0008 * NZ.noise(V((math.cos(t) * 5, math.sin(t) * 5, i * .2)))
    o = G.sweep(Q, lambda s, i: [((r1 + lump(t, i)) * math.cos(t), (r1 + lump(t, i)) * math.sin(t)) for t in (2 * math.pi * k / 96 for k in range(96))], name, C_CAGE, M.foam, ROOT, cap=False)
    # annular end faces, finely tessellated and torn
    F = G.frames(Q)
    for e, sg in ((0, -1), (len(Q) - 1, 1)):
        T, N, Bn = F[e]; bm = bmesh.new(); rr = np.linspace(r0, r1, 9); g = []
        for a, r in enumerate(rr):
            row = []
            for k in range(96):
                t = 2 * math.pi * k / 96; jit = 0 if a in (0, 8) else random.uniform(-cut, cut) * .5; r2 = r + lump(t, e) * (a / 8); row.append(bm.verts.new(Q[e] + N * r2 * math.cos(t) + Bn * r2 * math.sin(t) + T * sg * jit))
            g.append(row)
        for a in range(8):
            for k in range(96): bm.faces.new((g[a][k], g[a][(k + 1) % 96], g[a + 1][(k + 1) % 96], g[a + 1][k]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces); G.obj(name + "_end", bm, C_CAGE, M.foam_cut, ROOT, True, 180)
    return o
def tape(P, i0, i1, r, name, mat, pitch=.034, lift=.0010, seed=0, wrinkle=.0011):
    """spiral wrapped tape/cloth: a sleeve whose radius steps at each overlap, with soft lumps and wrinkles"""
    ds = (P[1] - P[0]).length; so = V((seed * 7.3, seed * 3.1, 0))
    def prof(s, i):
        z = i * ds; out = []
        for k in range(64):
            t = 2 * math.pi * k / 64; f = (z / pitch + k / 64) % 1.0; q = V((math.cos(t), math.sin(t), 0)) + so; wr = wrinkle * (1.1 * NZ.noise(q * .9 + V((0, 0, z * 16))) + .55 * NZ.noise(q * 2.1 + V((0, 0, z * 34))) + .30 * NZ.noise(q * 4.6 + V((0, 0, z * 80)))); rr = r + lift * (1 - min(1, f / .06)) + wr; out.append((rr * math.cos(t), rr * math.sin(t)))
        return out
    return G.sweep(P[i0:i1 + 1], prof, name, C_CAGE, mat, ROOT, angle=60)
def idx(P, q): return min(range(len(P)), key=lambda i: (P[i] - V(q)).length)
def fine(P, st=.0025): return G.resample(P, st)
RL, HD, DG, HB, HP, R1 = (fine(CAGE[k]) for k in ("legL", "header", "diag", "harness", "hoop", "roof1"))
# foam by the driver's head: block on the roof diagonal (rough cut face towards the lens) bound with grey tape down to the corner, second pad on the leg
k0, k1, k2 = idx(R1, (-.246, .236, 1.045)), idx(R1, (-.320, .290, 1.036)), idx(R1, (-.478, .374, .992)); FR = .0385
def clear_of(P, i, others, gap):
    """walk along P until it is gap away from the axes of the other tubes: padding stops short of a node, as on a real cage"""
    while i < len(P) - 2 and min((P[i] - q).length for O_ in others for q in O_) < gap: i += 1
    return i
k2 = clear_of(R1, k2, [RL], .082); foam(R1, k1, k0, TR, FR, "CAGE_foamA", cut=.0003); tape(R1, k2, k1 + 24, FR - .0022, "CAGE_foamA_tape", M.tape_grey, .042, .0008, 1, .0005); tape(R1, k2 - 1, k2 + 8, FR - .0010, "CAGE_foamA_band", M.tape_black, 9.0, 0, 6, .0002)
j0, j1 = idx(RL, (-.492, .350, .997)), idx(RL, (-.548, .488, .942)); j0 = clear_of(RL, j0, [R1, HD], .070); print("NOTE PAD A ends at", [round(c, 3) for c in R1[k2]], "B from", [round(c, 3) for c in RL[j0]], "length mm", round(1000 * (RL[j1] - RL[j0]).length)); foam(RL, j0, j1, TR, .0385, "CAGE_foamB", cut=.0003); tape(RL, j0 + 1, j1 - 1, .0392, "CAGE_foamB_tape", M.tape_black, .036, .0006, 2, .0005)
for q, r in (((-.324, .294, 1.035), FR), ((-.395, .332, 1.016), FR - .0008), ((-.442, .356, 1.003), FR - .0008)):
    if idx(R1, q) > k2 + 12: ziptie(R1, idx(R1, q), r)
for q, r in (((-.525, .425, .965), .0405), ((-.600, .580, .860), TR), ((-.618, .625, .775), TR)): ziptie(RL, idx(RL, q), r)
# header: cloth-wrapped tube, loom in spiral wrap underneath, ties at uneven spacing
tape(HD, 8, len(HD) - 9, .0252, "CAGE_header_wrap", M.wrap_cloth, .140, .0008, 3, .0016)
ease = lambda u: (lambda k: k * k * (3 - 2 * k))(min(1, max(0, u))); LO = [p + V((0, .016 + .022 * ease((p.x - .06) / .16), -.0345 - .003 * math.sin(i * .031) + .046 * ease((p.x - .06) / .16))) for i, p in enumerate(HD) if -.40 < p.x < .24]; LO = fine(LO); tape(LO, 0, len(LO) - 1, .0135, "CAGE_loom", M.loom, .110, .0007, 4, .0012)
for x in (-.345, -.235, -.12, .02): i = idx(HD, (x, .336, 1.03)); ziptie([p + V((0, .007, -.0150)) for p in HD], i, .0385, tail=.012)
for x in (.125, .21, .30, .415): ziptie(HD, idx(HD, (x, .336, 1.03)), .0262, tail=.012)
# main-hoop diagonal: vinyl sleeve, ties, clevis on the harness bar
tape(DG, 10, len(DG) - 60, .0252, "CAGE_diag_wrap", M.vinyl, .150, .0006, 5, .0012)
for f in (.40, .57, .70, .80): collar(DG, int(len(DG) * f), .0283, .0085, "CAGE_diag_ring", M.rubber)
for f in (.33, .635): ziptie(DG, int(len(DG) * f), .0268)
clv = DG[-1]; dT = (DG[-1] - DG[-20]).normalized()
G.lathe([(0, 0), (.0235, 0), (.0275, .004), (.0275, .030), (.0255, .034), (.0232, .036)], "CAGE_clevis_collar", C_CAGE, M.cage_paint, Matrix.Translation(DG[-46]) @ V((0, 0, 1)).rotation_difference(dT).to_matrix().to_4x4(), ROOT)
for sy in (-.017, .017):
    Mx = Matrix.Translation(clv + V((0, sy, 0)) - dT * .020) @ Matrix(((dT.x, 0, -dT.z, 0), (0, 1, 0, 0), (dT.z, 0, dT.x, 0), (0, 0, 0, 1))); G.box((.082, .006, .046), "CAGE_clevis_cheek", C_CAGE, M.cage_paint, Mx, ROOT, .0025)
def bolt(p, n, r=.0065, h=.006, name="bolt", mat=None, col=C_CAGE, washer=True):
    q = V((0, 0, 1)).rotation_difference(V(n).normalized()).to_matrix().to_4x4(); X = Matrix.Translation(V(p)) @ q @ Matrix.Rotation(random.uniform(0, 1), 4, "Z"); o = []
    if washer: o.append(G.lathe([(0, 0), (r * 1.75, 0), (r * 1.75, .0012), (0, .0012)], name + "_w", col, M.zinc, X, ROOT, 40))
    o.append(G.lathe([(0, .0012), (r * 1.08, .0012), (r * 1.08, h * .8), (r * .98, h), (r * .60, h), (r * .56, h * .45), (0, h * .45)], name, col, mat or M.bolt, X, ROOT, 24)); return o
bolt(clv + V((0, -.0205, 0)) - dT * .004, (0, -1, 0), .0095, .009); bolt(clv + V((0, .0205, 0)) - dT * .004, (0, 1, 0), .0095, .009)
# gussets and foot plates
def gusset(p, a, b, s=.055, name="CAGE_gusset"):
    a, b = V(a).normalized(), V(b).normalized(); n = a.cross(b).normalized(); bm = bmesh.new(); q = [V((0, 0, 0)), a * s, a * s * .45 + b * s * .45, b * s]; t = .0015
    lo, hi = [bm.verts.new(V(p) + v - n * t) for v in q], [bm.verts.new(V(p) + v + n * t) for v in q]; bm.faces.new(list(reversed(lo))); bm.faces.new(hi)
    for k in range(4): bm.faces.new((lo[k], lo[(k + 1) % 4], hi[(k + 1) % 4], hi[k]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); return G.obj(name, bm, C_CAGE, M.cage_paint, ROOT, True, 30)
gusset((.505, .352, .985), (-1, -.05, .12), (.12, -1, .12)); gusset((-.497, .352, .990), (1, -.05, .12), (-.30, .85, -.33)); 
gusset((.440, HY + .02, 1.030), (0, 1, 0), (-1, 0, .05))

# ================================================================= 4. harness hardware (webbing on the suit belongs to the driver)
def seat_pt(T, p): return T @ V(p)
def strap(P, w, name, mat=None, th=.0016, up=V((0, 0, 1)), col=C_SEAT, **k): return G.sweep(P, G.rrect(th, w, th * .45, 2), name, col, mat or M.webbing, ROOT, up=up, angle=30, **k)
if STAGE < 2:
    bpy.ops.wm.save_as_mainfile(filepath=OUT); print("SAVED", OUT); sys.exit()
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cockpit_build2.py")).read())
if STAGE >= 3: exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cockpit_build3.py")).read())
if "--deliver" in A: exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cockpit_deliver.py")).read())
bpy.ops.wm.save_as_mainfile(filepath=OUT, compress="--deliver" in A); print("SAVED", OUT)
