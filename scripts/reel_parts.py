"""Shared by both reel cars: a tyre that stands on the road (flat patch, bulging sidewall, whatever the wheel's spin), a machined centre-lock nut, a slotted ventilated disc, a six-piston caliper."""
import bpy, bmesh, math, numpy as np
from mathutils import Vector, Matrix
def squash(o, ref, c, n, h, ax, Rt, ri, bulge=.009, eps=.005):      # all in the frame of ref (which does not spin): wheel centre c, road plane n.p = h, outward axle direction ax
    ng = bpy.data.node_groups.new("SQUASH_" + o.name, "GeometryNodeTree"); ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry"); ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry"); N, K = ng.nodes.new, ng.links.new
    gi, go, oi, inv, pos, t1, t2, sp = N("NodeGroupInput"), N("NodeGroupOutput"), N("GeometryNodeObjectInfo"), N("FunctionNodeInvertMatrix"), N("GeometryNodeInputPosition"), N("FunctionNodeTransformPoint"), N("FunctionNodeTransformPoint"), N("GeometryNodeSetPosition"); oi.transform_space = "RELATIVE"; oi.inputs["Object"].default_value = ref; tm = next(q for q in oi.outputs if q.type == "MATRIX"); K(tm, inv.inputs[0]); K(pos.outputs[0], t1.inputs[0]); K(inv.outputs[0], t1.inputs[1])
    def vm(op, a, b=None, s=None):
        q = N("ShaderNodeVectorMath"); q.operation = op
        for i, v in ((0, a), (1, b)):
            if v is None: continue
            if hasattr(v, "links"): K(v, q.inputs[i])
            else: q.inputs[i].default_value = v
        if s is not None: K(s, q.inputs["Scale"]) if hasattr(s, "links") else setattr(q.inputs["Scale"], "default_value", s)
        return q.outputs["Value"] if op in ("DOT_PRODUCT", "LENGTH") else q.outputs[0]
    def ma(op, *v):
        q = N("ShaderNodeMath"); q.operation = op
        for i, x in enumerate(v): K(x, q.inputs[i]) if hasattr(x, "links") else setattr(q.inputs[i], "default_value", x)
        return q.outputs[0]
    def mr(v, a, b, c_=0., d=1.):
        q = N("ShaderNodeMapRange"); q.interpolation_type = "SMOOTHSTEP"; K(v, q.inputs[0])
        for i, x in enumerate((a, b, c_, d)): q.inputs[i+1].default_value = x
        return q.outputs[0]
    p = t1.outputs[0]; q = vm("SUBTRACT", p, tuple(c)); a = vm("DOT_PRODUCT", q, tuple(ax)); rad = vm("SUBTRACT", q, vm("SCALE", tuple(ax), None, a)); r = vm("LENGTH", rad); down = ma("DIVIDE", ma("MULTIPLY", vm("DOT_PRODUCT", rad, tuple(n)), -1.), ma("MAXIMUM", r, .01)); w = ma("MULTIPLY", mr(down, .80, .995), ma("SINE", ma("MULTIPLY", mr(r, ri, Rt), math.pi))); side = ma("MULTIPLY", ma("SIGN", a), mr(ma("ABSOLUTE", a), .04, .12)); p1 = vm("ADD", p, vm("SCALE", tuple(ax), None, ma("MULTIPLY", ma("MULTIPLY", w, side), bulge)))
    d = ma("SUBTRACT", vm("DOT_PRODUCT", p1, tuple(n)), h); up = ma("MULTIPLY", ma("SUBTRACT", ma("SQRT", ma("ADD", ma("MULTIPLY", d, d), eps*eps)), d), .5); p2 = vm("ADD", p1, vm("SCALE", tuple(n), None, up)); K(p2, t2.inputs[0]); K(tm, t2.inputs[1]); K(gi.outputs[0], sp.inputs[0]); K(t2.outputs[0], sp.inputs["Position"]); K(sp.outputs[0], go.inputs[0]); m = o.modifiers.new("squash", "NODES"); m.node_group = ng; return m
def rings(bm, prof, seg, rad=None, cap=(True, True), mi=None):      # lathe about x: prof = (x, r); rad(theta, r) may shape the outline
    T = np.linspace(0, 2*math.pi, seg, endpoint=False); V = []
    for x, r in prof: V.append([bm.verts.new((x, (rad(t, r) if rad else r)*math.cos(t), (rad(t, r) if rad else r)*math.sin(t))) for t in T])
    for i in range(len(V) - 1):
        for k in range(seg): f = bm.faces.new((V[i][k], V[i][(k+1) % seg], V[i+1][(k+1) % seg], V[i+1][k])); f.material_index = mi[i] if mi else 0
    if cap[0]: bm.faces.new(V[0]).material_index = mi[0] if mi else 0
    if cap[1]: bm.faces.new(V[-1][::-1]).material_index = mi[-1] if mi else 0
def nut(bm, sx, x0):                                               # anodised race nut with twelve drive lugs, steel spindle end, locking clip; material slots: 0 nut, 1 steel
    b2 = bmesh.new(); lug = lambda t, r: r + (.0030*math.tanh(3.2*math.cos(12*t)) if r > .040 else 0)
    rings(b2, [(-.012, .0560), (-.004, .0560), (-.0015, .0545), (-.0015, .0475), (.0005, .0465), (.0240, .0462), (.0272, .0445), (.0284, .0418), (.0284, .0345), (.0268, .0330), (.0120, .0325), (.0120, .0005)], 288, lug, (True, True)); rings(b2, [(.010, .0290), (.0205, .0290), (.0222, .0275), (.0222, .0140), (.0170, .0125), (.0170, .0005)], 96, None, (True, True), [1]*6)
    rings(b2, [(.0225, .0318), (.0245, .0318), (.0245, .0296), (.0225, .0296)], 96, None, (False, False), [1]*4)
    bmesh.ops.transform(b2, matrix=Matrix.Translation((x0, 0, 0)) @ Matrix.Diagonal((sx, 1, 1, 1)), verts=b2.verts); me = bpy.data.meshes.new("t"); b2.to_mesh(me); b2.free(); bm.from_mesh(me); bpy.data.meshes.remove(me)
def disc(bm, x, R, ri, t=.034, vanes=60):                           # two rings with curved vanes between, floating on a bell; slots: 0 friction, 1 bell, 2 dark
    g = t*.30
    for s in (-1, 1): rings(bm, [(x + s*g/2, ri), (x + s*g/2, R - .0008), (x + s*(g/2 + .0008), R), (x + s*(t/2 - .0010), R), (x + s*t/2, R - .0010), (x + s*t/2, ri + .001), (x + s*(t/2 - .001), ri), (x + s*g/2, ri)], 220, None, (False, False), [2, 0, 0, 0, 0, 0, 2])
    for k in range(vanes):
        a0 = 2*math.pi*k/vanes; P = [(ri + .004 + (R - ri - .007)*q, a0 + .16*q) for q in np.linspace(0, 1, 6)]; L, U = [], []
        for r, a_ in P: ca, sa = math.cos(a_), math.sin(a_); L.append([bm.verts.new((x + s*g/2, r*ca - w*sa, r*sa + w*ca)) for s in (-1, 1) for w in (-.0016, .0016)])
        for i in range(5): A, B = L[i], L[i+1]; [setattr(bm.faces.new(f), "material_index", 2) for f in ((A[0], B[0], B[2], A[2]), (A[1], A[3], B[3], B[1]))]
        bm.faces.new((L[5][0], L[5][1], L[5][3], L[5][2])).material_index = 2
    rings(bm, [(x + .010, .062), (x + .010, ri - .014), (x + .006, ri - .010), (x - .006, ri - .010), (x - .010, ri - .014), (x - .010, .062)], 180, None, (False, False), [1]*5)
    for k in range(12):
        a_ = 2*math.pi*(k + .5)/12; M = Matrix.Translation((x, (ri - .003)*math.cos(a_), (ri - .003)*math.sin(a_))) @ Matrix.Rotation(math.pi/2, 4, "Y"); r_ = bmesh.ops.create_cone(bm, cap_ends=True, segments=20, radius1=.0085, radius2=.0085, depth=t + .003, matrix=M); [setattr(f, "material_index", 1) for f in {f for v in r_["verts"] for f in v.link_faces}]
def caliper(bm, x, ang, Rd, w=.150, span=74):                       # monobloc: two bodies and the bridge over the disc, pistons as domes, bolts; slots: 0 paint, 1 steel, 2 dark. ang = middle, degrees from +y towards +z
    r0, r1, r2 = Rd - .062, Rd + .008, Rd + .031; n = 28; A = np.radians(np.linspace(ang - span/2, ang + span/2, n)); hw = w/2
    def taper(i): q = abs(2*i/(n - 1) - 1); return 1 - .30*max(0., (q - .72)/.28)**1.6
    sec = lambda k: [(-hw*k, r0 + .010), (-hw*k + .006, r0), (-.026, r0), (-.024, r0 + .004), (-.024, r1), (.024, r1), (.024, r0 + .004), (.026, r0), (hw*k - .006, r0), (hw*k, r0 + .010), (hw*k, r1 - .006), (hw*k - .012, r1 + .010), (hw*k - .030, r2), (-hw*k + .030, r2), (-hw*k + .012, r1 + .010), (-hw*k, r1 - .006)]
    V = [[bm.verts.new((x + u, r*math.cos(a_), r*math.sin(a_))) for u, r in sec(taper(i))] for i, a_ in enumerate(A)]; m = len(V[0])
    for i in range(n - 1): [bm.faces.new((V[i][k], V[i][(k+1) % m], V[i+1][(k+1) % m], V[i+1][k])) for k in range(m)]
    bm.faces.new(V[0]); bm.faces.new(V[-1][::-1]); 
    for q in (-24, 0, 24):
        a_ = math.radians(ang + q); rr = r0 + .031
        for s in (-1, 1):
            M = Matrix.Translation((x + s*(hw - .001), rr*math.cos(a_), rr*math.sin(a_))) @ Matrix.Rotation(s*math.pi/2, 4, "Y"); bmesh.ops.create_cone(bm, cap_ends=True, segments=40, radius1=.0215, radius2=.0195, depth=.006, matrix=M @ Matrix.Translation((0, 0, .002))); r_ = bmesh.ops.create_cone(bm, cap_ends=True, segments=32, radius1=.0130, radius2=.0125, depth=.004, matrix=M @ Matrix.Translation((0, 0, .0065))); [setattr(f, "material_index", 1) for f in {f for v in r_["verts"] for f in v.link_faces}]
    for q in (-31, -12, 12, 31):
        a_ = math.radians(ang + q)
        for s in (-1, 1): r_ = bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=.0062, radius2=.0062, depth=.007, matrix=Matrix.Translation((x + s*(hw - .030), (r2 + .002)*math.cos(a_), (r2 + .002)*math.sin(a_))) @ Matrix.Rotation(a_ - math.pi/2, 4, "X")); [setattr(f, "material_index", 1) for f in {f for v in r_["verts"] for f in v.link_faces}]

def race_tyre(name, Rt, ri, hw, npitch=54, depth=.0075):           # cut rain tyre whose mesh follows the grooves, so that every block has a crisp edge; attributes: groove 0..1, side = height on the sidewall 0..1
    half = hw - .016; H = Rt - ri; P = 2*math.pi*Rt/npitch; sl = .62
    ph = [(-.014, 0, 0), (-.009, 0, 1), (.009, 0, 1), (.014, 0, 0), (.13, 0, 0), (.26, 0, 0), (.383, 0, 0), (.396, 1, 0), (.5, 1, 0), (.604, 1, 0), (.617, 0, 0), (.74, 0, 0), (.87, 0, 0)]                     # phase in one pitch: lateral groove, sipe
    cg = [(-half*.62, .013), (-half*.21, .016), (half*.21, .016), (half*.62, .013)]; e = .0003; B = sorted({round(v, 6) for c, w in cg for v in (c - w/2 - e, c - w/2 + e, c, c + w/2 - e, c + w/2 + e)} | {round(s*half*k + q, 6) for s in (-1, 1) for k in (.10, .28, .56) for q in (-e, e)} | {-half, half}); tv = []
    for a_, b_ in zip(B[:-1], B[1:]): m = max(1, int(math.ceil((b_ - a_)/.011))); tv += [a_ + (b_ - a_)*k/m for k in range(m)]
    tv.append(half); tv = np.array(tv); crown = Rt - .0045*(np.abs(tv)/half)**2.4
    pr = [(hw*.80, ri), (hw*.90, ri + .12*H), (hw*.985, ri + .30*H), (hw*1.02, ri + .52*H), (hw*1.012, ri + .72*H), (hw*.985, Rt - .0190), (half + .0070, Rt - .0105)]; q = np.array(pr); sg = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; tt = np.linspace(0, sg[-1], 30); f = lambda c: (lambda y: np.r_[y[0], np.convolve(y, [.25, .5, .25], "valid"), y[-1]])(np.interp(tt, sg, c)); sv, sr = f(f(q[:, 0]) if False else q[:, 0]), f(q[:, 1])
    V = np.r_[-sv, tv, sv[::-1]]; Rr = np.r_[sr, crown, sr[::-1]]; ns, nt = len(sv), len(tv); m = len(V); cols = [(k + p, l, s) for k in range(npitch) for p, l, s in ph]; n = len(cols); U = np.array([c[0] for c in cols])*P/Rt; lat = np.array([c[1] for c in cols], float); sip = np.array([c[2] for c in cols], float); av = np.minimum(np.abs(V), half + .004); UU = U[:, None] - sl*av[None]/Rt
    D = np.zeros((n, m)); tr = slice(ns, ns + nt); at = np.abs(tv); circ = np.zeros(nt)
    for c, w in cg: circ = np.maximum(circ, (np.abs(tv - c) < w/2 - e*.5).astype(float))
    D[:, tr] = np.maximum(np.maximum(circ[None], lat[:, None]*(at > half*.10)[None]), .55*sip[:, None]*((at > half*.28) & (at < half*.56))[None])
    for j in range(ns):
        k = float(np.clip((sr[j] - (Rt - .024))/.0135, 0, 1)); D[:, j] = lat*k*.8; D[:, m - 1 - j] = lat*k*.8               # the grooves run out over the shoulder
    RR = Rr[None] - depth*D; co = np.stack([np.tile(V, (n, 1)), RR*np.cos(UU), RR*np.sin(UU)], -1).reshape(-1, 3); i, j = np.meshgrid(np.arange(n), np.arange(m - 1), indexing="ij"); A = (i*m + j).ravel(); C = (((i + 1) % n)*m + j).ravel(); me = bpy.data.meshes.new(name); me.from_pydata(co.tolist(), [], np.stack([A, A + 1, C + 1, C], 1).tolist())
    # side: near the rim the wall is narrower than the tread. Counted as tread, the value ran through the lettering a second time and drew it squashed flat
    me.attributes.new("groove", "FLOAT", "POINT").data.foreach_set("value", D.astype(np.float32).ravel()); wall_ = (np.arange(m) < ns) | (np.arange(m) >= m - ns); me.attributes.new("side", "FLOAT", "POINT").data.foreach_set("value", np.tile(np.where(np.abs(V) > half + .004, (Rr - ri)/H, np.where(wall_, .18, 2.)), (n, 1)).astype(np.float32).ravel()); me.shade_smooth(); me.set_sharp_from_angle(angle=math.radians(34)); me.validate(); at_ = me.attributes.get("sharp_edge")
    if at_:                                                        # crisp edges belong to the blocks only; on the plain sidewall they showed as a dashed bright ring
        q_ = np.zeros(len(me.edges), bool); at_.data.foreach_get("value", q_); ev = np.empty(len(me.edges)*2, np.int64); me.edges.foreach_get("vertices", ev); q_[((np.abs(V) > half + .004) & (Rr < Rt - .026))[ev.reshape(-1, 2) % m].all(1)] = False; at_.data.foreach_set("value", q_)
    return me
def tyre_material(G, m, png, dust=.35, ink=(.55, .55, .54)):       # wet black rubber, worn lettering, water in the pattern
    g = G(m); p, x, y, z = g.obj(); at = lambda n: (lambda q: (setattr(q, "attribute_name", n), q.outputs["Fac"])[1])(g.n("ShaderNodeAttribute")); d, sd = at("groove"), at("side"); nz = g.noise(p, 34, 5, .6); w = g.rng(g.noise(p, 10, 5, .6), .34, .62, .30, 1.); c = g.mix(nz, (.0095, .0095, .0098), (.019, .0185, .018)); c = g.mix(d, c, (.004, .004, .004)); c = g.mix(g.math("MULTIPLY", g.math("MULTIPLY", g.rng(g.noise(p, 6, 6, .62), .46, .70), g.rng(d, 0, 1, .55, 1.)), dust), c, (.052, .045, .036))
    cb = g.n("ShaderNodeCombineXYZ"); g.k(g.math("MULTIPLY", g.math("MULTIPLY", g.math("ARCTAN2", z, y), -3/(2*math.pi)), g.math("SIGN", x)), cb.inputs[0]); vv = g.math("DIVIDE", g.math("SUBTRACT", sd, .27), .44); g.k(vv, cb.inputs[1]); im = g.img(png, vec=cb.outputs[0], ext="REPEAT"); im.interpolation = "Cubic"; on = g.math("MULTIPLY", g.math("MULTIPLY", im.outputs[1], g.math("MULTIPLY", g.math("GREATER_THAN", vv, .09), g.math("LESS_THAN", vv, .91))), g.rng(g.noise(p, 26, 5, .7), .30, .52, .45, 1.)); c = g.mix(on, c, ink)
    rib = g.math("MULTIPLY", g.math("ADD", g.math("SINE", g.math("MULTIPLY", sd, 150.)), 1.), g.math("MULTIPLY", g.rng(sd, .27, .20), .5)); bp = g.n("ShaderNodeBump"); bp.inputs["Strength"].default_value = .5; bp.inputs["Distance"].default_value = .0008; g.k(g.math("ADD", g.math("ADD", rib, g.math("MULTIPLY", on, .8)), g.math("MULTIPLY", g.noise(p, 170, 4, .6), .35)), bp.inputs["Height"]); b2 = g.n("ShaderNodeBump"); b2.inputs["Strength"].default_value = .22; b2.inputs["Distance"].default_value = .0007; g.k(g.noise(p, 90, 4, .6), b2.inputs["Height"])
    b = g.bsdf(Base_Color=c, Roughness=g.rng(nz, .3, .7, .34, .55), Specular_IOR_Level=.5, Coat_Weight=g.math("MULTIPLY", w, .85), Coat_IOR=1.33, Coat_Roughness=g.rng(g.noise(p, 24, 4, .6), .3, .7, .04, .20)); g.k(bp.outputs[0], b.inputs["Normal"]); g.k(b2.outputs[0], b.inputs["Coat Normal"]); return m
