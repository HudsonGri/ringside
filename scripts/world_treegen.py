"""Procedural Eifel trees as hair curves (vectorised level-by-level growth). Builds scenes/w_lib_trees.blend.
   blender -b --factory-startup -P world_treegen.py"""
import bpy, numpy as np, os, sys, math
R = os.path.expanduser("~/ring")
def unit(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
def perp(d, az):
    a = np.where(np.abs(d[:, 2:3]) < .9, np.array([[0, 0, 1.]]), np.array([[1., 0, 0]])); u = unit(np.cross(d, a)); v = np.cross(d, u); return u * np.cos(az)[:, None] + v * np.sin(az)[:, None]
class Tree:
    def __init__(s, seed): s.r = np.random.default_rng(seed); s.pts, s.rad, s.lvl, s.rnd = [], [], [], []
    def poly(s, P, D, L, r0, r1, k, wob, trop, tz=(0, 0, 1.), lvl=0, curl=None, keep=True):
        """n branches -> (n,k,3) polylines. trop pulls direction to tz (scalar or per-branch), curl(u) adds a pull profile along the branch"""
        n = len(P); X = np.zeros((n, k, 3)); X[:, 0] = P; d = unit(D.copy()); st = (L / (k - 1))[:, None]; tz = np.asarray(tz, float); trop = np.broadcast_to(np.asarray(trop, float), (n,))
        m = s.r.normal(size=(n, 3)) * wob
        for i in range(1, k):
            m = .55 * m + s.r.normal(size=(n, 3)) * wob; t = trop if curl is None else trop * curl(i / (k - 1)); d = unit(d + m + t[:, None] * tz); X[:, i] = X[:, i - 1] + d * st
        u = np.linspace(0, 1, k)[None]; rr = r0[:, None] * (1 - u) ** .85 + r1[:, None] * (1 - (1 - u) ** .85) if np.ndim(r1) else r0[:, None] * (1 - u) ** .85 + r1
        if keep: s.pts.append(X); s.rad.append(rr); s.lvl.append(np.full(n, lvl, np.float32)); s.rnd.append(s.r.random(n).astype(np.float32))
        return X, rr
    def kids(s, X, rr, per, u0, u1, ang, jitter=.18, spread=None):
        """child origins on parents: returns P, D, parent index, u, local radius"""
        n, k = X.shape[:2]; per = np.broadcast_to(np.asarray(per), (n,)).astype(int); par = np.repeat(np.arange(n), per); o = np.concatenate([np.arange(p) for p in per]) if len(per) else np.zeros(0)
        u = u0 + (u1 - u0) * np.clip((o + .5 + s.r.uniform(-.45, .45, len(par))) / np.maximum(per[par], 1), 0, 1); f = u * (k - 1); i = np.minimum(f.astype(int), k - 2); w = (f - i)[:, None]
        P = X[par, i] * (1 - w) + X[par, i + 1] * w; T = unit(X[par, i + 1] - X[par, i]); rad = rr[par, i] * (1 - w[:, 0]) + rr[par, i + 1] * w[:, 0]
        az = (o * 2.39996 + s.r.uniform(0, 6.28, n)[par] + s.r.normal(size=len(par)) * .5) if spread is None else spread(o, par, len(par)); a = (ang(u) if callable(ang) else np.full(len(par), ang)) + s.r.normal(size=len(par)) * jitter
        D = T * np.cos(a)[:, None] + perp(T, az) * np.sin(a)[:, None]; return P, D, par, u, rad
    def curves(s, name, mats, lvl_mat=None):
        sizes = np.concatenate([np.full(len(p), p.shape[1]) for p in s.pts]); c = bpy.data.hair_curves.new(name); c.add_curves(sizes.tolist())
        pos = np.concatenate([p.reshape(-1, 3) for p in s.pts]).astype(np.float32); rad = np.concatenate([r.ravel() for r in s.rad]).astype(np.float32); c.attributes["position"].data.foreach_set("vector", pos.ravel()) if "position" in c.attributes else c.position_data.foreach_set("vector", pos.ravel())
        a = c.attributes.get("radius") or c.attributes.new("radius", "FLOAT", "POINT"); a.data.foreach_set("value", rad)
        a = c.attributes.new("lvl", "FLOAT", "CURVE"); a.data.foreach_set("value", np.concatenate(s.lvl)); a = c.attributes.new("rnd", "FLOAT", "CURVE"); a.data.foreach_set("value", np.concatenate(s.rnd))
        for m in mats: c.materials.append(m)
        o = bpy.data.objects.new(name, c); print(name, "curves", len(sizes), "keys", len(pos), "h %.1f" % pos[:, 2].max(), "w %.1f" % np.ptp(pos[:, 0])); return o
def beech(seed, H=22, clear=.22, spread=5.2, dens=1.0, r0=None, lean=(0, 0), lo_ang=72, fork=.52, leaders=4, thick=1., tw=1.):
    """decurrent broadleaf: bole that forks into rising leaders, wide lower limbs, dense fine twigs"""
    t = Tree(seed); q = t.r; r0 = r0 or H * .0102; hb = H * (fork + .16)
    X0, R0 = t.poly(np.zeros((1, 3)) - [[0, 0, .35]], np.array([[lean[0], lean[1], 1.]]), np.array([hb]), np.array([r0]), r0 * .34, 22, .013, .05, lvl=0); R0[0, :3] *= [1.5, 1.16, 1.04]
    azl = q.uniform(0, 6.28); P, D, p, u, rr = t.kids(X0, R0, leaders, fork / (fork + .16) * .82, 1.0, np.radians(33), .09, spread=lambda o, par, n: azl + o * 6.283 / leaders + q.normal(size=n) * .22); LL = (H - P[:, 2]) * 1.16 * q.uniform(.86, 1.05, len(u)); XL, RL = t.poly(P, D, LL, rr * .74 * min(thick, 1.12), .005, 16, .040, .040, lvl=1)
    n1 = max(10, int(23 * dens * H / 22)); P, D, p, u, rr = t.kids(X0, R0, n1, clear * H / hb, .97, lambda u: np.radians(np.interp(u, [clear * H / hb, 1], [lo_ang, 44])), .13); v = np.clip((P[:, 2] - clear * H) / (H * (fork + .16 - clear)), 0, 1); LB = spread * (.86 + .52 * np.sin(np.pi * np.clip(v * .9 + .12, 0, 1))) * q.uniform(.66, 1.15, len(u)); XB, RB = t.poly(P, D, LB, np.minimum(rr * .55 * min(thick, 1.2), (.0105 * LB + .012) * thick), .004, 16, .058, .05 + .045 * v, lvl=1)
    # side limbs along the leaders give the rounded top
    P, D, p, u, rr = t.kids(XL, RL, np.maximum(7, LL * 1.9 * dens).astype(int), .10, .97, np.radians(54), .16); LS = np.clip(spread * .98 * (1 - .70 * u) * q.uniform(.6, 1.15, len(u)), .5, None); XS, RS = t.poly(P, D, LS, np.minimum(rr * .6 * min(thick, 1.2), (.009 * LS + .008) * thick), .0036, 16, .06, .07, lvl=1)
    XX, RR, LX = np.concatenate([np.pad(XL, ((0, 0), (0, 0), (0, 0))), XB, XS]), np.concatenate([RL, RB, RS]), np.concatenate([LL * .8, LB, LS])
    P, D, p, u, rr = t.kids(XX, RR, np.maximum(6, LX * 4.2 * dens).astype(int), .14, .995, np.radians(46), .2); L2 = (.33 * LX[p] * (1 - .60 * u) + .28) * q.uniform(.55, 1.25, len(u)); L2 = np.minimum(L2, 2.4); X2, R2 = t.poly(P, D, L2, np.minimum(rr * .62 * min(thick, 1.2), (.0062 * L2 + .005) * thick), .0026, 9, .08, .05, lvl=2)
    P, D, p, u, rr = t.kids(X2, R2, np.maximum(4 if tw == 1 else 2, L2 * 9.5 * dens * tw).astype(int), .06, 1.0, np.radians(43), .22); L3 = (.34 * L2[p] * (1 - .45 * u) + .16) * q.uniform(.6, 1.3, len(u)); X3, R3 = t.poly(P, D, L3, np.minimum(rr * .75, .0042 * L3 + .0032), .0021, 6, .095, .045, lvl=3)
    P, D, p, u, rr = t.kids(X3, R3, np.maximum(4 if tw == 1 else 2, L3 * 14 * dens * tw).astype(int), .1, 1.0, np.radians(42), .25); L4 = np.clip(.45 * L3[p] * (1 - .4 * u) + .06, .07, .42) * q.uniform(.6, 1.3, len(u)); X4, _ = t.poly(P, D, L4, np.full(len(u), .0031), .0015, 4, .11, .035, lvl=4)
    return t, X3, X4
def shrub(seed, H=4.0, stems=9):
    t = Tree(seed); q = t.r; az = q.uniform(0, 6.28, stems); tilt = q.uniform(.12, .62, stems); D = np.c_[np.cos(az) * tilt, np.sin(az) * tilt, np.ones(stems)]; L = H * q.uniform(.55, 1.08, stems)
    X0, R0 = t.poly(np.c_[np.cos(az), np.sin(az), np.zeros(stems)] * q.uniform(.02, .28, stems)[:, None], D, L, .006 * L + .006, .004, 12, .06, .03, lvl=1)
    P, D, p, u, rr = t.kids(X0, R0, 13, .18, 1., np.radians(40), .2); L2 = (.34 * L[p] * (1 - .55 * u) + .15) * q.uniform(.5, 1.3, len(u)); X2, R2 = t.poly(P, D, L2, np.minimum(rr * .7, .006), .0024, 8, .08, .04, lvl=2)
    P, D, p, u, rr = t.kids(X2, R2, np.maximum(4, L2 * 9).astype(int), .08, 1., np.radians(42), .25); L3 = (.32 * L2[p] + .1) * q.uniform(.5, 1.3, len(u)); X3, R3 = t.poly(P, D, L3, np.full(len(u), .0034), .0017, 5, .1, .03, lvl=3)
    P, D, p, u, rr = t.kids(X3, R3, np.maximum(2, L3 * 11).astype(int), .1, 1., np.radians(42), .25); t.poly(P, D, np.clip(.4 * L3[p] + .04, .05, .3), np.full(len(u), .0024), .0012, 4, .1, .02, lvl=4); return t, X3, None
def spruce(seed, H=19, clear=.04, spread=3.1, dens=1.0, droop=1.0, r0=None, gaps=.10):
    t = Tree(seed); q = t.r; r0 = r0 or H * .0098; X0, R0 = t.poly(np.zeros((1, 3)) - [[0, 0, .3]], np.array([[0, 0, 1.]]), np.array([H]), np.array([r0]), .01, 30, .004, .2, lvl=0); R0[0, :2] *= [1.35, 1.1]
    wh = []; z = clear
    while z < .985: wh.append(z); z += (.030 - .014 * z) * 19 / H * q.uniform(.75, 1.25)
    U, A = [], []
    for w in wh:
        n = q.integers(5, 8); a0 = q.uniform(0, 6.28); U += list(w + q.normal(size=n) * .004); A += list(a0 + np.arange(n) * 6.283 / n + q.normal(size=n) * .16); m = q.integers(2, 5); U += list(w + q.uniform(.006, .024, m) * 19 / H); A += list(q.uniform(0, 6.28, m))
    U, A = np.clip(np.array(U), 0, .992), np.array(A); g = q.random(len(U)) > gaps * (1.6 - U); U, A = U[g], A[g]; k = X0.shape[1]; f = U * (k - 1); i = np.minimum(f.astype(int), k - 2); P = X0[0, i] + (f - i)[:, None] * (X0[0, i + 1] - X0[0, i]); v = (U - clear) / (1 - clear)
    prof = (1 - v) ** .78 * (.62 + .38 * np.clip(v / .16, 0, 1)); L = np.maximum(spread * prof * q.uniform(.72, 1.18, len(U)), .22); el = np.radians(np.interp(v, [0, .35, .75, 1], [-14, -2, 24, 58])) + q.normal(size=len(U)) * .08
    D = np.c_[np.cos(A) * np.cos(el), np.sin(A) * np.cos(el), np.sin(el)]; X1, R1 = t.poly(P, D, L, .0085 * L + .006, .004, 12, .022, .085 * droop * np.interp(v, [0, .6, 1], [1, .7, .1]), tz=(0, 0, -1.), lvl=1, curl=lambda u: 1.35 - 2.55 * u)
    # flat side sprays, hanging: alternate left/right in the branch plane
    def lr(o, par, n): return np.where(o % 2 == 0, 0.0, np.pi) + q.normal(size=n) * .32
    P, D, p, u, rr = t.kids(X1, R1, np.maximum(6, L * 17 * dens).astype(int), .10, 1.0, np.radians(56), .14, spread=lr); L2 = (.40 * L[p] * (1 - .72 * u) ** .8 * np.clip(u / .16, .35, 1) + .10) * q.uniform(.65, 1.2, len(u)); X2, R2 = t.poly(P, D, L2, np.full(len(u), .0105), .0075, 6, .05, .16 * droop * np.interp(v[p], [0, .7, 1], [1, .6, .1]), tz=(0, 0, -1.), lvl=2)
    P, D, p, u, rr = t.kids(X2, R2, np.maximum(2, L2 * 19 * dens).astype(int), .1, 1.0, np.radians(48), .22, spread=lr); L3 = np.clip(.38 * L2[p] * (1 - .5 * u) + .045, .05, .26) * q.uniform(.7, 1.25, len(u)); t.poly(P, D, L3, np.full(len(u), .0100), .0058, 4, .05, .10 * droop, tz=(0, 0, -1.), lvl=3); return t
# ---------------------------------------------------------------- materials
def nodes(m): m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); return nt, nt.nodes.new, nt.links.new
def attr(nt, n, name): a = n("ShaderNodeAttribute"); a.attribute_name = name; return a
def mat_bark(name, base, twig, moss, rough=.75):
    m = bpy.data.materials.new(name); nt, n, l = nodes(m); out = n("ShaderNodeOutputMaterial"); b = n("ShaderNodeBsdfPrincipled"); l(b.outputs[0], out.inputs[0]); lv = attr(nt, n, "lvl"); rd = attr(nt, n, "rnd"); oi = n("ShaderNodeObjectInfo"); tc = n("ShaderNodeTexCoord")
    nz = n("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 3.2; nz.inputs["Detail"].default_value = 6; l(tc.outputs["Object"], nz.inputs["Vector"]); mr = n("ShaderNodeMapRange"); mr.inputs[1].default_value = .8; mr.inputs[2].default_value = 3.2; l(lv.outputs["Fac"], mr.inputs[0])
    c1 = n("ShaderNodeMix"); c1.data_type = "RGBA"; c1.inputs[6].default_value = (*base, 1); c1.inputs[7].default_value = (*twig, 1); l(mr.outputs[0], c1.inputs[0])
    vr = n("ShaderNodeMapRange"); vr.inputs[1].default_value = .3; vr.inputs[2].default_value = .7; vr.inputs[3].default_value = .62; vr.inputs[4].default_value = 1.25; l(nz.outputs["Fac"], vr.inputs[0]); ob = n("ShaderNodeMapRange"); ob.inputs[3].default_value = .58; ob.inputs[4].default_value = 1.55; l(inst_rand(nt, n, l), ob.inputs[0]); mu = n("ShaderNodeMath"); mu.operation = "MULTIPLY"; l(vr.outputs[0], mu.inputs[0]); l(ob.outputs[0], mu.inputs[1])
    hs = n("ShaderNodeHueSaturation"); l(c1.outputs[2], hs.inputs["Color"]); l(mu.outputs[0], hs.inputs["Value"])
    ms = n("ShaderNodeMix"); ms.data_type = "RGBA"; ms.inputs[7].default_value = (*moss, 1); l(hs.outputs[0], ms.inputs[6]); n2 = n("ShaderNodeTexNoise"); n2.inputs["Scale"].default_value = .55; l(tc.outputs["Object"], n2.inputs["Vector"]); m2 = n("ShaderNodeMapRange"); m2.inputs[1].default_value = .5; m2.inputs[2].default_value = .66; m2.inputs[4].default_value = .6; l(n2.outputs["Fac"], m2.inputs[0]); im = n("ShaderNodeMapRange"); im.inputs[1].default_value = .6; im.inputs[2].default_value = 1.6; im.inputs[3].default_value = 1; im.inputs[4].default_value = 0; l(lv.outputs["Fac"], im.inputs[0]); m3 = n("ShaderNodeMath"); m3.operation = "MULTIPLY"; l(m2.outputs[0], m3.inputs[0]); l(im.outputs[0], m3.inputs[1]); l(m3.outputs[0], ms.inputs[0])
    l(ms.outputs[2], b.inputs["Base Color"]); b.inputs["Roughness"].default_value = rough; b.inputs["Specular IOR Level"].default_value = .35; return m
def mat_needles():
    m = bpy.data.materials.new("W_spruce"); nt, n, l = nodes(m); out = n("ShaderNodeOutputMaterial"); lv = attr(nt, n, "lvl"); rd = attr(nt, n, "rnd"); oi = n("ShaderNodeObjectInfo"); ci = n("ShaderNodeHairInfo")
    r = n("ShaderNodeValToRGB"); e = r.color_ramp.elements; e[0].position = 0; e[0].color = (.0245, .0310, .0078, 1); e[1].position = 1; e[1].color = (.136, .150, .0310, 1); q = r.color_ramp.elements.new(.55); q.color = (.063, .077, .0165, 1); q = r.color_ramp.elements.new(.93); q.color = (.152, .152, .0410, 1)
    a = n("ShaderNodeMath"); a.operation = "MULTIPLY_ADD"; a.inputs[1].default_value = .55; l(rd.outputs["Fac"], a.inputs[0]); b2 = n("ShaderNodeMath"); b2.operation = "MULTIPLY"; b2.inputs[1].default_value = .45; l(ci.outputs["Intercept"], b2.inputs[0]); l(b2.outputs[0], a.inputs[2]); l(a.outputs[0], r.inputs[0])
    h = n("ShaderNodeHueSaturation"); l(r.outputs[0], h.inputs["Color"]); v = n("ShaderNodeMapRange"); v.inputs[3].default_value = .68; v.inputs[4].default_value = 1.3; l(oi.outputs["Random"], v.inputs[0]); l(v.outputs[0], h.inputs["Value"]); hu = n("ShaderNodeMapRange"); hu.inputs[3].default_value = .485; hu.inputs[4].default_value = .515; l(oi.outputs["Random"], hu.inputs[0]); l(hu.outputs[0], h.inputs["Hue"])
    bk = n("ShaderNodeMix"); bk.data_type = "RGBA"; bk.inputs[6].default_value = (.055, .038, .028, 1); mr = n("ShaderNodeMapRange"); mr.inputs[1].default_value = 1.05; mr.inputs[2].default_value = 1.6; l(lv.outputs["Fac"], mr.inputs[0]); l(mr.outputs[0], bk.inputs[0]); l(h.outputs[0], bk.inputs[7])
    p = n("ShaderNodeBsdfPrincipled"); l(bk.outputs[2], p.inputs["Base Color"]); p.inputs["Roughness"].default_value = .66; p.inputs["Specular IOR Level"].default_value = .22; tr = n("ShaderNodeBsdfTranslucent"); l(bk.outputs[2], tr.inputs[0]); mx = n("ShaderNodeMixShader"); mx.inputs[0].default_value = .16; l(p.outputs[0], mx.inputs[1]); l(tr.outputs[0], mx.inputs[2]); l(mx.outputs[0], out.inputs[0]); return m
def mat_leaf():
    m = bpy.data.materials.new("W_deadleaf"); nt, n, l = nodes(m); out = n("ShaderNodeOutputMaterial"); a = attr(nt, n, "rnd"); r = n("ShaderNodeValToRGB"); e = r.color_ramp.elements; e[0].color = (.085, .036, .014, 1); e[1].color = (.30, .155, .062, 1); q = r.color_ramp.elements.new(.45); q.color = (.17, .072, .026, 1); q = r.color_ramp.elements.new(.8); q.color = (.23, .125, .06, 1); l(a.outputs["Fac"], r.inputs[0])
    p = n("ShaderNodeBsdfPrincipled"); p.inputs["Roughness"].default_value = .55; l(r.outputs[0], p.inputs["Base Color"]); t = n("ShaderNodeBsdfTranslucent"); l(r.outputs[0], t.inputs[0]); mx = n("ShaderNodeMixShader"); mx.inputs[0].default_value = .35; l(p.outputs[0], mx.inputs[1]); l(t.outputs[0], mx.inputs[2]); l(mx.outputs[0], out.inputs[0]); return m
def leaves(name, X, frac, seed, size=.045, mat=None):
    q = np.random.default_rng(seed); P = X.reshape(-1, 3); P = P[q.random(len(P)) < frac]; n = len(P); a = unit(q.normal(size=(n, 3)) * [1, 1, .55] - [0, 0, .75]); b = unit(np.cross(a, q.normal(size=(n, 3)))); c = np.cross(a, b); L = size * q.uniform(.7, 1.35, n)[:, None]; w = .30 * L
    V = np.stack([P, P + a * L * .5 + b * w + c * L * .10, P + a * L, P + a * L * .5 - b * w + c * L * .10], 1).reshape(-1, 3); me = bpy.data.meshes.new(name); me.vertices.add(4 * n); me.vertices.foreach_set("co", V.astype(np.float32).ravel()); me.loops.add(6 * n); i = np.arange(n)[:, None] * 4; me.loops.foreach_set("vertex_index", (i + np.array([[0, 1, 2, 0, 2, 3]])).ravel()); me.polygons.add(2 * n); me.polygons.foreach_set("loop_start", np.arange(2 * n) * 3); me.update(calc_edges=True)
    at = me.attributes.new("rnd", "FLOAT", "FACE"); at.data.foreach_set("value", np.repeat(q.random(n), 2).astype(np.float32)); me.materials.append(mat); print(name, "leaves", n); return bpy.data.objects.new(name, me)
def vnoise(x, y, z, seed):           # cheap 3-D value noise, numpy only
    r = np.random.default_rng(seed).random((32, 32, 32)); i = [np.floor(v).astype(int) for v in (x, y, z)]; f = [v - k for v, k in zip((x, y, z), i)]; f = [t * t * (3 - 2 * t) for t in f]; o = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1): o = o + r[(i[0] + a) % 32, (i[1] + b) % 32, (i[2] + c) % 32] * (f[0] if a else 1 - f[0]) * (f[1] if b else 1 - f[1]) * (f[2] if c else 1 - f[2])
    return o
def trunk(name, X0, R0, seed, mat, zmax=11., seg=40, flare=1.):
    """real mesh for the lower bole: root flare with buttresses, lumps, branch scars; hides the smooth hair strand inside"""
    q = np.random.default_rng(seed); P, R_ = X0[0], R0[0]; z = np.concatenate([np.linspace(-.35, 1.3, 30), np.linspace(1.4, min(zmax, P[-1, 2] - .5), 58)]); cx, cy = np.interp(z, P[:, 2], P[:, 0]), np.interp(z, P[:, 2], P[:, 1]); r = np.interp(z, P[3:, 2], R_[3:]) * 1.045 + .004; az = np.arange(seg) * 2 * np.pi / seg; Z, A = np.meshgrid(z, az, indexing="ij"); zz = np.maximum(Z, 0); ph = q.uniform(0, 6.28, 4); n = q.integers(4, 7)
    k = 1 + flare * (.46 * np.exp(-zz / .24) + .15 * np.exp(-zz / 1.0)) + flare * np.exp(-zz / .42) * (.20 * np.sin(n * A + ph[0]) + .11 * np.sin((n + 2) * A + ph[1])) + .022 * np.sin(2 * A + ph[2] + Z * .35) + .030 * (vnoise(np.cos(A) * 1.6 + 9, np.sin(A) * 1.6 + 9, Z * .9 + 3, seed) - .5) + .016 * (vnoise(np.cos(A) * 5 + 9, np.sin(A) * 5 + 9, Z * 3.1 + 3, seed + 1) - .5)
    for _ in range(9): z0, a0 = q.uniform(1.2, zmax), q.uniform(0, 6.28); w = q.uniform(.05, .10); da = np.angle(np.exp(1j * (A - a0))) * .3; e = np.hypot(Z - z0, da) / w; k += .11 * np.exp(-e ** 2 * 1.2) - .13 * np.exp(-e ** 2 * 6)
    rr = r[:, None] * k; V = np.stack([cx[:, None] + rr * np.cos(A), cy[:, None] + rr * np.sin(A), Z], -1).reshape(-1, 3); m = len(z); i, j = np.meshgrid(np.arange(m - 1), np.arange(seg), indexing="ij"); a_, b_ = (i * seg + j).ravel(), (i * seg + (j + 1) % seg).ravel(); F = np.c_[a_, b_, b_ + seg, a_ + seg]; return tmesh(name, V, F, mat)
def tmesh(name, V, F, mat, smooth=True, rnd=None):
    me = bpy.data.meshes.new(name); n, k = F.shape; me.vertices.add(len(V)); me.vertices.foreach_set("co", np.asarray(V, np.float32).ravel()); me.loops.add(n * k); me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel()); me.polygons.add(n); me.polygons.foreach_set("loop_start", np.arange(n, dtype=np.int32) * k); me.update(calc_edges=True); me.polygons.foreach_set("use_smooth", np.full(n, smooth))
    if rnd is not None: at = me.attributes.new("rnd", "FLOAT", "FACE"); at.data.foreach_set("value", np.asarray(rnd, np.float32))
    me.materials.append(mat); return bpy.data.objects.new(name, me)
def inst_rand(nt, n, l):      # one random number per tree, shared by its strands, trunk and leaves (ObjectInfo differs between them)
    a = n("ShaderNodeAttribute"); a.attribute_type = "INSTANCER"; a.attribute_name = "rot"; s = n("ShaderNodeSeparateXYZ"); l(a.outputs["Vector"], s.inputs[0]); m = n("ShaderNodeMath"); m.operation = "MULTIPLY"; l(s.outputs[2], m.inputs[0]); m.inputs[1].default_value = 1 / 6.2832; f = n("ShaderNodeMath"); f.operation = "FRACT"; l(m.outputs[0], f.inputs[0]); return f.outputs[0]
class M:
    def __init__(s, name): s.m = bpy.data.materials.new(name); s.nt, s.n, s.l = nodes(s.m); s.out = s.n("ShaderNodeOutputMaterial")
    def set(s, d, i, v): s.l(v, d.inputs[i]) if hasattr(v, "node") else setattr(d.inputs[i], "default_value", v)
    def noise(s, vec, sc, det=5, ro=.55): d = s.n("ShaderNodeTexNoise"); s.l(vec, d.inputs["Vector"]); d.inputs["Scale"].default_value = sc; d.inputs["Detail"].default_value = det; d.inputs["Roughness"].default_value = ro; return d.outputs["Fac"]
    def map(s, vec, k): d = s.n("ShaderNodeMapping"); s.l(vec, d.inputs[0]); d.inputs["Scale"].default_value = k; return d.outputs[0]
    def rng(s, v, a, b, c=0., e=1.): d = s.n("ShaderNodeMapRange"); [s.set(d, i, w) for i, w in enumerate((v, a, b, c, e))]; return d.outputs[0]
    def math(s, op, a, b=0.): d = s.n("ShaderNodeMath"); d.operation = op; s.set(d, 0, a); s.set(d, 1, b); return d.outputs[0]
    def mix(s, f, a, b, mode="MIX"): d = s.n("ShaderNodeMix"); d.data_type = "RGBA"; d.blend_type = mode; s.set(d, 0, f); [s.set(d, i, v if hasattr(v, "node") else (*v, 1)) for i, v in ((6, a), (7, b))]; return d.outputs[2]
def mat_trunk(name, base, dark, kind="beech", top=(.110, .098, .075), zf=(4.5, 9.8), mk=1.):
    """bark for trunks seen from a few metres: grain, lichen, algae on the weather side, moss at the foot, water streaks"""
    k = M(name); tc = k.n("ShaderNodeTexCoord").outputs["Object"]; ge = k.n("ShaderNodeNewGeometry"); sp = k.n("ShaderNodeSeparateXYZ"); k.l(tc, sp.inputs[0]); z = sp.outputs[2]; oi = inst_rand(k.nt, k.n, k.l); hi = k.rng(z, *zf)
    big, mid = k.noise(tc, 1.3, 5), k.noise(tc, 7., 6, .65)
    if kind == "beech": gr = k.noise(k.map(tc, (5., 5., 70.)), 1., 4); fis = k.noise(k.map(tc, (22., 22., 3.2)), 1., 5, .6)
    else: gr = k.noise(k.map(tc, (30., 30., 9.)), 1., 5, .7); fis = k.noise(k.map(tc, (26., 26., 5.)), 1., 6, .7)
    c = k.mix(k.rng(big, .32, .68), base, dark); c = k.mix(1., c, k.rng(mid, .28, .72, .66, 1.36), "MULTIPLY"); c = k.mix(1., c, k.rng(gr, .35, .65, .84, 1.12), "MULTIPLY"); c = k.mix(k.rng(fis, .60, .72, 0., .55), c, tuple(v * .35 for v in dark)); c = k.mix(hi, c, top); c = k.mix(1., c, k.rng(oi, 0, 1, .58, 1.55), "MULTIPLY"); lo_ = k.math("SUBTRACT", 1., hi)
    li = k.rng(k.noise(tc, 11., 3, .45), .60, .66); li = k.math("MULTIPLY", li, k.rng(k.noise(tc, 1.9, 2), .46, .60)); c = k.mix(k.math("MULTIPLY", k.math("MULTIPLY", li, .8), lo_), c, (.30, .325, .245))
    dt = k.n("ShaderNodeVectorMath"); dt.operation = "DOT_PRODUCT"; k.l(ge.outputs["Normal"], dt.inputs[0]); dt.inputs[1].default_value = (-.75, .55, .25); wet = k.rng(k.math("ADD", dt.outputs["Value"], k.math("MULTIPLY", k.math("SUBTRACT", mid, .5), 1.1)), .15, .85); c = k.mix(k.math("MULTIPLY", k.math("MULTIPLY", wet, .66), lo_), c, k.mix(mid, (.045 * mk, .062 * mk, .016 * mk), (.110 * mk, .130 * mk, .034 * mk)))
    st = k.rng(k.noise(k.map(tc, (9., 9., .55)), 1., 4), .58, .70); c = k.mix(k.math("MULTIPLY", st, .5), c, (.020, .018, .014)); ms = k.rng(k.math("ADD", z, k.math("MULTIPLY", k.math("SUBTRACT", big, .5), 1.7)), .85, .02); c = k.mix(k.math("MULTIPLY", ms, k.rng(mid, .36, .56)), c, k.mix(mid, (.055 * mk, .078 * mk, .012 * mk), (.150 * mk, .175 * mk, .030 * mk)))
    h = k.math("ADD", k.math("MULTIPLY", gr, .35), k.math("ADD", k.math("MULTIPLY", mid, .8), k.math("MULTIPLY", k.rng(fis, .72, .55), .9 if kind != "beech" else .35))); bp = k.n("ShaderNodeBump"); bp.inputs["Strength"].default_value = .8; bp.inputs["Distance"].default_value = .010 if kind == "beech" else .022; k.l(h, bp.inputs["Height"]); b = k.n("ShaderNodeBsdfPrincipled"); k.l(c, b.inputs["Base Color"]); b.inputs["Roughness"].default_value = .82; b.inputs["Specular IOR Level"].default_value = .3; k.l(bp.outputs[0], b.inputs["Normal"]); k.l(b.outputs[0], k.out.inputs[0]); return k.m
def mat_foliage(name, ramp, rough=.5, trans=.35, spec=.4, val=(.75, 1.25)):
    k = M(name); r = k.n("ShaderNodeValToRGB"); e = r.color_ramp.elements; e[0].color = (*ramp[0], 1); e[1].color = (*ramp[-1], 1)
    for i, c in enumerate(ramp[1:-1]): x = e.new((i + 1) / (len(ramp) - 1)); x.color = (*c, 1)
    a = k.n("ShaderNodeAttribute"); a.attribute_name = "rnd"; k.l(a.outputs["Fac"], r.inputs[0]); oi = k.n("ShaderNodeObjectInfo").outputs["Random"]; base = r.outputs[0]
    if name == "W_copperleaf": f2 = k.math("FRACT", k.math("MULTIPLY", oi, 7.31)); base = k.mix(k.rng(f2, .48, .52), base, k.mix(a.outputs["Fac"], (.300, .170, .030), (.500, .360, .080))); base = k.mix(k.rng(f2, .76, .80), base, k.mix(a.outputs["Fac"], (.115, .125, .024), (.270, .250, .050)))      # copper, then gold, then still half green
    c = k.mix(1., base, k.rng(oi, 0, 1, *val), "MULTIPLY"); p = k.n("ShaderNodeBsdfPrincipled"); k.l(c, p.inputs["Base Color"]); p.inputs["Roughness"].default_value = rough; p.inputs["Specular IOR Level"].default_value = spec; t = k.n("ShaderNodeBsdfTranslucent"); k.l(c, t.inputs[0]); m = k.n("ShaderNodeMixShader"); m.inputs[0].default_value = trans; k.l(p.outputs[0], m.inputs[1]); k.l(t.outputs[0], m.inputs[2]); k.l(m.outputs[0], k.out.inputs[0]); return k.m
def hang(name, X3, X4, n, seed, mat, z0=0., z1=99., low=1.6, size=.062):
    """marcescent leaves: denser low and inside the crown"""
    q = np.random.default_rng(seed); P = np.concatenate([X3[:, 2:].reshape(-1, 3), X4[:, 1:].reshape(-1, 3)]); P = P[(P[:, 2] > z0) & (P[:, 2] < z1)]; u = (P[:, 2] - P[:, 2].min()) / max(np.ptp(P[:, 2]), 1e-3); cl = vnoise(P[:, 0] * .55 + 40, P[:, 1] * .55 + 40, P[:, 2] * .55, seed); w = np.exp(-low * 2 * u) * np.clip((cl - .34) * 3.2, .03, 1); P = P[q.choice(len(P), min(n, len(P)), replace=False, p=w / w.sum())]; return leaves(name, P, 1.1, seed, size, mat)
def ivy(name, H, X0, R0, n, seed, mat):      # climbs the axis of one particular trunk
    q = np.random.default_rng(seed); u = q.random(n) ** 1.45; z = H * u; r = np.interp(z, X0[0, 3:, 2], R0[0, 3:]) * 1.05; cx, cy = np.interp(z, X0[0, :, 2], X0[0, :, 0]), np.interp(z, X0[0, :, 2], X0[0, :, 1]); a = q.uniform(0, 6.283, n); a = a + .9 * np.sin(z * 1.1 + seed); rr = r * (1 + .5 * np.exp(-z / .3)) + q.uniform(.01, .13, n) * (1 - .55 * u); P = np.c_[cx + rr * np.cos(a), cy + rr * np.sin(a), z]; N_ = unit(np.c_[np.cos(a), np.sin(a), np.full(n, .55)] + q.normal(size=(n, 3)) * .38); t = unit(np.cross(N_, q.normal(size=(n, 3)))); b = np.cross(N_, t); L = q.uniform(.045, .095, n)[:, None]; V = np.stack([P - t * L * .5, P + b * L * .52, P + t * L * .62, P - b * L * .52], 1).reshape(-1, 3); i = np.arange(n)[:, None] * 4; return tmesh(name, V, (i + np.array([[0, 1, 2, 3]])), mat, False, q.random(n))
def stump(name, r, h, seed, mat):
    q = np.random.default_rng(seed); s = 28; a = np.arange(s) * 2 * np.pi / s; lob = 1 + .10 * np.sin(5 * a + q.uniform(0, 6)) + .05 * np.sin(3 * a); rows = [(-.2, 1.75), (.02, 1.42), (.10, 1.18), (.22, 1.04), (h - .012, .98), (h, .95)]; V = [np.c_[r * k * lob * np.cos(a), r * k * lob * np.sin(a), np.full(s, z) + (.03 * np.cos(a) if i > 3 else 0)] for i, (z, k) in enumerate(rows)]; V.append(np.array([[0, 0, h]])); V = np.concatenate(V); F = [(i * s + j, i * s + (j + 1) % s, (i + 1) * s + (j + 1) % s, (i + 1) * s + j) for i in range(len(rows) - 1) for j in range(s)]; c = len(V) - 1; b = (len(rows) - 1) * s; F += [(b + j, b + (j + 1) % s, c, c) for j in range(s)]; return tmesh(name, V, np.array(F), mat)
def mat_stump():
    k = M("W_stump"); tc = k.n("ShaderNodeTexCoord").outputs["Object"]; ge = k.n("ShaderNodeNewGeometry"); sp = k.n("ShaderNodeSeparateXYZ"); k.l(ge.outputs["Normal"], sp.inputs[0]); nz = k.noise(tc, 9., 6, .6); wv = k.n("ShaderNodeTexWave"); wv.wave_type = "RINGS"; wv.rings_direction = "Z"; wv.inputs["Scale"].default_value = 9.; wv.inputs["Distortion"].default_value = 2.; k.l(tc, wv.inputs["Vector"]); top = k.mix(wv.outputs["Fac"], (.30, .20, .105), (.19, .115, .058)); top = k.mix(k.rng(nz, .42, .66), top, (.085, .075, .055)); bark = k.mix(nz, (.045, .032, .024), (.105, .080, .058)); bark = k.mix(k.rng(k.noise(tc, 3.5, 4), .48, .60), bark, (.070, .095, .018)); c = k.mix(k.rng(sp.outputs[2], .75, .95), bark, top); b = k.n("ShaderNodeBsdfPrincipled"); k.l(c, b.inputs["Base Color"]); b.inputs["Roughness"].default_value = .85; bp = k.n("ShaderNodeBump"); bp.inputs["Distance"].default_value = .02; k.l(nz, bp.inputs["Height"]); k.l(bp.outputs[0], b.inputs["Normal"]); k.l(b.outputs[0], k.out.inputs[0]); return k.m
def limb(seed, L=5.5):
    """a single branch reaching over the rail: +X is outward"""
    t = Tree(seed); q = t.r; X0, R0 = t.poly(np.zeros((1, 3)), np.array([[1., 0, .22]]), np.array([L]), np.array([.045]), .006, 18, .035, -.018, lvl=1); P, D, p, u, rr = t.kids(X0, R0, 15, .14, 1., np.radians(48), .16); L2 = L * .42 * (1 - .55 * u) * q.uniform(.6, 1.2, len(u)); X2, R2 = t.poly(P, D, L2, np.minimum(rr * .6, .016), .0032, 10, .06, .02, lvl=2); P, D, p, u, rr = t.kids(X2, R2, np.maximum(4, L2 * 9).astype(int), .1, 1., np.radians(44), .2); L3 = (.36 * L2[p] * (1 - .4 * u) + .12) * q.uniform(.6, 1.3, len(u)); X3, R3 = t.poly(P, D, L3, np.minimum(rr * .7, .006), .0022, 6, .09, .02, lvl=3); P, D, p, u, rr = t.kids(X3, R3, np.maximum(3, L3 * 13).astype(int), .1, 1., np.radians(42), .25); X4, _ = t.poly(P, D, np.clip(.45 * L3[p] + .05, .06, .35), np.full(len(u), .0030), .0015, 4, .11, .02, lvl=4); return t, X3, X4
if __name__ == "__main__":
    bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
    beechM = mat_bark("W_beech", (.116, .104, .080), (.100, .070, .048), (.074, .086, .026)); shrubM = mat_bark("W_shrubbark", (.112, .086, .058), (.118, .078, .052), (.074, .082, .030)); NM = mat_needles(); TB = mat_trunk("W_trunk_beech", (.158, .144, .114), (.086, .076, .056)); TS = mat_trunk("W_trunk_spruce", (.120, .074, .048), (.062, .042, .031), "spruce", (.055, .038, .028), (5., 9.6))
    LM = mat_foliage("W_copperleaf", [(.100, .036, .012), (.215, .078, .022), (.330, .135, .036), (.420, .205, .058), (.330, .235, .070)], .52, .42); IV = mat_foliage("W_ivyleaf", [(.018, .036, .010), (.032, .060, .014), (.060, .098, .024), (.090, .080, .026)], .30, .12, .55)
    def col(n): c = bpy.data.collections.new(n); sc.collection.children.link(c); return c
    def put(c, idx, *obs):       # one sub-collection per variant so instancing keeps curves + leaves together
        k = bpy.data.collections.new(f"{c.name}_{idx:02d}"); c.children.link(k)
        for o in obs: k.objects.link(o)
    def tree(C, i, nm, seed, nl, zmax=11., ts=TB, low=1.6, bark=beechM, **kw):
        t, X3, X4 = beech(seed, **kw); X0, R0 = t.pts[0], t.rad[0]; o = [t.curves(f"{nm}_{i}", [bark]), trunk(f"{nm}_trunk_{i}", X0, R0, seed, ts, min(zmax, 10.5))]
        if nl: o.append(hang(f"{nm}_leaves_{i}", X3, X4, nl, seed, LM, low=low))
        put(C, i, *o); return X0, R0
    C = col("LIB_BEECH_TALL")
    for i, (H, cl, sp, fk) in enumerate(((31, .34, 5.4, .55), (33, .40, 5.0, .60), (29, .28, 5.8, .50))): tree(C, i, "beech_tall", 100 + i, 0, H=H, clear=cl, spread=sp, dens=.74, fork=fk, leaders=4 + i % 2)
    POLE = []; C = col("LIB_BEECH_POLE")          # clean boles of a thinned stand: light strobes between the trunks
    for i, (H, cl, sp, fk) in enumerate(((31, .52, 3.7, .66), (28, .47, 3.9, .62), (33, .56, 3.5, .70), (26, .44, 3.6, .60))): POLE.append(tree(C, i, "beech_pole", 270 + i, (0, 2600, 0, 1800)[i], zmax=14., H=H, clear=cl, spread=sp, dens=.66, fork=fk, leaders=3 + i % 2, lo_ang=62, lean=(.02 * (i - 1.5), .015)))
    C = col("LIB_BEECH_EDGE")
    for i, (H, cl, sp, fk) in enumerate(((21, .10, 4.9, .44), (18, .07, 4.4, .40), (23, .14, 5.1, .48), (15.5, .05, 3.9, .38))): tree(C, i, "beech_edge", 200 + i, (9000, 21000, 0, 14000)[i], H=H, clear=cl, spread=sp, dens=.86, lean=(.05 * (i - 1), .04), lo_ang=78, fork=fk, leaders=3 + i % 3)
    C = col("LIB_BEECH_WALL")          # tall trees standing at the forest edge: branches almost to the ground on the light side
    for i, (H, cl, sp, fk) in enumerate(((28, .27, 6.0, .46), (25, .12, 5.8, .40), (30, .36, 6.2, .50), (22, .18, 5.2, .42))): tree(C, i, "beech_wall", 250 + i, (7000, 26000, 0, 16000)[i], low=2.1, H=H, clear=cl, spread=sp, dens=.80, lean=(.03 * (i - 1), -.03), lo_ang=80, fork=fk, leaders=4 + i % 2)
    C = col("LIB_YOUNG")
    for i, (H, cl, sp) in enumerate(((11, .08, 2.1), (9, .06, 1.9), (13, .12, 2.3), (7, .04, 1.7))):
        t, X3, X4 = beech(300 + i, H, cl, sp, 1.2, r0=H * .0060, lo_ang=62, fork=.58, leaders=2); o = [t.curves(f"young_{i}", [beechM])]
        if (0, 7500, 3500, 9000)[i]: o.append(hang(f"young_leaves_{i}", X3, X4, (0, 7500, 3500, 9000)[i], 300 + i, LM, low=.7))
        put(C, i, *o)
    openM = mat_bark("W_openbark", (.142, .128, .102), (.090, .064, .045), (.076, .086, .028)); TW = mat_trunk("W_trunk_birch", (.330, .320, .292), (.130, .120, .104), "beech", (.210, .200, .180), (5., 10.)); hz = lambda n: print(n, "heights", [round(float(max((np.asarray([v.position for v in o.data.points])[:, 2].max()) for o in k.objects if o.type == "CURVES")), 1) for k in bpy.data.collections[n].children])
    C = col("LIB_OPEN")                # open-grown trees with readable stems and limbs, for the stand beside the sky gap of the last corner
    for i, (H, cl, sp, fk, ld, nl, ts) in enumerate(((24, .30, 4.8, .52, 4, 2600, TB), (21, .24, 4.6, .46, 3, 6500, TB), (26, .36, 5.0, .56, 4, 0, TB), (19, .34, 3.2, .62, 2, 2200, TW))): tree(C, i, "open", 900 + i, nl, ts=ts, bark=openM, H=H, clear=cl, spread=sp, dens=.60, fork=fk, leaders=ld, lo_ang=64, r0=H * .0136, thick=1.6, tw=.55)
    hz("LIB_OPEN"); C = col("LIB_YOUNG_OPEN")
    for i, (H, cl, sp, nl, ts) in enumerate(((12, .36, 2.7, 1500, TB), (10, .30, 2.5, 2600, TB), (14, .42, 2.9, 0, TB), (9, .24, 2.3, 3200, TB), (13, .44, 2.1, 1300, TW))): tree(C, i, "young_open", 920 + i, nl, zmax=H * .55, ts=ts, bark=openM, low=.9, H=H, clear=cl, spread=sp, dens=.72, fork=.52, leaders=2 + i % 2, lo_ang=56, r0=H * .0116, lean=(.03 * (i - 2), .02), thick=1.5, tw=.55)
    hz("LIB_YOUNG_OPEN")
    C = col("LIB_SHRUB")
    for i, (H, st) in enumerate(((4.2, 11), (3.2, 9), (5.2, 13), (2.3, 10))): put(C, i, shrub(400 + i, H, st)[0].curves(f"shrub_{i}", [shrubM]))
    C = col("LIB_SPRUCE")
    for i, (H, sp, dr, cl) in enumerate(((19, 3.0, 1.0, .03), (18, 2.8, .8, .05), (20, 3.2, 1.15, .02), (17, 2.7, .9, .10))): put(C, i, spruce(500 + i, H, cl, sp, .82, dr).curves(f"spruce_{i}", [NM]))
    C = col("LIB_SPRUCE_EDGE")         # plantation edge: green to the ground, broad
    for i, (H, sp, dr, cl) in enumerate(((18, 3.9, 1.05, .01), (17, 3.6, .95, .012), (19, 4.1, 1.15, .01))): put(C, i, spruce(550 + i, H, cl, sp, .94, dr, gaps=.05).curves(f"spruce_edge_{i}", [NM]))
    broomM = mat_bark("W_broom", (.046, .054, .018), (.052, .070, .016), (.058, .062, .020), .6); C = col("LIB_BROOM")      # Cytisus scoparius: green-stemmed all winter, typical of Eifel banks
    for i, (H, st) in enumerate(((1.75, 34), (1.35, 26), (2.05, 40))): put(C, i, shrub(700 + i, H, st)[0].curves(f"broom_{i}", [broomM]))
    C = col("LIB_CONIF_TALL")
    for i, (H, sp, dr, cl) in enumerate(((33, 3.9, 1.1, .34), (35, 4.2, 1.0, .42), (30, 3.7, 1.2, .26))): t = spruce(600 + i, H, cl, sp, .64, dr, gaps=.22); put(C, i, t.curves(f"conif_tall_{i}", [NM]), trunk(f"conif_trunk_{i}", t.pts[0], t.rad[0], 600 + i, TS, 12., 28, .6))
    gold = bpy.data.materials["W_spruce"].copy(); gold.name = "W_larch"; e = next(n for n in gold.node_tree.nodes if n.type == "VALTORGB").color_ramp.elements
    for x, c in zip(e, ((.120, .060, .014), (.300, .165, .030), (.460, .285, .052), (.520, .350, .085))): x.color = (*c, 1)
    C = col("LIB_LARCH")               # larches turn gold in late autumn
    for i, (H, sp, dr, cl) in enumerate(((27, 3.6, .7, .20), (23, 3.3, .6, .14), (30, 3.8, .8, .30))): t = spruce(620 + i, H, cl, sp, .52, dr, gaps=.20); put(C, i, t.curves(f"larch_{i}", [gold]), trunk(f"larch_trunk_{i}", t.pts[0], t.rad[0], 620 + i, TS, 10., 28, .6))
    C = col("LIB_IVY"); [put(C, i, ivy(f"ivy_{i}", H, *POLE[i], n, 800 + i, IV)) for i, (H, n) in enumerate(((7.5, 7000), (4.2, 4400), (10., 9000), (5.6, 5600)))]
    SM = mat_stump(); C = col("LIB_STUMP"); [put(C, i, stump(f"stump_{i}", r, h, 820 + i, SM)) for i, (r, h) in enumerate(((.17, .30), (.24, .38), (.13, .22), (.20, .62)))]
    C = col("LIB_LIMB")
    for i, L in enumerate((5.2, 6.4, 4.4)): t, X3, X4 = limb(840 + i, L); o = [t.curves(f"limb_{i}", [beechM])]; n = (900, 0, 1500)[i]; o += [hang(f"limb_leaves_{i}", X3, X4, n, 840 + i, LM, -99, 99, 0.)] if n else []; put(C, i, *o)
    # ---- the hillside behind the last corner and the dark boles beside the plunge
    DT = mat_trunk("W_trunk_slope", (.066, .064, .058), (.029, .027, .025), "beech", (.044, .041, .036), mk=.42); DO = mat_trunk("W_trunk_slope_oak", (.066, .060, .051), (.027, .024, .020), "oak", (.042, .038, .032), mk=.42); DG = mat_trunk("W_trunk_midgrey", (.330, .318, .282), (.170, .160, .138), "beech", (.230, .218, .190), mk=.8); darkM = mat_bark("W_slopebark", (.078, .072, .061), (.052, .041, .032), (.052, .058, .022)); LD = mat_foliage("W_dullleaf", [(.050, .026, .013), (.105, .055, .024), (.165, .094, .038), (.205, .135, .060)], .55, .40)
    PT = mat_trunk("W_trunk_pine", (.105, .064, .042), (.050, .035, .026), "spruce", (.135, .070, .036)); DP = mat_trunk("W_trunk_dark", (.060, .054, .043), (.026, .023, .018), "beech", (.040, .036, .029)); DS = mat_trunk("W_trunk_dark_spruce", (.056, .038, .027), (.028, .020, .015), "spruce", (.034, .025, .019))
    C = col("LIB_SLOPE")
    for i, (H, cl, sp, fk, ld, nl, ts, ln, dn, tw_) in enumerate(((27, .30, 4.8, .52, 4, 900, DT, (.03, .02), .78, .80), (23, .18, 4.6, .42, 3, 3200, DO, (-.10, .04), .80, .80), (29, .38, 4.9, .58, 4, 0, DT, (.02, -.03), .74, .80), (19, .22, 3.6, .46, 2, 1800, DO, (.22, .08), .82, .85), (25, .26, 5.4, .40, 5, 700, DO, (-.04, -.06), .80, .75), (16, .14, 3.4, .44, 3, 2600, DT, (.12, -.15), .86, .85), (21, .42, 3.2, .62, 2, 0, DT, (-.24, -.05), .72, .80))): tree(C, i, "slope", 960 + i, nl, ts=ts, bark=darkM, H=H, clear=cl, spread=sp, dens=dn, fork=fk, leaders=ld, lo_ang=66, r0=H * (.0100 + .0017 * (i % 3)), lean=ln, thick=1.45, tw=tw_)
    hz("LIB_SLOPE"); C = col("LIB_THICKET")          # saplings and coppice: the dark twig mass between the trunks
    for i, (H, cl, sp, nl, ld, ln) in enumerate(((8, .06, 1.9, 1500, 3, (.08, .02)), (6, .04, 1.7, 0, 2, (-.10, .06)), (10.5, .10, 2.2, 700, 2, (.05, -.12)), (4.5, .03, 1.5, 2200, 3, (.02, .10)))):
        t, X3, X4 = beech(990 + i, H, cl, sp, 1.0, r0=H * .0066, lo_ang=60, fork=.5, leaders=ld, lean=ln, thick=1.25, tw=.9); ob = [t.curves(f"thicket_{i}", [darkM])]
        if nl: ob.append(hang(f"thicket_leaves_{i}", X3, X4, nl, 990 + i, LD, low=.9))
        put(C, i, *ob)
    hz("LIB_THICKET"); C = col("LIB_RAGGED")         # old spruces with gaps and broken outlines, then Scots pines: bare stem, irregular rounded crown
    for i, (H, cl, sp, dn, dr, gp) in enumerate(((22, .40, 3.3, .66, 1.3, .42), (13, .20, 2.9, .72, 1.1, .36), (7.5, .05, 2.4, .70, .9, .34))): t = spruce(1010 + i, H, cl, sp, dn, dr, gaps=gp); put(C, i, t.curves(f"ragged_{i}", [NM]), trunk(f"ragged_trunk_{i}", t.pts[0], t.rad[0], 1010 + i, TS, min(10., H * .6), 24, .6))
    for i, (H, cl, sp, fk, ld) in enumerate(((19, .50, 3.4, .68, 3), (12, .34, 3.0, .54, 4), (23, .56, 3.8, .72, 3))):
        t, X3, X4 = beech(1020 + i, H, cl, sp, .80, r0=H * .0108, lo_ang=76, fork=fk, leaders=ld, lean=(.07 * (i - 1), .05), thick=1.3, tw=1.0); X0, R0 = t.pts[0], t.rad[0]
        for j, l_ in enumerate(t.lvl):
            if l_[0] >= 3: t.rad[j] = np.full_like(t.rad[j], .011 if l_[0] == 3 else .015) * np.linspace(1., .7, t.rad[j].shape[1])
        put(C, 3 + i, t.curves(f"pine_{i}", [NM]), trunk(f"pine_trunk_{i}", X0, R0, 1020 + i, PT, min(10.5, H * .62), 28, .6))
    hz("LIB_RAGGED"); C = col("LIB_LOG")             # fallen, mossy, half sunk
    def log_(name, L, r, seed, mat):
        q = np.random.default_rng(seed); n, sg = 26, 14; x = np.linspace(0, L, n); cy = np.cumsum(q.normal(size=n)) * .010 * L / 6; cz_ = r * .55 + np.abs(np.cumsum(q.normal(size=n))) * .005; rr = r * (1 - .45 * x / L) * (1 + .5 * np.exp(-x / .35)) * (1 + q.normal(size=n) * .03); a = np.arange(sg) * 2 * np.pi / sg; V = np.stack([np.repeat(x[:, None], sg, 1), cy[:, None] + rr[:, None] * np.cos(a), cz_[:, None] + rr[:, None] * np.sin(a)], -1).reshape(-1, 3); i, j = np.meshgrid(np.arange(n - 1), np.arange(sg), indexing="ij"); a_, b_ = (i * sg + j).ravel(), (i * sg + (j + 1) % sg).ravel(); return tmesh(name, V, np.c_[a_, a_ + sg, b_ + sg, b_], mat)
    [put(C, i, log_(f"log_{i}", L, r, 1030 + i, m_)) for i, (L, r, m_) in enumerate(((7.5, .17, DT), (5., .22, DO), (9.5, .14, DT), (3.2, .13, DO)))]
    C = col("LIB_DARKPOLE")            # near, dark boles in front of the grey forest right of the plunge
    for i, (H, cl, sp, fk, ts, ln) in enumerate(((30, .52, 3.6, .66, DP, (.02, .02)), (27, .48, 3.8, .62, DS, (-.05, .03)), (32, .56, 3.4, .70, DP, (.06, -.03)), (29, .50, 3.5, .64, DG, (.05, .05)))): tree(C, i, "darkpole", 1040 + i, 0, zmax=14., ts=ts, bark=darkM, H=H, clear=cl, spread=sp, dens=.62, fork=fk, leaders=3, lo_ang=62, lean=ln, r0=H * .0112)
    bpy.ops.wm.save_as_mainfile(filepath=R + "/scenes/w_lib_trees.blend", compress=True); print("TREES SAVED keys %.1f M" % (sum(len(c.points) for c in bpy.data.hair_curves) / 1e6))
