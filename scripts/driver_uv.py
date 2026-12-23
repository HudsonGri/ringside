"""blender -b -P driver_uv.py : cut the garment along its pattern seams, unwrap each piece with minimum stretch, orient to the grain, pack at real scale.
adds driver/garment_uv.npz: uv per corner (n,3,2) in [0,1], metres-per-uv scale per island"""
import bpy, bmesh, numpy as np, os, sys, math
R = os.path.expanduser("~/ring")
g = np.load(R + "/driver/garment.npz")
X, F, tr, PH = g["X"], g["F"], g["treg"], g["PH"]
D = g["D"]
ph = PH[F]
# triangle side of the tube cut (phi = +-180)
phm = np.where((ph.max(1) - ph.min(1)) > np.pi, np.pi, ph.mean(1))
side = np.where((tr >= 2), np.where(np.where((ph.max(1) - ph.min(1)) > np.pi, (ph > 0).sum(1) >= 2, ph.mean(1) > 0), 1, 0), 0)
bpy.ops.wm.read_factory_settings(use_empty=True)
me = bpy.data.meshes.new("s")
me.from_pydata(X.tolist(), [], F.tolist())
o = bpy.data.objects.new("s", me)
bpy.context.scene.collection.objects.link(o)
bm = bmesh.new()
bm.from_mesh(me)
bm.faces.ensure_lookup_table()
ns = 0
for e in bm.edges:
    if len(e.link_faces) == 2:
        a, b = e.link_faces[0].index, e.link_faces[1].index
        s = tr[a] != tr[b]
        if not s and tr[a] >= 2 and side[a] != side[b]:
            pm = np.abs(ph[a]).mean() if True else 0
            s = pm > np.pi / 2                                # only the under-seam, not the phi = 0 line
        e.seam = bool(s)
        ns += s
# small islands cut off by a zigzagging seam: reopen their seams towards the same piece
for _ in range(4):
    comp = [-1] * len(bm.faces)
    sizes = []
    for f0 in bm.faces:
        if comp[f0.index] >= 0:
            continue
        k = len(sizes)
        st, cnt = [f0], 0
        comp[f0.index] = k
        while st:
            f = st.pop()
            cnt += 1
            for e in f.edges:
                if not e.seam:
                    for h in e.link_faces:
                        if comp[h.index] < 0:
                            comp[h.index] = k
                            st.append(h)
        sizes.append(cnt)
    n_open = 0
    for e in bm.edges:
        if e.seam and len(e.link_faces) == 2:
            a, b = (f.index for f in e.link_faces)
            if tr[a] == tr[b] and comp[a] != comp[b] and min(sizes[comp[a]], sizes[comp[b]]) < 2000:
                e.seam = False
                n_open += 1
    if not n_open:
        break
print("UV islands", len(sizes), "sizes", sorted(sizes)[:12])
bm.to_mesh(me)
print("UV seam edges", ns)
me.uv_layers.new(name="UV")
bpy.context.view_layer.objects.active = o
o.select_set(True)
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.unwrap(method="MINIMUM_STRETCH", fill_holes=False, correct_aspect=False, margin=0.0, iterations=40, no_flip=True)
bpy.ops.object.mode_set(mode="OBJECT")
u = np.empty(len(me.loops) * 2, np.float32)
me.uv_layers["UV"].data.foreach_get("uv", u)
U = u.reshape(-1, 3, 2).astype(float)
out = np.zeros_like(U)
scale = {}
boxes = []
for r in range(6):
    m = tr == r
    uv = U[m]
    P = X[F[m]]
    # real scale
    a3 = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) / 2
    e1, e2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    a2 = (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 2
    flip = np.sign(a2.sum())
    s = math.sqrt(a3.sum() / np.abs(a2).sum())
    uv = uv * s
    # rotate so the grain (warp) points to -v (down the limb)
    J = []
    e1, e2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    q1, q2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    d = D[m]
    # least-squares coordinates of d in the triangle plane
    g11, g12, g22 = (q1 * q1).sum(1), (q1 * q2).sum(1), (q2 * q2).sum(1)
    b1, b2 = (q1 * d).sum(1), (q2 * d).sum(1)
    de = g11 * g22 - g12 ** 2
    c1, c2 = (g22 * b1 - g12 * b2) / de, (g11 * b2 - g12 * b1) / de
    w = (c1[:, None] * e1 + c2[:, None] * e2) * a3[:, None]
    v = w.sum(0)
    if r < 2:
        v = -v                                                 # torso warp points up
    an = math.atan2(v[1], v[0])
    t = -math.pi / 2 - an
    Rm = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    uv = uv @ Rm.T
    uv -= uv.reshape(-1, 2).min(0)
    st = np.linalg.norm(np.cross(np.c_[uv[:, 1] - uv[:, 0], np.zeros(m.sum())], np.c_[uv[:, 2] - uv[:, 0], np.zeros(m.sum())]), axis=1) / 2 / a3
    print("UV piece", r, "size m", uv.reshape(-1, 2).max(0).round(3), "area ratio 2/50/98", np.percentile(st, [2, 50, 98]).round(3), "flipped", int((a2 * flip < 0).sum()), "mirror", flip)
    boxes.append((r, m, uv))
# pack: sleeves and torso get 1.0, legs 0.72 of the resolution
k = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0, 4: .72, 5: .72}
B = {r: (uv * k[r]) for r, m, uv in boxes}
sz = {r: B[r].reshape(-1, 2).max(0) for r in B}
pad = 0.012
rows = [[2, 3, 0], [1, 4, 5]]
W = max(sum(sz[r][0] + pad for r in row) for row in rows)
H = sum(max(sz[r][1] for r in row) + pad for row in rows)
A = max(W, H) + pad
y = pad
for row in rows:
    x = pad
    for r in row:
        m = tr == r
        out[m] = (B[r] + [x, y]) / A
        x += sz[r][0] + pad
    y += max(sz[r][1] for r in row) + pad
print("UV atlas side m", round(A, 3), "-> mm/texel at 8K", round(A / 8192 * 1000, 3))
np.savez(R + "/driver/garment_uv.npz", UV=out.astype(np.float32), A=A, k=np.array([k[i] for i in range(6)]))
