# executed in cockpit_build.py's namespace (stage 3, very last): glass panes over the three displays, and soft light shapes that only these panes and the gloss panel can mirror
# a light shape is a card in the plane h above its mirror, scaled about the foot of the lens on that plane: k = 1 + h / H. so its mirror image falls exactly where the map draws it (blue channel, see cockpit_dirt.py), with true perspective, softened by the gloss of the surface.
# it is invisible to everything but mirror rays, light linking limits it to its own receiver, it samples no light and casts no shadow
def lens_plane(o): N = (o.matrix_world.to_3x3() @ sum((p.normal * p.area for p in o.data.polygons), V())).normalized(); P0 = o.matrix_world @ o.data.vertices[0].co; N = N if N.dot(V(C.POS) - P0) > 0 else -N; return N, P0
def uv_corners(o):
    """world positions of the uv corners (0,0) (1,0) (1,1) (0,1) of a flat part"""
    L_ = o.data.uv_layers.active.data; A_ = np.array([(*L_[i].uv, 1.0) for i in range(len(L_))]); B_ = np.array([(o.matrix_world @ o.data.vertices[l.vertex_index].co)[:] for l in o.data.loops]); K_ = np.linalg.lstsq(A_, B_, rcond=None)[0]; return [V((np.array((u, v, 1.0)) @ K_).tolist()) for u, v in ((0, 0), (1, 0), (1, 1), (0, 1))]
def pane(src, name, lift, mat):
    o = bpy.data.objects[src].copy(); o.data = o.data.copy(); o.name = name; N, _ = lens_plane(bpy.data.objects[src]); off = bpy.data.objects[src].matrix_world.to_3x3().inverted() @ (N * lift)
    for v in o.data.vertices: v.co += off
    o.data.materials.clear(); o.data.materials.append(mat); [c.objects.link(o) for c in bpy.data.objects[src].users_collection]; o.visible_shadow = False; return o
def glare(src, corners, N, h, name, mat, recv):
    s_ = bpy.data.objects[src]; H = (V(C.POS) - corners[0]).dot(N); F = V(C.POS) - N * H; k = 1 + h / H; inv = s_.matrix_world.inverted(); me = bpy.data.meshes.new(name); me.from_pydata([inv @ (F + (w - F) * k + N * h) for w in corners], [], [(0, 1, 2, 3)]); uv = me.uv_layers.new(name="UVMap")
    for l, q in zip(uv.data, ((0, 0), (1, 0), (1, 1), (0, 1))): l.uv = q
    me.materials.append(mat); o = bpy.data.objects.new(name, me); [c.objects.link(o) for c in s_.users_collection]; o.parent = s_.parent; o.matrix_parent_inverse = s_.matrix_parent_inverse.copy(); o.matrix_basis = s_.matrix_basis.copy()
    for a in ("camera", "diffuse", "transmission", "volume_scatter", "shadow"): setattr(o, "visible_" + a, False)
    r = bpy.data.collections.new("LL_" + name); [r.objects.link(q) for q in recv]; o.light_linking.receiver_collection = r; print("NOTE R6", name, "lens height mm", round(1000 * H), "scale", round(k, 3), "receivers", [q.name for q in recv]); return o
bpy.context.view_layer.update()
for src, nm, lift, mp_, mg_, h in (("SCREEN_CENTER", "COVER_CENTER", .0011, M.cover_center, M.glare_center, .040), ("SCREEN_CLUSTER", "COVER_CLUSTER", .0015, M.cover_cluster, M.glare_cluster, .022), ("SCREEN_TIMER", "COVER_TIMER", .0005, M.cover_timer, M.glare_timer, .025)):
    p_ = pane(src, nm, lift, mp_); N, _ = lens_plane(bpy.data.objects[src]); glare(src, [w + N * lift for w in uv_corners(bpy.data.objects[src])], N, h, "GLARE_" + nm[6:], mg_, [p_])
ins_ = bpy.data.objects["CONSOLE_inset"]; Nk = (KC_.to_3x3() @ V((0, 0, 1))).normalized(); glare("CONSOLE_inset", [KC_ @ V((x / 1000, y / 1000, .0019)) for x, y in ((-48, -80), (48, -80), (48, 92), (-48, 92))], Nk, .050, "GLARE_PANEL", M.glare_panel, [ins_])
