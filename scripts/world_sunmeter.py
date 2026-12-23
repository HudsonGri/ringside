"""How much direct low sun reaches the car, per 0.25 m of road: bakes a white strip flown along the ego path, facing the sun. blender -b scenes/w_world.blend -P world_sunmeter.py  -> geo/w_sunmeter.npz, printed table"""
import bpy, numpy as np, os, sys, math
from mathutils import Vector
R = os.path.expanduser("~/ring"); sys.path.insert(0, R + "/scripts"); import lib_ring as L
sc = bpy.context.scene; L.gpu(int(os.environ.get("SPP", 96))); sc.cycles.use_denoising = False; sc.render.use_persistent_data = False
A = np.load(R + "/out/anim.npz"); S0, S1 = 3345., 4349.; s = np.arange(S0, S1 + .01, .5); x, y, z = [np.interp(s, A["ego_s"], A["ego_" + k]) for k in "xyz"]; z = z + 1.0
az, el = math.radians(-48), math.radians(17); H = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)]); side = np.cross([0, 0, 1.], H); side /= np.linalg.norm(side); up = np.cross(H, side)
C = np.c_[x, y, z]; V = np.concatenate([C - up * .22, C + up * .22]); n = len(s); F = [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)]; me = bpy.data.meshes.new("meter"); me.from_pydata(V.tolist(), [], F); me.update(); ob = bpy.data.objects.new("meter", me); sc.collection.objects.link(ob)
if Vector(me.polygons[5].normal).dot(Vector(H)) < 0: me.flip_normals()
uv = me.uv_layers.new(name="u"); u_ = (s - S0) / (S1 - S0); [setattr(uv.data[li], "uv", (u_[me.loops[li].vertex_index % n], float(me.loops[li].vertex_index >= n))) for li in range(len(me.loops))]
NX = int((S1 - S0) / .25); im = bpy.data.images.new("meter", NX, 4, float_buffer=True); m = bpy.data.materials.new("meter"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); o_ = nt.nodes.new("ShaderNodeOutputMaterial"); d_ = nt.nodes.new("ShaderNodeBsdfDiffuse"); d_.inputs[0].default_value = (1, 1, 1, 1); nt.links.new(d_.outputs[0], o_.inputs[0]); t = nt.nodes.new("ShaderNodeTexImage"); t.image = im; nt.nodes.active = t; me.materials.append(m)
ld = bpy.data.lights.new("K", "SUN"); ld.energy = math.pi; ld.angle = math.radians(.9); lo = bpy.data.objects.new("K", ld); sc.collection.objects.link(lo); lo.rotation_euler = Vector(H).to_track_quat("Z", "Y").to_euler()
if sc.world: sc.world = None
for q in bpy.context.selected_objects: q.select_set(False)
ob.select_set(True); bpy.context.view_layer.objects.active = ob; bpy.ops.object.bake(type="DIFFUSE", pass_filter={"DIRECT"}, margin=0, use_clear=True); a = np.array(im.pixels[:]).reshape(4, NX, 4)[..., 0].mean(0); sm = S0 + (np.arange(NX) + .5) * .25; np.savez(R + "/geo/w_sunmeter.npz", s=sm, light=a)
WIN = [(3370, 3450), (3560, 3630), (3735, 3790), (3890, 3950), (4085, 4180), (4225, 4345)]; Z = [("SUN", *w) for w in WIN] + [("SHADE", 4000, 4070)]; e = [3345] + [v for w in sorted(WIN + [(4000, 4070)]) for v in w] + [4349]; Z += [("flicker", e[i], e[i + 1]) for i in range(0, len(e), 2) if e[i + 1] - e[i] > 1]
for nm, p, q_ in sorted(Z, key=lambda v: v[1]): k = (sm >= p) & (sm < q_); v = a[k]; print("METER %-8s s %d-%d  mean %3.0f%%  lit>50%%: %3.0f%% of length  changes/100m %.0f" % (nm, p, q_, 100 * v.mean(), 100 * (v > .5).mean(), np.abs(np.diff((np.convolve(v, np.ones(5) / 5, "same") > .5).astype(int))).sum() / (q_ - p) * 100))
print("METER BAR", "".join(" .:-=+*#%@"[min(9, int(v * 9.99))] for v in a[:NX // 32 * 32].reshape(-1, 32).mean(1)), "(8 m per character from s 3345)")
