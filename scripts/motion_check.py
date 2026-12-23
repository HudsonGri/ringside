"""Projects the lead car + horizon through the hero lens for every frame and reports jumps. blender -b scenes/shot.blend -P motion_check.py"""
import bpy, os, sys, math, numpy as np
sys.path.insert(0, os.path.expanduser("~/ring/scripts")); import lib_ring as L
from mathutils import Vector
sc = bpy.context.scene; cam = sc.camera; lr, lb = bpy.data.objects["LEAD_ROOT"], bpy.data.objects["LEAD_BODY"]; a1, a3 = -L.CAM["k1"], -L.CAM["k3"]
def proj(p, M):
    d = (M.inverted() @ p).normalized(); th = math.acos(max(-1, min(1, -d.z))); ph = math.atan2(d.y, d.x); r = th/a1
    for _ in range(20): r -= (a1*r + a3*r**3 - th)/(a1 + 3*a3*r*r)
    return 960 + r*math.cos(ph)*1920/36, 409 - r*math.sin(ph)*1920/36
R = []
for f in range(sc.frame_start, sc.frame_end + 1):
    sc.frame_set(f); M = cam.matrix_world; c = lb.matrix_world @ Vector((0, -2.2, .55)); l, r = (lb.matrix_world @ Vector((s*.93, -2.0, .55)) for s in (-1, 1)); g = lr.matrix_world @ Vector((0, -1.2, 0))
    p = proj(c, M); w = proj(r, M)[0] - proj(l, M)[0]; far = proj(M.translation + Vector((M.col[2][0]*-1e4, M.col[2][1]*-1e4, 0)), M); R.append((*p, w, (c - M.translation).length, far[1], proj(g, M)[1]))
R = np.array(R); d = np.diff(R, axis=0)
print("MC lead x px", R[:,0].min().round(), R[:,0].max().round(), "y", R[:,1].min().round(), R[:,1].max().round(), "width", R[:,2].min().round(), R[:,2].max().round(), "dist cam->tail", R[:,3].min().round(1), R[:,3].max().round(1))
print("MC max frame step: x %.1f y %.1f width %.1f | horizon step %.1f" % (abs(d[:,0]).max(), abs(d[:,1]).max(), abs(d[:,2]).max(), abs(d[:,4]).max()))
for f in range(0, len(R), 25): print("MC f%03d x%6.0f y%5.0f w%5.0f dist%5.1f horizon_y%6.0f" % (f+1, *R[f,:5]))
np.save(L.R + "/out/motion_check.npy", R)
