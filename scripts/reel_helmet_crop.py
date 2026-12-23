"""High-resolution crop of the finished helmet paint for macro pictures: the film's own drawing, computed again for one window of the UV map.
usage: HELMET_WORK=dir reel_helmet_crop.py KIT.obj OUTDIR NAME u0 v0 size_uv PIXELS [y0,y1,z0,z1] [parts] [midges=0]     (v from the top of the picture, as in the maps; y, z in metres, right side only: the part of the window that is worth computing)
dir needs atlas_8192.npz, mesh.npz, marks.json, osm_all.json. Stone chips and midges are drawn from the same dice as in the 8K maps, so every one of them sits where it sits in the film."""
import sys, os, json, numpy as np, cv2, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import helmet_atlas as HA; from helmet_paintkit import *
T0 = time.time(); KIT, OUT, NAME = sys.argv[1:4]; U0, V0, SZ = (float(q) for q in sys.argv[4:7]); RES = int(sys.argv[7]); ROI = [float(q) for q in sys.argv[8].split(",")] if len(sys.argv) > 8 else None; PARTS_ = [int(q) for q in sys.argv[9].split(",")] if len(sys.argv) > 9 else [0, 1, 2, 3]; MIDGES = sys.argv[-1] != "midges=0"; W_ = os.environ["HELMET_WORK"]; os.makedirs(OUT, exist_ok=True); GL_ = RES/SZ; sys.argv = sys.argv[:1]
V, T, Nv, F_ = HA.load(KIT); k = [f for f in F_ if f[0] in HA.PARTS and (f[0] != "helmet_shell" or f[1].startswith("paintMat")) and (f[0] != "ped_rear_2020" or f[1].startswith("paintMat"))]
tri = np.array([[f[2], f[3], f[4]] for f in k]); pid = np.array([HA.PARTS[f[0]] for f in k], np.int8); uv = T[tri[..., 1]].copy(); uv[..., 1] = 1 - uv[..., 1]; uv = (uv - [U0, V0])*GL_; hit = (uv.max(1) > -2).all(1) & (uv.min(1) < RES + 2).all(1); uv, tri, pid = uv[hit], tri[hit], pid[hit]; print("triangles", len(uv), "texel mm", .917e3/GL_)
oP, oN = np.zeros((RES, RES, 3), np.float32), np.zeros((RES, RES, 3), np.float32); oI, oA = np.full((RES, RES), -1, np.int8), np.zeros((RES, RES), np.float32); HA.raster(uv, V[tri[..., 0]], Nv[tri[..., 0]], pid, RES, oP, oN, oI, oA); m = (oI >= 0) & np.isin(oI, PARTS_)
if ROI: k_ = 1/.0079; m &= (oP[..., 0] < .2) & (-oP[..., 1] > ROI[0]*k_) & (-oP[..., 1] < ROI[1]*k_) & (oP[..., 2] > ROI[2]*k_) & (oP[..., 2] < ROI[3]*k_)
idx, part = np.flatnonzero(m).astype(np.int64), oI[m]; S = Surf(oP[m], oN[m], oA[m], part); P, N, ax = S.P, S.N, S.ax; n = len(P); y, z = P[:, 1], P[:, 2]; shell = part <= 1; print("texels", n, f"{time.time()-T0:.0f}s", flush=True); del oP, oN, oI, oA
src = open(HERE + "/helmet_maps.py").read(); a_ = src.index("# ---------------------------------------------------------------- paint chips"); exec(src[a_:src.index("exec(open(")])
D = open(HERE + "/helmet_design.py").read(); W = open(HERE + "/helmet_wear.py").read()
D = D.replace("Uq, Vq = ((idx % RES + .5)/RES*2048 - 1024)*.0567, -((idx // RES + .5)/RES*2048 - 1780)*.0567", "Uq, Vq = (((idx % RES + .5)/GL_ + U0)*2048 - 1024)*.0567, -(((idx // RES + .5)/GL_ + V0)*2048 - 1780)*.0567"); assert "GL_" in D
A8 = np.load(W_ + "/atlas_8192.npz"); P8, N8, I8 = A8["P"], A8["N"], A8["part"]; sh8 = I8 <= 1; y8, z8 = P8[:, 1], P8[:, 2]; U8 = A8["idx"]
L8 = lambda c: np.flatnonzero(c)
W = W.replace("pts = P[rng.choice(lead, 104, p=pr/pr.sum())]", "l8 = L8(sh8 & (N8[:, 1] < -.30) & ((z8 > 31.5) | (z8 < 21))); q8 = np.clip(-N8[l8, 1], 0, 1)**1.5; pts = P8[rng.choice(l8, 104, p=q8/q8.sum())]")
W = W.replace("enumerate(P[rng.choice(lead, 15)])", "enumerate(P8[rng.choice(L8(((I8 == 3) & (N8[:, 1] < -.35) & (y8 < -9.5)) | (sh8 & (N8[:, 1] < -.35) & (z8 > 32)) | ((I8 == 2) & (N8[:, 1] < -.3))), 15)])"); assert W.count("P8[") == 2
if not MIDGES: W = W.replace("# ---- dead midges", "keep_ = (C.copy(), MUCK.copy(), M.copy(), R.copy(), COAT.copy(), H.copy())\n# ---- dead midges").replace("# ---- paint rubbed", "C, MUCK, M, R, COAT, H = keep_\n# ---- paint rubbed"); assert "= keep_" in W
W = W.replace("kd = cKDTree(P[lead])", "kd = cKDTree(P[lead] if len(lead) else np.full((1, 3), 1e3)); lead = lead if len(lead) else np.zeros(1, int)").replace("lead = np.flatnonzero(shell & (N[:, 1] < -.30) & ((z > 31.5) | (z < 21)))", "lead = np.flatnonzero(shell & (N[:, 1] < -.05))")
# a few more chips of the smallest kind where the road throws them: along the cheek, in front of the pivot
D = D.replace('exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "helmet_wear.py")).read())', "exec(W)"); assert "exec(W)" in D
exec(D); print("painted", f"{time.time()-T0:.0f}s", flush=True)
def lin2srgb(x): x = np.clip(x, 0, 1); return np.where(x <= .0031308, 12.92*x, 1.055*np.power(x, 1/2.4) - .055)
mask = np.zeros(RES*RES, bool); mask[idx] = True; mask = mask.reshape(RES, RES); _, lab = cv2.distanceTransformWithLabels((~mask).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); dist = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
look = np.zeros(lab.max() + 1, np.int64); look[lab[mask]] = np.flatnonzero(mask); fill = (~mask) & (dist < 160); srcp = look[lab[fill]]
def out(nm, V_):
    im = np.zeros((RES*RES, V_.shape[1]), np.float32); im[idx] = V_; im = im.reshape(RES, RES, -1); f = im.reshape(-1, im.shape[2]); im[fill] = f[srcp]; cv2.imwrite(f"{OUT}/{NAME}_{nm}.png", (np.clip(im, 0, 1)[..., [2, 1, 0, 3][:im.shape[2]]]*255 + .5).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 4])
cv2.imwrite(f"{OUT}/{NAME}_mask.png", cv2.erode(mask.astype(np.uint8)*255, np.ones((9, 9), np.uint8))); out("base", lin2srgb(C).astype(np.float32)); out("mrf", np.stack([M, R, F, .02 + .98*ANI], 1)); out("hcx", np.stack([np.clip(.5 + H, 0, 1), COAT, DIRT], 1)); out("use", USE); json.dump(dict(u0=U0, v0=V0, size=SZ, pixels=RES), open(f"{OUT}/{NAME}.json", "w")); print("crop", NAME, RES, f"{time.time()-T0:.0f}s")
