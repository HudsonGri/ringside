"""What really stands beside the road in the delivered world, for the pass-by sounds. -> geo/w_passby.npz
sign_name, sign_s, sign_d, sign_w, sign_h (plates, hut wall, mast cabinets) | tree_s, tree_d, tree_h (trees as built: after felling for the sun, with the added ones) | pole_s, pole_d.  s in m along the track, d + = left."""
import numpy as np, os
from scipy.spatial import cKDTree
G = os.path.expanduser("~/ring/geo"); q = np.load(G + "/w_scatter.npz"); g = np.load(G + "/w_geo.npz"); K = cKDTree(np.c_[g["x"], g["y"]]); AN = {str(n): v for n, v in zip(q["anch_n"], q["anch"])}
SZ = dict(hut=(4.2, 3.6), b93=(.66, .53), b94=(.66, .53), b95=(.66, .53), b96=(.66, .53), b97=(.66, .53), km8=(.70, .97), adenauer=(2.4, .60), tyres=(2.0, .62), plateA=(.34, .27), plateB=(.46, .36), plateC=(.52, .41), plateD=(.55, .43), mastA=(.72, .60), phone=(.32, .53), **{f"hm{i}": (.26, .18) for i in range(11)})
nm = [k for k in SZ if k in AN]; H = dict(SPRUCE=(18.8, 17.7, 19.7, 16.8), SPRUCE_EDGE=(18., 17., 19.), CONIF_TALL=(32.7, 34.7, 29.7), BEECH_WALL=(28.5, 25.5, 30.5, 22.5), BEECH_TALL=(33.8, 36.4, 32.5), BEECH_EDGE=(22., 19., 26.4, 17.5), YOUNG=(11.7, 9.9, 14.2, 8.1), BEECH_POLE=(32.4, 28.5, 34.3, 27.7), LARCH=(26.7, 22.8, 29.8), LIMBTREE=(32.4, 28.5, 34.3, 27.7), OPEN=(25.9, 23.3, 27.5, 21.4), YOPEN=(12.6, 11., 15., 10.2, 13.5)); T = []
for k, b in H.items():
    p = q[k + "_p"].astype(float); r, i = K.query(p[:, :2]); d = (p[:, 1] - g["y"][i]) * g["tx"][i] - (p[:, 0] - g["x"][i]) * g["ty"][i]; h = q[k + "_s"][:, 2] * np.array(b)[q[k + "_i"]]; m = (r < 17) & (h > 5); T.append(np.c_[g["S"][i], d, h][m])
T = np.concatenate(T); T = T[np.argsort(T[:, 0])]; P = np.array([AN[k][4:6] for k in ("mastA", "mastA2", "mastB", "phone")])
np.savez(G + "/w_passby.npz", sign_name=np.array(nm), sign_s=np.array([AN[k][4] for k in nm]), sign_d=np.array([AN[k][5] for k in nm]), sign_w=np.array([SZ[k][0] for k in nm]), sign_h=np.array([SZ[k][1] for k in nm]), tree_s=T[:, 0], tree_d=T[:, 1], tree_h=T[:, 2], pole_s=P[:, 0], pole_d=P[:, 1])
W = np.load(G + "/w_trees.npz"); o = (np.abs(W["d"]) < 17) & (np.abs(W["d"]) > 5) & (W["h"] > 5); f = lambda s: (s > 3300) & (s < 4394); o &= f(W["s"]); a, b = np.c_[W["s"][o], W["d"][o]], T[f(T[:, 0]), :2]; far = cKDTree(b).query(a)[0] > 1.0; new = cKDTree(a).query(b)[0] > 1.0
print("signs", len(nm), "| trees within 17 m, s 3300-4394: raw laser list", len(a), "built", len(b), "| in the raw list but not built", far.sum(), "| built but not in the raw list", new.sum())
