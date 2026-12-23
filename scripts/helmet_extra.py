"""Extra helmet parts and shared tiles. usage: HELMET_WORK=dir helmet_extra.py KIT.obj LABELS.png OUTDIR
hp77_extra.npz: the kit's clear aero strips (crown, ears, chin) and new anti-fog posts, in the driver rig's local metres, plus reference vertices to find how far the visor is open.
hp77_swirl.png: tile of polishing scratches. hp77_labels.png: the kit's etched BELL / FIA 8858-2010 marks for the metal parts."""
import sys, os, numpy as np, cv2
from PIL import Image
OBJ, LAB, OUT = sys.argv[1:4]; S = .0079; os.makedirs(OUT, exist_ok=True); V, vt, F, cur, mat = [], [], {}, None, None
for ln in open(OBJ):
    if ln.startswith("v "): V.append([float(q) for q in ln.split()[1:4]])
    elif ln.startswith("vt "): vt.append([float(q) for q in ln.split()[1:3]])
    elif ln.startswith("o "): cur = ln.split()[1]; F[cur] = []
    elif ln.startswith("usemtl"): mat = ln.split()[1]
    elif ln.startswith("f "): p = [q.split("/") for q in ln.split()[1:]]; F[cur].append((mat, [int(q[0]) + (len(V) if int(q[0]) < 0 else -1) for q in p], [int(q[1]) + (len(vt) if int(q[1]) < 0 else -1) for q in p]))
V, vt = np.array(V), np.array(vt); W = np.c_[-V[:, 0], V[:, 2], V[:, 1]]*S                              # raw kit (x, y up, z front) -> rig metres (+Y forward)
out, names = {}, []
def add(name, v, faces, uv, mats, attach):
    names.append(name); out[name + "|V"] = v.astype(np.float32); out[name + "|L"] = np.concatenate([np.array(f) for f in faces]).astype(np.int32); out[name + "|n"] = np.array([len(f) for f in faces], np.int32); out[name + "|uv"] = uv.astype(np.float32); out[name + "|m"] = np.array(mats); out[name + "|a"] = np.array(attach)
for k in F:
    if k.startswith(("ped_ear", "ped_top", "front_spoiler")):
        ids = np.unique(np.concatenate([f[1] for f in F[k]])); r = {q: i for i, q in enumerate(ids)}; add(k, W[ids], [[r[q] for q in f[1]] for f in F[k]], vt[np.concatenate([f[2] for f in F[k]])], [f[0] for f in F[k]], "shell"); print(k, sorted({f[0] for f in F[k]}), "z", W[ids][:, 2].min().round(3), W[ids][:, 2].max().round(3))
# reference vertices (same order as an OBJ import gives them)
for k in ("visor_glass", "helmet_shell"):
    ids = np.unique(np.concatenate([f[1] for f in F[k]])); j = np.linspace(0, len(ids) - 1, 400).astype(int); out["ref|" + k + "|i"], out["ref|" + k + "|V"], out["ref|" + k + "|N"] = j.astype(np.int32), W[ids][j].astype(np.float32), np.array(len(ids))
# ---- anti-fog posts: two eccentric pins through the visor, one each side, with a screwdriver slot
g = [f for f in F["visor_glass"]]; gc = np.array([W[f[1]].mean(0) for f in g]); gn = np.array([np.cross(W[f[1][1]] - W[f[1][0]], W[f[1][2]] - W[f[1][0]]) for f in g]); gn /= np.linalg.norm(gn, axis=1)[:, None] + 1e-12
if (gn*(gc - [0, .0126, .21])).sum(1).mean() < 0: gn = -gn
def lathe(prof, seg=40):
    a = np.linspace(0, 2*np.pi, seg, endpoint=False); v = np.concatenate([np.c_[r*np.cos(a), r*np.sin(a), np.full(seg, h)] for r, h in prof]); f = []
    for i in range(len(prof) - 1): f += [[i*seg + j, i*seg + (j+1) % seg, (i+1)*seg + (j+1) % seg, (i+1)*seg + j] for j in range(seg)]
    f.append([(len(prof)-1)*seg + j for j in range(seg)]); return v, f
mm = 1e-3; pin = [(4.1, -.4), (4.1, .55), (3.9, .75), (3.2, .78), (3.15, 1.5), (2.9, 1.75), (1.2, 1.85), (1.15, 1.1), (.05, 1.1)]
for sgn, nm in ((1, "R"), (-1, "L")):
    tg = np.array([sgn*.115, 10.4*S, 24.35*S]); d = np.linalg.norm((gc - tg)*[.2, 1, 1], axis=1) + 9*((gn*(gc - [0, .0126, .21])).sum(1) < 0) + 9*(np.sign(gc[:, 0]) != sgn); i = np.argmin(d); c, nn = gc[i], gn[i]
    t1 = np.cross(nn, [0, 0, 1.0]); t1 /= np.linalg.norm(t1); t2 = np.cross(nn, t1); v, f = lathe([(r*mm, h*mm) for r, h in pin]); v = c + v[:, :1]*t1 + v[:, 1:2]*t2 + v[:, 2:]*nn; add("antifog_post_" + nm, v, f, np.zeros((sum(map(len, f)), 2)), ["postMat"]*len(f), "visor"); print("post", nm, (c/S).round(2), nn.round(2))
out["names"] = np.array(names); np.savez_compressed(OUT + "/hp77_extra.npz", **out)
# ---- polishing swirls: thousands of hair-fine arcs, 60 mm tile, periodic
R = 2048; im = np.zeros((R*3, R*3), np.uint8); rng = np.random.default_rng(3)
for i in range(850):
    x, y = rng.uniform(R, 2*R, 2); r = rng.uniform(300, 2600); a0 = rng.uniform(0, 360); L = np.degrees(rng.uniform(180, 1000)/r); cx, cy = x - r*np.cos(np.radians(a0)), y - r*np.sin(np.radians(a0)); lum = int(rng.uniform(40, 200)); lay = np.zeros_like(im) if False else im
    cv2.ellipse(lay, (int(cx*8), int(cy*8)), (int(r*8), int(r*8)), 0, a0 - L/2, a0 + L/2, lum, 1, cv2.LINE_AA, 3)
tile = np.zeros((R, R), np.float32)
for i in range(3):
    for j in range(3): tile = np.maximum(tile, im[i*R:(i+1)*R, j*R:(j+1)*R])
cv2.imwrite(OUT + "/hp77_swirl.png", np.clip(tile, 0, 255).astype(np.uint8)); print("swirl cover", (tile > 20).mean().round(3))
a = Image.open(LAB).convert("RGBA"); k = 8192/1400; bb = [round(v*k) for v in (100, 140, 275, 300)]; bb[2], bb[3] = bb[0] + 1024, bb[1] + 936; al = np.asarray(a.crop(bb))[..., 3]; cv2.imwrite(OUT + "/hp77_labels.png", al); print("labels", bb, al.max())
