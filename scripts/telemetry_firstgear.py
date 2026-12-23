"""The shot starts in 5th gear, down to 4th at 1.545 s with the left paddle. Copies the revs of the real 5-4 change at 9.665 s, speed and everything else stay. Keeps the old files as *_r1."""
import numpy as np, json, shutil, os
P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data/"); D = 203
for f in ("telemetry.csv", "events.json"):
    b = P + f.replace(".", "_r1."); os.path.exists(b) or shutil.copy(P + f, b)
L = open(P + "telemetry_r1.csv").read().splitlines(); h = L[0].split(","); R = [q.split(",") for q in L[1:]]; c = {k: i for i, k in enumerate(h)}; v = lambda k: np.array([float(r[c[k]]) for r in R]); rpm, sp, g = v("rpm"), v("speed_kmh"), v("gear"); k = rpm/sp; n = 45; new = k.copy(); new[:n] = k[D:D+n]; new[:26] = np.median(k[D+2:D+24]); gg = g.copy(); gg[:n] = g[D:D+n]
print("gear frames", int((gg == 5).sum()), "changes at frame", int(np.where(np.diff(gg[:80]) != 0)[0][0]) + 2, "revs before/after", (new[:60]*sp[:60])[30:46].round().astype(int).tolist(), "join", round(float(new[n]/k[n]), 4))
for i, r in enumerate(R): r[c["rpm"]] = f"{new[i]*sp[i]:.1f}"; r[c["gear"]] = str(int(gg[i])) if "." not in r[c["gear"]] else f"{gg[i]:.1f}"
open(P + "telemetry.csv", "w").write("\n".join([L[0]] + [",".join(r) for r in R]) + "\n"); e = json.load(open(P + "events_r1.json")); e["shifts"] = [dict(t=round(9.665 - D/25, 3), frm=5, to=4, paddle="left")] + e["shifts"]; json.dump(e, open(P + "events.json", "w"), indent=1); print(e["shifts"])
b = P + "anim_r1.npz"; os.path.exists(b) or shutil.copy(P + "anim.npz", b)          # the 200 Hz copy of the same two columns
a = dict(np.load(b)); s_ = int(a["sub"]); d, m = D*s_, 45*s_; q = a["ego_rpm"]/np.maximum(a["ego_v"], 1); w = q.copy(); w[:m] = q[d:d+m]; w[:26*s_] = np.median(q[d+16:d+190]); a["ego_rpm"] = w*np.maximum(a["ego_v"], 1); G_ = a["ego_gear"].copy(); G_[:m] = a["ego_gear"][d:d+m]; a["ego_gear"] = G_; np.savez(P + "anim.npz", **a); print("anim: change at s", round(float(a["t"][np.where(np.diff(G_[:900]) != 0)[0][0] + 1]), 3), "join", round(float(w[m]/q[m]), 4))
