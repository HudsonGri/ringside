"""Seat the head restraint: search tilt / fore-aft / height so that the pads lie on the shoulders and chest of the seated body, the collar stays clear of the helmet
through the whole range of head motion, and of the seat. -> driver/hans_fit.npy (tilt deg, y, z). python driver_hansfit.py"""
import numpy as np
import driver_fit as FT
import driver_sim as DS
import driver_pose as P
from driver_rig import skin, rot
from driver_contact import Mesh

V, F, W = DS.load_body()
K = FT.kit()
D = FT.device()
T, Q = DS.target_pose()
B = skin(V, W, T).astype(float)
body = Mesh(B, F, False)
hel = Mesh(K["helmet_shell"]["V"], K["helmet_shell"]["F"], False)
s_ = np.load("driver/seat.npz")
seat = Mesh(s_["V"], s_["F"], True)
# head states: neutral, forward nod under braking, leaning both ways, thrown back
heads = [{}, dict(head_pitch=12, head_dy=.03), dict(head_roll=8, head_dx=.045), dict(head_roll=-8, head_dx=-.045), dict(head_pitch=-4, head_dy=-.012, head_dz=.010), dict(head_yaw=20), dict(head_yaw=-20)]
HX = []
for h in heads:
    t, _ = DS.target_pose(st=h)
    HX.append(FT.helmet_xf(t))
import driver_hans as DH
yy, uu = np.meshgrid(np.linspace(-.055, .160, 28), np.linspace(-.030, .030, 7), indexing="ij")
xx, zz = DH.xc(yy) + uu, DH.zc(yy) + DH.roll(yy) * uu - .0170 * np.sqrt(1 + DH.slope(yy) ** 2 + DH.roll(yy) ** 2)      # underside of the pads
low = np.concatenate([np.stack([sg * xx, yy, zz], -1).reshape(-1, 3) for sg in (1, -1)])
crest = np.tile(((yy > -.05) & (yy < .025)).ravel(), 2)      # trapezius: soft, gives way under the belts
sh = D["Hans_shell"][0][::9]
import sys
if len(sys.argv) > 1:                                         # residual map: python driver_hansfit.py tilt y z
    t, y, z = map(float, sys.argv[1:4])
    M = np.c_[rot([1, 0, 0], np.radians(t)), [P.X0, y, z]]
    a = body.dist(FT.ap(M, low), .08)[0].reshape(2, 28, 7) * 1000 - 7.0
    for i in range(0, 28, 2):
        print("y %6.3f | R %s | L %s" % (yy[i, 0], " ".join("%6.1f" % v for v in a[0, i]), " ".join("%6.1f" % v for v in a[1, i])))
    sys.exit()
rows = []
for t in np.arange(-15, -3, 2.0):
    for y in np.arange(-.03, .021, .005):
        for z in np.arange(.670, .711, .004):
            M = np.c_[rot([1, 0, 0], np.radians(t)), [P.X0, y, z]]
            a = body.dist(FT.ap(M, low), .08)[0] * 1000 - 7.0      # over the suit
            q = FT.ap(M, sh)
            hs = [np.min(hel.dist((q - H[:, 3]) @ H[:, :3], .08)[0]) * 1000 for H in HX]
            s = seat.dist(q, .05)[0].min() * 1000
            t_ = np.where(crest, -7.0, -1.0)
            e_ = a - t_
            p10, p50 = np.percentile(e_, 10), np.percentile(e_, 50)
            cost = np.abs(e_).mean() + 1.5 * max(14 - hs[0], 0) + 1.2 * max(2.0 - min(hs[1:]), 0) + 1.2 * max(8 - s, 0)
            rows.append((cost, t, y, z, p10, p50, hs[0], min(hs[1:]), s))
rows.sort()
for r in rows[:8]:
    print("cost %.1f tilt %.1f y %.3f z %.3f | pads to body p10 %.1f p50 %.1f mm | helmet neutral %.1f worst %.1f | seat %.1f" % r)
r = rows[0]
np.save("driver/hans_fit.npy", np.array(r[1:4]))
print("HANS FIT", np.round(r[1:4], 4).tolist())
