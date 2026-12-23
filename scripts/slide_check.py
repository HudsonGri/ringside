import numpy as np, os, sys
sys.path.insert(0, os.path.expanduser("~/ring/scripts")); from world_api import Track
R = os.path.expanduser("~/ring"); d = sys.argv[1] if len(sys.argv) > 1 else R + "/out"; b = np.load(d + "/anim.npz"); T = Track(); t = b["t"]; dt = t[1]
s = b["lead_s"]; h = np.interp(s, T["s"], T["heading"]); lat = -(b["lead_x"] - np.interp(s, T["s"], T["x"]))*np.sin(h) + (b["lead_y"] - np.interp(s, T["s"], T["y"]))*np.cos(h)
v = np.gradient(b["lead_x"], dt), np.gradient(b["lead_y"], dt); from scipy.ndimage import gaussian_filter1d as gf
ax, ay = np.gradient(gf(v[0], 10), dt), np.gradient(gf(v[1], 10), dt); hd = b["lead_yaw"] - b["lead_slide_yaw"] + np.pi/2; ag = (-ax*np.sin(hd) + ay*np.cos(hd))/9.81
yaw = b["lead_slide_yaw"]; L2, B2 = 2.27, .94; right = np.max([-(lat + a*L2*np.sin(yaw) - B2*np.cos(yaw)) for a in (1, -1)], 0); arm = np.interp(s, T["s"], T["armco_r"])
g = (b["lead_grass_f"] + b["lead_grass_r"]) > .5
if g.any(): print("grass t %.2f-%.2f s (%.2f s), lead s %.0f-%.0f | front %.2f s rear %.2f s" % (t[g][0], t[g][-1], g.sum()*dt, s[g][0], s[g][-1], (b["lead_grass_f"] > .5).sum()*dt, (b["lead_grass_r"] > .5).sum()*dt))
print("closest to armco: %.2f m at s %.0f | lateral g range in slide %.2f..%.2f (line radius alone) | min gap centre-centre %.1f m at t %.2f" % ((arm - right).min(), s[(arm - right).argmin()], ag[(t > 10) & (t < 13)].min(), ag[(t > 10) & (t < 13)].max(), b["dist"].min(), t[b["dist"].argmin()]))
print("roll %.1f..%.1f deg, heave %.0f..%.0f mm rel to wheels" % (np.degrees(b["lead_roll"]).min(), np.degrees(b["lead_roll"]).max(), 1000*(b["lead_z"] + b["lead_heave"] - b["lead_wz"]).min(), 1000*(b["lead_z"] + b["lead_heave"] - b["lead_wz"]).max()))
