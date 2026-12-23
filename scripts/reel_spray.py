"""Tyre mist for cameras outside the car: the film's mist (world_spray.py) in a much larger box that fades out softly on every side, and the same for OUR car, which the film camera never sees from behind.
-> out/spray_reel/ (in the Porsche's frame), out/spray_reel_ego/ (in our car's frame), each s_####.vdb + meta.json.  blender -b --factory-startup -P reel_spray.py -- car=lead|ego part=0/8"""
import os, sys
a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--") + 1:] if "=" in q); car = a.get("car", "lead"); src = open(os.path.expanduser("~/ring/scripts/world_spray.py")).read()
def rep(x, y):
    global src
    assert src.count(x) == 1, (src.count(x), x[:70]); src = src.replace(x, y)
rep('"out/spray_r3")', '"%s")' % ("out/spray_reel" if car == "lead" else "out/spray_reel_ego"))
rep("vx = .08; lo = np.array([-2.08, -9.6, -.04]); hi = np.array([2.08, 1.6, 1.56])", "vx = .10; lo = np.array([-4.0, -21.0, -.05]); hi = np.array([4.0, 2.0, 2.75])")
rep("P_ = (64, 256, 32)", "P_ = (96, 320, 32)"); rep(".16 * np.exp(-d / 6.)", ".17 * np.exp(-d / 6.5)")
rep("* ss((Y_ - lo[1]) / 1.5) * ss((hi[2] - Z) / .3); D[D < .008] = 0", "* ss((Y_ - lo[1]) / 9.) * ss((hi[2] - Z) / 1.2) * ss((4.0 - np.abs(X)) / 1.6); D[D < .002] = 0")
if car == "lead": rep("ss((ly - 2.45) / .45)])", "ss((ly - 2.45) / .45), ss((-2.6 - ly) / .8)])")
else:
    src = src.replace('A["lead_v"]', 'A["ego_v"]' if False else 'EV').replace('w_["lead_film"]', 'w_["ego_film"]').replace('w_["lead_puddle_" + s]', 'w_["ego_puddle"]').replace('A["lead_x"]', 'A["ego_x"]').replace('A["lead_y"]', 'A["ego_y"]').replace('A["lead_yaw"]', 'A["ego_yaw"]').replace('float(A["lead_grass_f"][i])', '0.').replace('float(A["lead_grass_r"][i])', '0.').replace("(-1.225, .80, 1.0), (1.225, .80, .30)", "(-1.35, .84, 1.0), (1.35, .84, .30)")
    rep('t = A["t"];', 't = A["t"]; EV = np.hypot(np.gradient(A["ego_x"], t), np.gradient(A["ego_y"], t));')
    i = src.index("    dx, dy = A["); j = src.index("D = D * np.maximum.reduce("); k = src.index("* ss((Y_ - lo[1])", j); src = src[:i] + "    D = D " + src[k:]      # its own mist starts at its own tyres: nothing to cut out
exec(compile(src, "reel_spray", "exec"))
