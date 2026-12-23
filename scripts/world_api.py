"""Query the surveyed road. numpy only; usable inside Blender. World frame = UTM32N - (352500, 5580800, 450).
   t = Track(); loc, fwd, left, up = t.frame(s, d)   # d = metres left(+)/right(-) of the road centre, sits on the banked + crowned surface"""
import numpy as np, os
class Track:
    def __init__(self, f="~/ring/geo/track.npz"):
        self.k = dict(np.load(os.path.expanduser(f)))
    def __getitem__(self, n): return self.k[n]
    def at(self, name, s): return np.interp(s, self.k["s"], self.k[name])
    def z(self, s, d=0.0, level="z"):          # level: z_smooth (10 m), z (3.5 m, default), z_fine (~1.3 m, real bumps for suspension)
        return self.at(level, s) + d * np.tan(self.at("bank", s)) + self.at("crown", s) * np.square(d)
    def frame(self, s, d=0.0, level="z"):
        s = np.asarray(s, float); h = np.interp(s, self.k["s"], self.k["heading"]); c, n = np.cos(h), np.sin(h)
        loc = np.stack([self.at("x", s) - n * d, self.at("y", s) + c * d, self.z(s, d, level)], -1)
        e = .5; gx = (self.z(s + e, d, level) - self.z(s - e, d, level)) / (2 * e); gy = np.tan(self.at("bank", s)) + 2 * self.at("crown", s) * d
        f = np.stack([c, n, gx], -1); f /= np.linalg.norm(f, axis=-1, keepdims=True); l = np.stack([-n, c, gy], -1); u = np.cross(f, l); u /= np.linalg.norm(u, axis=-1, keepdims=True); l = np.cross(u, f)
        return loc, f, l, u
    def kerb(self, s, side):                   # True where a kerb runs along that side ("L"/"R")
        return np.any([(a == side) & (s >= b) & (s <= c) for a, b, c in zip(self.k["kerb_side"], self.k["kerb_s0"], self.k["kerb_s1"])], axis=0)
if __name__ == "__main__":
    t = Track(); print({k: (v.shape, v.dtype) for k, v in t.k.items()}); print(t.frame(4030.0, 1.0)); print("kerbs", list(zip(t["kerb_side"], t["kerb_s0"], t["kerb_s1"])))
