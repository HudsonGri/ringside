"""Pure-python camera model of lib_ring.CAM (no bpy): project car-frame points to hero pixels and back-project pixels to rays."""
import math
import numpy as np
CAM = dict(pos=(0.1686, -0.1171, 0.9280), euler=(73.614, 1.685, 33.083), a1=0.0674129, a3=-9.6623e-06, sensor=36.0, W=1920, H=818)
def _R():
    x, y, z = (math.radians(a) for a in CAM["euler"])
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]); Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]); Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx
R = _R(); POS = np.array(CAM["pos"]); MM = CAM["sensor"] / CAM["W"]
def ray(px, py):
    u, v = (px - CAM["W"] / 2) * MM, (CAM["H"] / 2 - py) * MM; r = math.hypot(u, v); th = CAM["a1"] * r + CAM["a3"] * r ** 3
    d = np.array([math.sin(th) * u / r, math.sin(th) * v / r, -math.cos(th)]) if r > 1e-9 else np.array([0, 0, -1.0])
    return R @ d
def at(px, py, dist=None, x=None, y=None, z=None):
    """3D point on the pixel's ray at a distance or on an axis plane"""
    d = ray(px, py)
    if dist is None: dist = (x - POS[0]) / d[0] if x is not None else (y - POS[1]) / d[1] if y is not None else (z - POS[2]) / d[2]
    return POS + d * dist
def proj(P):
    P = np.atleast_2d(np.asarray(P, float)); d = (P - POS) @ R; d = d / np.linalg.norm(d, axis=1, keepdims=True)
    th = np.arccos(np.clip(-d[:, 2], -1, 1)); ph = np.arctan2(d[:, 1], d[:, 0]); r = th / CAM["a1"]
    for _ in range(40): r = r - (CAM["a1"] * r + CAM["a3"] * r ** 3 - th) / (CAM["a1"] + 3 * CAM["a3"] * r ** 2)
    return np.c_[CAM["W"] / 2 + r * np.cos(ph) / MM, CAM["H"] / 2 - r * np.sin(ph) / MM]
def pxsize(P):
    """metres per pixel at P"""
    return float(np.linalg.norm(np.asarray(P) - POS) * CAM["a1"] * MM)
if __name__ == "__main__":
    print("badge ->", proj([-0.3619, 0.4516, 0.7207]), "(ref 852,393)")
    for n, px, kw in (
        ("header bar L end", (745, 45), dict(y=.56)), ("header bar mid", (1250, 25), dict(y=.56)), ("header bar R", (1700, 75), dict(y=.56)), ("header bar R end", (1840, 105), dict(y=.56)),
        ("pad bottom", (680, 125), dict(x=-.47)), ("pad top", (680, 10), dict(x=-.47)), ("Aleg a", (735, 190), dict(x=-.56)), ("Aleg b", (762, 260), dict(x=-.60)), ("Aleg c", (758, 325), dict(x=-.62)),
        ("hoop tl", (150, 110), dict(dist=.45)), ("hoop l", (20, 215), dict(dist=.45)), ("hoop top", (330, 20), dict(dist=.35)),
        ("brace top", (20, 300), dict(x=-.55)), ("brace mid", (150, 480), dict(x=-.55)), ("brace end", (290, 670), dict(dist=.42)), ("bar L", (150, 742), dict(dist=.45)), ("bar mid", (600, 800), dict(dist=.40)),
        ("seat top", (250, 85), dict(dist=.5)), ("seat edge a", (300, 420), dict(dist=.4)), ("seat edge b", (450, 630), dict(dist=.38)), ("seat edge c", (640, 800), dict(dist=.40)),
        ("gopro hinge", (1700, 170), dict(y=.62)), ("gopro cam", (1696, 285), dict(y=.62)), ("box2 top", (1840, 300), dict(dist=.5)), ("box2 bot", (1820, 480), dict(dist=.5)),
        ("pseat a", (1390, 780), dict(dist=.4)), ("pseat b", (1650, 590), dict(dist=.45)), ("pseat c", (1820, 510), dict(dist=.5)), ("pseat d", (1900, 390), dict(dist=.5)),
        ("ext top", (1410, 610), dict(dist=.95)), ("ext bot", (1395, 740), dict(dist=.95)), ("laptimer", (1252, 205), dict(y=.6)), ("cable b", (1345, 500), dict(y=.55)), ("cable c", (1355, 720), dict(x=.13))):
        p = at(*px, **kw); print(f"{n:16s} px {px} -> {np.round(p, 3)} dist {np.linalg.norm(p-POS):.3f}")
