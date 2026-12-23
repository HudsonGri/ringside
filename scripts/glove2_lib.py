"""Glove version 2: coordinates of the fist round the rim. Wheel frame (x right, y up the rim, z towards the driver), metres in, millimetres out for y and r."""
import numpy as np
from scipy.interpolate import PchipInterpolator
AN, RC, ZC = np.radians(4.0), .1493, -.0052                      # where the wrapped scan holds its bar
def torus(P, rc=RC, zc=ZC, an=AN):
    """-> th (degrees round the bar, 0 = towards the driver, -90 outside, -180 behind), y (mm along the bar, up +), r (mm from its axis)"""
    al = np.arctan2(P[..., 1], P[..., 0]) - an; rad = np.hypot(P[..., 0], P[..., 1]) - rc; dz = P[..., 2] - zc; return np.degrees(np.arctan2(-rad, dz)), al*rc*1000, np.hypot(rad, dz)*1000
def untorus(th, y, r, rc=RC, zc=ZC, an=AN):
    t = np.radians(th); al = an + np.asarray(y)/1000/rc; rad = -np.sin(t)*r/1000; q = rc + rad; return np.stack([q*np.cos(al), q*np.sin(al), zc + np.cos(t)*r/1000], -1)
def curve(pts): p = np.array(sorted(map(tuple, pts)), float); f = PchipInterpolator(p[:, 0], p[:, 1], extrapolate=True); a, b = p[0, 0], p[-1, 0]; return lambda t: f(np.clip(t, a, b))
def ss(a, b, x): t = np.clip((x - a)/(b - a), 0, 1); return t*t*(3 - 2*t)
def rod(k, t): k = np.asarray(k, float)/np.linalg.norm(k); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); return np.eye(3) + np.sin(t)*K + (1 - np.cos(t))*K @ K
def shift_state(t, events, side):
    """what a hand does at the gear changes, per time t (seconds): on = off the rim and at the paddle 0..1, pull = paddle travel 0..1. The stop is reached 43 ms before the gear change, the paddle is let go 120 ms after it (same times as in the sound and the cockpit)."""
    t = np.asarray(t, float); on, pull = np.zeros_like(t), np.zeros_like(t)
    for e in events:
        if e["paddle"] != side: continue
        q = t - e["t"]; on = np.maximum(on, ss(-.42, -.19, q)*(1 - ss(.15, .48, q))); pull = np.maximum(pull, ss(-.183, -.043, q)*(1 - ss(.12, .19, q)))
    return on, pull
ROLL_SHIFT = -12.0                                                # degrees the hand rolls forward on the rim to reach the paddle
