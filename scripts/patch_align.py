"""Finds where a cropped detail render sits in the full frame: patch_align.py FULL.exr PATCH.exr X Y  -> best offset and what differs (venv)"""
import sys, os, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import grade
a, b = grade.read(sys.argv[1])[0], grade.read(sys.argv[2])[0]; X, Y = int(sys.argv[3]), int(sys.argv[4]); h, w = b.shape[:2]; L = lambda q: np.log2(np.maximum(q @ grade.Y, 0) + 2e-3); lb = L(b); best = []
for dy in range(-3, 4):
    for dx in range(-3, 4):
        y, x = Y + dy, X + dx
        if y < 0 or x < 0 or y + h > a.shape[0] or x + w > a.shape[1]: continue
        d = np.abs(L(a[y:y+h, x:x+w]) - lb); e = np.r_[d[:14].ravel(), d[-14:].ravel(), d[:, :14].ravel(), d[:, -14:].ravel()]; best.append((float(np.median(d) + e.mean()), x, y, float(e.mean()), float(np.median(d))))
best.sort(); print("size", w, h, "best offset", best[0][1:3], "border difference in stops", round(best[0][3], 4), "median inside", round(best[0][4], 4), "| next", best[1][:3])
