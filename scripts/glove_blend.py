"""Half way between two glove shapes: fingers can be counted, knuckles are not swollen. glove_blend.py [k=.5]  v11 + k*(v12 - v11) -> the v12 cache files (full v12 kept as *_full.pc2)"""
import os, sys, struct, numpy as np
k = float(dict(q.split("=") for q in sys.argv[1:]).get("k", .5)); C = os.path.expanduser("~/ring/out/driver_cache/")
for s in "RL":
    a, b, f = C + f"v11/DRV_Glove_{s}.pc2", C + f"v12/DRV_Glove_{s}_full.pc2", C + f"v12/DRV_Glove_{s}.pc2"
    if not os.path.exists(b): os.rename(f, b)
    ha, hb = open(a, "rb").read(32), open(b, "rb").read(32); assert ha == hb, (ha, hb); A, B = np.memmap(a, np.float32, "r", 32), np.memmap(b, np.float32, "r", 32); assert A.shape == B.shape; d = float(np.abs(A[::997] - B[::997]).max())
    if os.path.exists(f): os.remove(f)
    with open(f, "wb") as o:
        o.write(ha)
        for i in range(0, len(A), 30000000): o.write((A[i:i+30000000]*(1 - k) + B[i:i+30000000]*k).astype(np.float32).tobytes())
    print(s, "points", struct.unpack("<i", ha[16:20])[0], "largest difference mm", round(d*1000, 1), os.path.getsize(f) == os.path.getsize(a))
