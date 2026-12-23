import laspy, numpy as np, os, sys
G = os.path.expanduser("~/ring/geo")
for t in ("352_5580", "352_5581"):
    with laspy.open(f"{G}/las_{t}.laz") as f:
        h = f.header; print(t, "pts", h.point_count, "fmt", h.point_format.id, "min", h.mins, "max", h.maxs, "dims", list(h.point_format.dimension_names))
        n = 0; cl = {}; first = None
        for c in f.chunk_iterator(4_000_000):
            u, k = np.unique(np.asarray(c.classification), return_counts=True)
            for a, b in zip(u, k): cl[int(a)] = cl.get(int(a), 0) + int(b)
            if first is None: first = c; print(" intensity pct", np.percentile(np.asarray(c.intensity), [1, 25, 50, 75, 99]), "returns", np.unique(np.asarray(c.number_of_returns)), "gps", np.asarray(c.gps_time)[:2] if "gps_time" in h.point_format.dimension_names else None)
        print(" classes", cl)
