"""the driver's seat as the cockpit delivers it (driver/collide.npz, car frame) -> driver/seat.npz: shell, cushions, belt guides; the webbing behind the shell is left out.
Every part is turned so that its faces look outwards (the cloth solver and all clearance tests need a clear outside)."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import warp as wp

d = np.load("driver/collide.npz")
V, F = d["seat_V"].astype(float), d["seat_F"]
u, i = np.unique(np.round(V, 5), axis=0, return_inverse=True)       # weld split vertices
i = i.ravel()
V2 = np.zeros((len(u), 3))
np.add.at(V2, i, V)
V2 /= np.bincount(i)[:, None]
F2 = i[F]
F2 = F2[(F2[:, 0] != F2[:, 1]) & (F2[:, 1] != F2[:, 2]) & (F2[:, 2] != F2[:, 0])]
n, c = connected_components(coo_matrix((np.ones(len(F2) * 2), (np.r_[F2[:, 0], F2[:, 1]], np.r_[F2[:, 1], F2[:, 2]])), shape=(len(V2),) * 2), directed=False)
out, rep = [], []
wp.init()


@wp.kernel
def k_hits(m: wp.uint64, o: wp.array(dtype=wp.vec3), d: wp.array(dtype=wp.vec3), n: wp.array(dtype=int)):
    i = wp.tid()
    p = o[i]
    for _ in range(40):
        q = wp.mesh_query_ray(m, p, d[i], 5.0)
        if not q.result:
            break
        n[i] = n[i] + 1
        p = p + d[i] * (q.t + 1.0e-5)


for k in np.unique(c[F2[:, 0]]):
    q = V2[c == k]
    if q[:, 1].max() < -.165 and q[:, 2].max() < .815 and np.ptp(q[:, 0]) < .08:      # webbing and its tabs behind the shell
        continue
    f = F2[c[F2[:, 0]] == k]
    a, b, e = V2[f[:, 0]], V2[f[:, 1]], V2[f[:, 2]]
    nn = np.cross(b - a, e - a)
    ar = np.linalg.norm(nn, axis=1)
    nn /= ar[:, None] + 1e-15
    # parity: a ray leaving the outside of a face crosses the part an even number of times
    m = wp.Mesh(points=wp.array(V2.astype(np.float32), dtype=wp.vec3), indices=wp.array(f.astype(np.int32).ravel(), dtype=int))
    r = np.random.default_rng(0)
    pick = r.choice(len(f), 800, p=ar / ar.sum())
    o = (a + b + e)[pick] / 3 + nn[pick] * 2e-4
    dd = nn[pick] + r.normal(size=(800, 3)) * .35
    dd /= np.linalg.norm(dd, axis=1, keepdims=True)
    h = wp.zeros(800, dtype=int)
    wp.launch(k_hits, 800, [m.id, wp.array(o.astype(np.float32), dtype=wp.vec3), wp.array(dd.astype(np.float32), dtype=wp.vec3), h])
    odd = float((h.numpy() % 2 == 1).mean())
    if odd > .5:
        f = f[:, ::-1]
    out.append(f)
    rep.append((len(f), round(odd, 2)))
f = np.concatenate(out)
w, j = np.unique(f, return_inverse=True)
np.savez("driver/seat.npz", V=V2[w], F=j.reshape(-1, 3))
print("SEAT", V2[w].min(0).round(3), V2[w].max(0).round(3), len(f), "of", len(F), "faces; parts turned:", sum(o > .5 for _, o in rep), "of", len(rep), "largest parts (faces, odd share)", sorted(rep, reverse=True)[:6])
