"""Finishing pass over the simulated cloth, identical for the still and for every baked frame: soft directed folds of a worn sleeve, the sleeve fills the glove cuff,
and nothing of the suit is left inside seat, head restraint or webbing.
python driver_finish.py driver/drape.npz -> writes the finished cloth into the same file (key Xf)"""
import sys
import numpy as np
from driver_rig import LT0, SC


def lap(F, n):
    from scipy.sparse import coo_matrix, diags
    i, j = np.r_[F[:, 0], F[:, 1], F[:, 2]], np.r_[F[:, 1], F[:, 2], F[:, 0]]
    A = coo_matrix((np.ones(len(i) * 2, np.float32), (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
    A.data[:] = 1
    return (diags(1 / np.asarray(A.sum(1)).ravel()) @ A).astype(np.float32).tocsr()


SLEEVE_END = LT0 - (.050 if __import__("os").path.exists("driver/wrist_path.npz") else .036)      # pattern coordinate where the sleeve is cut: 50 mm inside the glove cuff


def visible_faces(g):
    """the last piece of the sleeve inside the glove is left out of the delivered mesh"""
    S, r = g["S"], g["reg"]
    end = ((r == 2) | (r == 3)) & (S > SLEEVE_END)
    return ~end[g["F"]].any(1)


class Finish:
    def __init__(s, g, fold=1.0):
        import driver_fit as FT
        import driver_folds
        import driver_hand as HD
        from driver_contact import Mesh
        s.g, s.F = g, g["F"]
        s.L = lap(s.F, len(g["X"]))
        s.h = driver_folds.heights(g) * fold
        s.hans = Mesh(*FT.hans_mesh(), True)
        q = np.load("driver/seat.npz")
        s.seat = Mesh(q["V"], q["F"], True)
        s.slo, s.shi = q["V"].min(0) - .01, q["V"].max(0) + .01
        s.rad, s.hem = HD.cuff()
        s.hem += .0025 if HD.path() is not None else 0         # the rolled edge of the gauntlet stands 2 mm over
        s.hand = None                                          # with these gloves: hand frames of this frame, the gauntlet is not round
        s.arm = (g["reg"] == 2) | (g["reg"] == 3)
        from driver_head import Head
        s.collar = (g["reg"] < 2) & (Head.polar(np.load("driver/garment.npz")["X"].astype(float))[1] > -.0125)      # what disappears in the fold-over collar
        s.strap = {}
        s.torso = g["reg"] < 2
        cab, s.cab = np.load("driver/collide.npz"), []
        for part, lo, hi, want in (("door", (-.80, -.10, .30), (-.55, .50, .85), (1.0, 0, 0)), ("console", (-.175, -.06, .05), (.12, .85, .62), (-1.0, 0, .35))):
            cv, cf = cab[part + "_V"].astype(float), cab[part + "_F"]
            cc = cv[cf].mean(1)
            u, i = np.unique(cf[((cc > lo) & (cc < hi)).all(1)], return_inverse=True)
            cv, cf = cv[u], i.reshape(-1, 3)
            nn = np.cross(cv[cf[:, 1]] - cv[cf[:, 0]], cv[cf[:, 2]] - cv[cf[:, 0]])
            nn *= np.where(nn @ np.array(want) < 0, -1, 1)[:, None]      # faces look into the cabin
            s.cab.append((Mesh(cv, cf, False), nn / (np.linalg.norm(nn, axis=1, keepdims=True) + 1e-12), np.array(lo) - .02, np.array(hi) + .02))

    def normals(s, X, it=4):
        F = s.F
        fn = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
        N = np.zeros_like(X)
        for k in range(3):
            for a in range(3):
                N[:, a] += np.bincount(F[:, k], fn[:, a], len(X))
        for _ in range(it):
            N = .4 * N + .6 * (s.L @ N)
        return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-15)

    def calm(s, X, it=5):
        """takes out creases shorter than about 12 mm (three layers of aramid cannot make them) and leaves the large folds: smoothing without shrinking"""
        for k in range(it * 2):
            X = X + (.55 if k % 2 == 0 else -.575) * (s.L @ X - X)
        return X

    def unhook(s, X):
        """the slack under the armpits must not hang on the lips of the thigh bolsters: lifted off them, out of sight"""
        from driver_pose import X0
        from driver_head import sst
        q = np.abs(X[:, 0] - X0)
        w = sst(.160, .186, q) * sst(-.05, -.02, X[:, 1]) * sst(.135, .10, X[:, 1]) * (s.g["reg"] < 4)
        X = X.copy()
        X[:, 2] += w * np.maximum(.428 - X[:, 2], 0) * .82
        return X

    def soft(s, X, n, a=.6):
        for _ in range(n):
            X = X + a * (s.L @ X - X)
        return X

    def onarm(s, Y, body):
        """the sleeve round the right elbow as it lies on the arm without doubling over. Two rings of cloth stay where the simulation has them (Y); between them the cloth is
        spread over the skin, and the length that is left over is taken up in the crook, before the lettering begins"""
        from scipy.spatial import Delaunay, cKDTree
        if not hasattr(s, "ob"):
            from driver_contact import Mesh
            g = np.load("driver/garment.npz")
            S, P = g["S"], (np.degrees(g["PH"]) + 180) % 360 - 180
            i = np.where((g["reg"] == 2) & (S > .10) & (S < .47))[0]
            V, F, X = g["body"].astype(float), g["bodyF"], g["X"][i].astype(float)
            d, q, k = Mesh(V, F, False).dist(X, .08)
            a, b, c = (V[F[k, j]] for j in range(3))
            u, v, w = b - a, c - a, q - a
            d00, d01, d11, d20, d21 = ((x * y).sum(1) for x, y in ((u, u), (u, v), (v, v), (w, u), (w, v)))
            e = d00 * d11 - d01 * d01 + 1e-18
            m, n = (d11 * d20 - d01 * d21) / e, (d00 * d21 - d01 * d20) / e
            si, pi = np.arange(.11, .4601, .002), np.arange(-180, 180, 5.0)      # the arm as a regular grid of pattern coordinates
            sc = np.array([1000, .85])
            pt = np.concatenate([np.c_[S[i], P[i] + t] for t in (-360, 0, 360)]) * sc
            keep = np.abs(pt[:, 1]) < 200 * .85
            D = Delaunay(pt[keep])
            gr = np.stack(np.meshgrid(si, pi, indexing="ij"), -1).reshape(-1, 2) * sc
            f = np.maximum(D.find_simplex(gr), 0)
            T = D.transform[f]
            bc = np.einsum("nij,nj->ni", T[:, :2], gr - T[:, 2])
            gi = np.tile(np.arange(len(i)), 3)[keep][D.simplices[f]]
            s.ob = (i, F, k, np.stack([1 - m - n, m, n], 1), np.clip(np.abs(d), .0075, .0135), si, pi, gi, np.c_[bc, 1 - bc.sum(1)], S[i], P[i])
        i, F, k, b, o, si, pi, gi, gw, S, P = s.ob
        N = np.zeros_like(body)
        fn = np.cross(body[F[:, 1]] - body[F[:, 0]], body[F[:, 2]] - body[F[:, 0]])
        for j in range(3):
            for a in range(3):
                N[:, a] += np.bincount(F[:, j], fn[:, a], len(body))
        N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-15
        f = F[k]
        n = (N[f] * b[..., None]).sum(1)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-15
        q = (body[f] * b[..., None]).sum(1) + n * o[:, None]
        G = (q[gi] * gw[..., None]).sum(1).reshape(len(si), len(pi), 3)
        for _ in range(20):
            G[1:-1] = .4 * G[1:-1] + .15 * (G[:-2] + G[2:] + np.roll(G, 1, 1)[1:-1] + np.roll(G, -1, 1)[1:-1])
        # inside of the bend: the skin folds in there and a layer at a constant distance would double over, so the cloth bridges the crook
        a0, a1 = np.searchsorted(si, (.230, .325))
        ch = np.linalg.norm(G[a1] - G[a0], axis=1)
        ch = np.clip((.62 - (ch - ch.min()) / (np.ptp(ch) + 1e-9)) / .37, 0, 1)
        sm = lambda a, b, x: np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1))
        w = (sm(.200, .240, si) * sm(.360, .315, si))[:, None] * sm(0, 1, ch)[None]
        for _ in range(110):
            G[1:-1] += (.5 * w[1:-1])[..., None] * (.5 * (G[:-2] + G[2:]) - G[1:-1])
        for _ in range(6):
            G[1:-1] = .4 * G[1:-1] + .15 * (G[:-2] + G[2:] + np.roll(G, 1, 1)[1:-1] + np.roll(G, -1, 1)[1:-1])
        H = lambda p: np.stack([np.ones_like(p), np.cos(p), np.sin(p), np.cos(2 * p), np.sin(2 * p)], 1)
        pr = np.radians(P)

        def ring(a, lo, hi):
            """how far the cloth of pattern line a has slid along and round the arm (smooth over the angle)"""
            m = np.abs(S - a) < .012
            r0, r1 = np.searchsorted(si, (lo, hi))
            dd, j = cKDTree(G[r0:r1].reshape(-1, 3)).query(Y[i[m]])
            ds, dp = si[r0 + j // len(pi)] - S[m], (pi[j % len(pi)] - P[m] + 180) % 360 - 180
            w = 1 / (1 + (dd / .015) ** 2)
            A = H(pr[m]) * w[:, None]
            c = np.linalg.solve(A.T @ A + 1e-3 * len(A) * np.diag([0, 1, 1, 4, 4]), A.T @ (np.stack([ds, dp], 1) * w[:, None]))
            return H(pr) @ c
        S0, SC, S1 = .150, .287, .372
        r0, r1 = ring(S0, .13, .25), ring(S1, .28, .44)
        s.slide = (r0, r1)
        sb0, sbc = S0 + r0[:, 0], SC + r1[:, 0]
        sbc = np.maximum(sbc, sb0 + .30 * (SC - S0))
        t = np.clip((S - S0) / (SC - S0), 0, 1)
        t2 = np.clip((S - SC) / (S1 - SC), 0, 1)
        sb = np.where(S < S0, S + r0[:, 0], np.where(S < SC, sb0 + (sbc - sb0) * t, sbc + (S1 + r1[:, 0] - sbc) * t2 + np.maximum(S - S1, 0)))
        pb = P + r0[:, 1] + (r1[:, 1] - r0[:, 1]) * np.clip((S - S0) / (S1 - S0), 0, 1)
        x = np.clip((sb - si[0]) / (si[1] - si[0]), 0, len(si) - 1.001)
        y = ((pb + 180) % 360) / 5
        x0, y0 = x.astype(int), y.astype(int) % len(pi)
        fx, fy = (x - x0)[:, None], (y - np.floor(y))[:, None]
        y1 = (y0 + 1) % len(pi)
        return i, (G[x0, y0] * (1 - fy) + G[x0, y1] * fy) * (1 - fx) + (G[x0 + 1, y0] * (1 - fy) + G[x0 + 1, y1] * fy) * fx

    def tame(s, X, body=None):
        """where the cloth of the simulation doubles over (outside of the right elbow) or crumbles into lumps (left forearm, rings at the right cuff) only a few millimetres of it stay on a smooth round shape"""
        if not hasattr(s, "tw"):
            from driver_head import sst
            from driver_rig import LA0
            S, P, r = s.g["S"], (np.degrees(s.g["PH"]) + 180) % 360 - 180, s.g["reg"]
            e = (r == 2) * sst(.215, .256, S) * sst(.395, .350, S) * sst(-125, -92, P) * sst(88, 56, P)
            l = (r == 3) * sst(LA0 + .015, LA0 + .050, S) * sst(LT0 - .066, LT0 - .088, S)
            c = (r == 2) * sst(LT0 - .185, LT0 - .150, S) * sst(LT0 - .066, LT0 - .088, S)
            s.tw = np.maximum.reduce([e, l, .85 * c])[:, None]
            s.ta = np.where(e > l, .0050, .0022)[:, None]
            s.ew = (r == 2) * sst(.112, .155, S) * sst(.380, .330, S)
            s.eh = (r == 2) * sst(.262, .170, S)
        X0 = X
        Y = s.soft(X, 46)
        d = X - Y
        m = np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
        d *= s.ta * np.tanh(m / s.ta) / m
        X = X + s.tw * (Y + d - X)
        if body is not None:                                   # round the elbow: back onto the arm, one short crease in the crook is left to the directed folds
            i, q = s.onarm(Y, np.asarray(body, float))
            Z = X.copy()
            Z[i] = q
            Z = np.where((s.ew > 0)[:, None], Z, X)
            for _ in range(10):
                Z = np.where((s.ew > 0)[:, None], Z + .6 * (s.L @ Z - Z), X)
            n = s.normals(Z, 3)                                # what the simulation raised on the upper arm stays as height over the arm; nothing doubles over
            h = (.0065 * np.tanh(((X0 - Z) * n).sum(1) / .0065) * s.eh)[:, None]
            X = X + s.ew[:, None] * (Z + n * s.soft(h, 6) - X)
        return X

    def hems(s, X, E, W):
        """just behind the gauntlets the sleeve is held all round: no fold doubles over there. Along the last centimetres before the hem it is a clean, slightly oval tube fitted through what the
        simulation left (place along the arm, angle and radius as smooth functions of the pattern coordinates)"""
        import driver_hand as HD
        from driver_folds import HM
        from driver_head import sst
        S, P, r = s.g["S"], s.g["PH"], s.g["reg"]
        X = X.copy()
        for sd, rg, lo in (("R", 2, .062), ("L", 3, .085)):
            m = np.where((r == rg) & (S > HM - lo - .030))[0]
            u = np.where((r == rg) & (S > HM - lo - .012) & (S < HM + .030))[0]
            a = (E[sd] - W[sd]) / np.linalg.norm(E[sd] - W[sd])
            _, t, ph, rr = HD.around(X[u], W[sd], a)
            sg = 1 if np.abs(np.exp(1j * (ph - P[u])).mean()) > np.abs(np.exp(1j * (ph + P[u])).mean()) else -1
            o = np.angle(np.exp(1j * (ph - sg * P[u])).mean())
            dl = np.angle(np.exp(1j * (ph - sg * P[u] - o)))
            B = lambda i: np.stack([f * q for q in (np.ones(len(i)), (S[i] - HM) / .05, ((S[i] - HM) / .05) ** 2) for f in (np.ones(len(i)), np.cos(P[i]), np.sin(P[i]), np.cos(2 * P[i]), np.sin(2 * P[i]))], 1)
            A, w = B(u), np.ones(len(u))
            Y = np.stack([t, dl, rr], 1)
            reg = 1e-3 * len(u) * np.diag(np.tile([0, 1, 1, 3, 3], 3) + np.repeat([0, 0, 1], 5))
            for _ in range(4):                                 # points deep in a fold count little
                c = np.linalg.solve((A * w[:, None]).T @ A + reg, (A * w[:, None]).T @ Y)
                e = Y - A @ c
                w = 1 / (1 + (np.minimum(e[:, 2], 0) / .003) ** 2 + (e[:, 0] / .012) ** 2)
            q = B(m) @ c
            e1 = np.cross(a, [0, 0, 1.0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(a, e1)
            f = sg * P[m] + o + q[:, 1]
            Z = W[sd] + a * q[:, :1] + (e1 * np.cos(f)[:, None] + e2 * np.sin(f)[:, None]) * np.maximum(q[:, 2:], .027)
            k = sst(HM - lo - .030, HM - lo + .012, S[m])[:, None]
            X[m] += k * (Z - X[m])
        return X

    def tips(s, X):
        """three quilted layers never come to a point: only the very tip of the elbow, where the fold of the crook runs out, is rounded"""
        if not hasattr(s, "ew2"):
            from driver_head import sst
            from driver_rig import LA0
            S, P, r = s.g["S"], (np.degrees(s.g["PH"]) + 180) % 360 - 180, s.g["reg"]
            q = np.abs((P + 28 + 180) % 360 - 180)
            s.ew2 = (((r == 2) | (r == 3)) * sst(LA0 - .046, LA0 - .020, S) * sst(LA0 + .034, LA0 + .010, S) * sst(62, 28, q))[:, None]
        Y = X
        for _ in range(26):
            Y = Y + .6 * s.ew2 * (s.L @ Y - Y)
        return Y + s.normals(Y, 6) * .0025 * s.ew2

    def crisp(s, X):
        """woven aramid has narrow ridges and broad flat valleys: raises what is convex between about 12 and 60 mm, fills the hollows between"""
        if not hasattr(s, "cw"):
            import os
            from driver_head import sst
            S, r = s.g["S"], s.g["reg"]
            a = (r == 2) | (r == 3)
            w = np.where(a, sst(.040, .072, S) * sst(LT0 - .078, LT0 - .098, S), np.where(r > 3, .85 * sst(-.02, .03, S), .8))
            if os.path.exists("driver/cap_mask.npy"):
                w = w * (1 - np.load("driver/cap_mask.npy"))
            s.cw = w * ~s.collar
        A = s.soft(X, 10)
        B = s.soft(A, 26)
        N = s.normals(A, 3)
        h, k = ((X - A) * N).sum(1), ((A - B) * N).sum(1)
        g = s.soft((1.25 * np.maximum(h, 0) + .60 * np.maximum(k, 0) + .60 * np.maximum(-k, 0))[:, None], 1)[:, 0]
        return X + N * (.0070 * np.tanh(g / .0070) * s.cw)[:, None]

    def cuffs(s, X, E, W):
        """inside the glove cuff the sleeve lies against it all round; just behind the hem it leaves it in a soft roll"""
        import driver_hand as HD
        for sd, r in (("R", 2), ("L", 3)):
            m = np.where((s.g["reg"] == r) & (s.g["S"] > LT0 - .17))[0]
            a = (E[sd] - W[sd]) / np.linalg.norm(E[sd] - W[sd])
            v, t, ph, rr = HD.around(X[m], W[sd], a) if s.hand is None else HD.around_hand(X[m], W[sd], a, s.hand[sd])
            R = s.rad(t, ph) - .0008
            R = np.where(t < .060, np.minimum(R, np.interp(t, [0, .036, .060], [.024, .028, .0335])), R)      # hidden end: well inside the cuff
            k = np.interp(t, [-.02, .0, s.hem + .002, s.hem + .030], [1, 1, 1, 0])
            k = k * k * (3 - 2 * k)
            fill = np.where(t < s.hem + .004, R, R + .0035 * np.sin(np.clip((t - s.hem) / .026, 0, 1) * np.pi))
            r2 = rr * (1 - k) + np.where(t < s.hem, fill, np.maximum(fill, np.minimum(rr, fill + .012))) * k
            r2 = np.where(t < s.hem - .001, np.minimum(r2, R), r2)
            X[m] += v / rr[:, None] * (r2 - rr)[:, None]
        return X

    def lift(s, X):
        """the slack under the right sleeve lies on the console, never in it"""
        m = s.cab[1][0]
        ix = np.where((s.g["reg"] == 2) & (s.g["S"] > .05) & (X[:, 0] > -.17) & (X[:, 0] < .10) & (X[:, 2] < .56))[0]
        if not len(ix):
            return X
        t = m.cross(X[ix], X[ix] + [0, 0, .10])
        k = t >= 0
        if not k.any():
            return X
        P = np.zeros_like(X)
        P[ix[k], 2] = t[k] + .0012
        b, Q = P[:, 2] > 0, P.copy()
        for _ in range(12):
            Q = np.where(b[:, None], P, .90 * (s.L @ Q))
        return X + Q

    def strapped(s, X, belts, passes=4, near=(.012, .026)):
        """near: cloth up to the first height over a lap belt is drawn down beneath it, cloth higher than the second bulges over the belt and hides it, as a stiff suit does; decided once, in the first pass"""
        w = {}
        for _ in range(passes):
            X = s.strap_pass(X, belts, w, near)
        return X

    def strap_pass(s, X, belts, wt, near):
        """lap belts lie on the cloth: whatever billows over them is drawn down beneath, with a soft dent on both sides"""
        from driver_contact import Mesh
        import driver_belts as BL
        P = np.zeros_like(X)
        for nm, G in belts.items():
            if nm.startswith("sho"):
                continue
            rm = .065 if nm.startswith("lap") else .040
            v, f = BL.tri(G)
            if nm not in s.strap:
                s.strap[nm] = Mesh(v, f, False)
            else:
                s.strap[nm].move(v)
            ix = np.where(((X > v.min(0) - .065) & (X < v.max(0) + .065)).all(1) & ~s.arm)[0]
            d, q, fc = s.strap[nm].dist(X[ix], rm)
            nn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
            nn /= np.linalg.norm(nn, axis=1, keepdims=True)
            n = nn[np.maximum(fc, 0)]
            h = ((X[ix] - q) * n).sum(1)
            over = (fc >= 0) & (np.abs(d) < rm) & (h > -.0018) & (np.abs(h) > .8 * np.abs(d))
            if nm.startswith("lap"):
                if nm not in wt:
                    u = np.clip((h - near[0]) / (near[1] - near[0]), 0, 1)
                    wt[nm] = np.ones(len(X))
                    wt[nm][ix] = 1 - u * u * (3 - 2 * u)
                over = over * wt[nm][ix]
            q = -n * (h + .0020)[:, None] * over[:, None]
            more = np.linalg.norm(q, axis=1) > np.linalg.norm(P[ix], axis=1)      # where two straps meet the deeper one counts
            P[ix[more]] = q[more]
        m, Q = np.linalg.norm(P, axis=1) > 0, P.copy()
        for _ in range(16):
            Q = np.where(m[:, None], P, .93 * (s.L @ Q))
        Y = Q                                                   # slack that would have to come down a long way goes down as a whole: neighbours never part
        for _ in range(40):
            Y = .4 * Y + .6 * (s.L @ Y)
        w = np.clip((np.linalg.norm(Q, axis=1) - .007) / .010, 0, 1)[:, None]
        for _ in range(8):
            w = np.maximum(w, .85 * (s.L @ w))
        return X + Q + w * (Y - Q)

    def under(s, X, hansM):
        """cloth that has slipped on top of a pad of the head restraint goes back beneath it"""
        z = np.array([0, 0, 1.0])
        Y = (X - hansM[:, 3]) @ hansM[:, :3]
        ix = np.where(s.torso & (np.abs(Y) < .2).all(1) & (np.abs(Y[:, 0]) > .060) & (np.abs(Y[:, 0]) < .138) & (Y[:, 1] > -.055) & (Y[:, 1] < .155))[0]
        up, dn = s.hans.cross(Y[ix], Y[ix] + .08 * z), s.hans.cross(Y[ix], Y[ix] - .05 * z)
        on = (up < 0) & (dn >= 0)
        if not on.any():
            return X
        ix, dn = ix[on], dn[on]
        Z = Y[ix] - (dn + .0004)[:, None] * z
        th = np.maximum(s.hans.cross(Z, Z - .05 * z), 0)
        P = np.zeros_like(X)
        P[ix] = -(dn + th + .0016)[:, None] * hansM[:, 2]
        m, Q = np.linalg.norm(P, axis=1) > 0, P.copy()
        for _ in range(6):
            Q = np.where(m[:, None], P, .80 * (s.L @ Q))
        return X + Q

    def clear(s, X, hansM, belts, it=4, rep=None):
        from driver_contact import Mesh
        import driver_belts as BL
        for k in range(it):
            P = np.zeros_like(X)

            def push(ix, d, q, gap, out=True):
                b = d < gap
                if b.any():
                    n = (X[ix[b]] - q[b]) * np.sign(d[b])[:, None]
                    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
                    P[ix[b]] += n * ((gap if np.isscalar(gap) else gap[b]) - d[b])[:, None]
                return int(b.sum())
            Y = (X - hansM[:, 3]) @ hansM[:, :3]
            ix = np.where((np.abs(Y) < .20).all(1) & ~s.collar & ~(s.arm & (s.g["S"] > .10)))[0]
            d, q, _ = s.hans.dist(Y[ix], .02)
            if not hasattr(s, "hgap"):                          # under the pads of the restraint there has to be room for the shoulder cap that is sewn on top of the cloth
                import os
                s.hgap = .0010 + (.0056 * np.load("driver/cap_mask.npy") if os.path.exists("driver/cap_mask.npy") else np.zeros(len(X)))
            push(ix, d, q @ hansM[:, :3].T + hansM[:, 3], s.hgap[ix])
            ix = np.where(((X > s.slo) & (X < s.shi)).all(1))[0]
            d, q, _ = s.seat.dist(X[ix], .02)
            push(ix, d, q, .0006)
            for m, nn, lo, hi in s.cab:                        # console and door card
                ix = np.where(((X > lo) & (X < hi)).all(1))[0]
                if len(ix):
                    d, q, fc = m.dist(X[ix], .028)
                    n = nn[np.maximum(fc, 0)]
                    h = ((X[ix] - q) * n).sum(1)
                    b = (fc >= 0) & (np.abs(d) < .028) & (h < .0008) & (np.abs(h) > .7 * np.abs(d))
                    P[ix[b]] += n[b] * (.0008 - h[b])[:, None]
            for nm, G in belts.items():
                if nm.startswith("sub"):
                    continue
                v, f = BL.tri(G)
                if nm not in s.strap:
                    s.strap[nm] = Mesh(v, f, False)
                else:
                    s.strap[nm].move(v)
                c = ((X > v.min(0) - .012) & (X < v.max(0) + .012)).all(1) & ~s.arm
                ix = np.where(c)[0]
                d, q, fc = s.strap[nm].dist(X[ix], .02)
                nn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
                nn /= np.linalg.norm(nn, axis=1, keepdims=True)
                n = nn[np.maximum(fc, 0)]
                h = ((X[ix] - q) * n).sum(1)                  # height over the middle of the webbing, + = outside
                over = (fc >= 0) & (np.abs(d) < .019) & (h > -.0016) & (np.abs(h) > .75 * np.abs(d))
                P[ix[over]] -= n[over] * (h[over] + .0016)[:, None]
            l = np.linalg.norm(P, axis=1)
            if rep is not None and k == 0:
                rep.append((float(l.max() * 1000), int((l > .001).sum())))
            if l.max() < 1e-4:
                break
            Q = P.copy()
            for _ in range(2):                                 # neighbours come along so that no spike remains
                Q = np.where(l[:, None] > 0, P, .85 * (s.L @ Q))
            X = X + Q
        return X

    def touch(s, X, E, W, hansM, belts):
        """second, light pass after the corrections have been smoothed in time"""
        X = s.lift(s.strapped(s.under(np.asarray(X, float), hansM), belts, 2, (.0005, .003)))
        return s.cuffs(s.lift(s.clear(X, hansM, belts, it=4)), E, W)

    live = None                                                # driver_folds.Living during the bake

    def __call__(s, X, E, W, hansM, belts, ay=0.0, wob=0.0, rep=None, frame=None, body=None):
        X = s.hems(s.calm(np.asarray(X, float)), E, W)
        h = s.h if s.live is None or frame is None else s.live(frame)
        X = s.tips(X + s.normals(X, 12) * h[:, None])
        X = s.cuffs(X, E, W)
        X = s.lift(s.unhook(X))
        X = s.strapped(X, belts)
        X = s.under(X, hansM)
        X = s.clear(X, hansM, belts, rep=rep)
        X = s.under(X, hansM)
        return s.cuffs(X, E, W)


if __name__ == "__main__":
    import driver_fit as FT
    import driver_sim as DS
    d = dict(np.load(sys.argv[1]))
    g = DS.garment()
    T, Q = DS.target_pose()
    b = np.load("driver/belts.npz")
    fin = Finish(g)
    X = d["X"].astype(float)
    for _ in range(2):
        X = .5 * X + .5 * (fin.L @ X)
    rep = []
    d["Xf"] = fin(X, {s: Q[f"elb.{s}"] for s in "RL"}, {s: Q[f"wri.{s}"] for s in "RL"}, FT.hans_xf(), {k[5:]: b[k] for k in b.files if k.startswith("grid_")}, rep=rep).astype(np.float32)
    print("finish: worst push mm, verts moved over 1 mm", rep, "faces kept", int(visible_faces(g).sum()), "of", len(g["F"]))
    np.savez(sys.argv[1], **d)
