"""What lies on glass and gloss black: one map per surface. R = film (settled dust, finger prints, wipe marks), G = single specks and hairs, B = soft light shape that the surface mirrors (drawn where it shall appear, see cockpit_cover.py).
usage: cockpit_dirt.py OUTDIR      writes cover_center.png, cover_cluster.png, cover_timer.png, panel_dirt.png. all lengths in millimetres, x to the right, y down from the top left corner"""
import sys, os, numpy as np, cv2
OUT = sys.argv[1]; R0 = np.random.default_rng(7)
def fbm(h, w, cells, octaves=4, gain=.55):
    a, k, t = np.zeros((h, w), np.float32), 1.0, 0.0
    for o in range(octaves): n = max(2, int(cells * 2 ** o)); g = R0.random((max(2, round(n * h / w)) + 1, n + 1)).astype(np.float32); a += k * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC); t += k; k *= gain
    return np.clip(a / t, 0, 1)
sst = lambda a, b, x: (lambda q: q * q * (3 - 2 * q))(np.clip((x - a) / (b - a), 0, 1))
class Sheet:
    def __init__(s, W, H, ppm): s.W, s.H, s.p = W, H, ppm; s.w, s.h = round(W * ppm), round(H * ppm); s.y, s.x = np.mgrid[0:s.h, 0:s.w].astype(np.float32) / ppm; s.film, s.speck, s.light = (np.zeros((s.h, s.w), np.float32) for _ in range(3))
    def dust(s, k, edge=.0, side="bottom"):
        n = fbm(s.h, s.w, s.W / 22, 5, .62); s.film = np.maximum(s.film, k * (.45 + 1.1 * n)); d = np.minimum(np.minimum(s.x, s.W - s.x), np.minimum(s.y, s.H - s.y)); s.film += edge * np.exp(-d / 2.2) * (.4 + 1.2 * fbm(s.h, s.w, s.W / 5, 3)) + edge * 1.3 * np.exp(-(s.H - s.y) / 5.0) * fbm(s.h, s.w, s.W / 8, 4)
    def finger(s, cx, cy, a, b, rot, k):
        """pad of a finger: oval, ridges half a millimetre apart round an off-centre core, patchy pressure"""
        c, q = np.cos(np.radians(rot)), np.sin(np.radians(rot)); X, Y = (s.x - cx) * c + (s.y - cy) * q, -(s.x - cx) * q + (s.y - cy) * c; r = np.hypot(X / a, Y / b); wob = fbm(s.h, s.w, s.W / 6, 3) - .5; m = sst(1.05, .70, r + .22 * (fbm(s.h, s.w, s.W / 4, 3) - .5)); ph = 2 * np.pi * (np.hypot(X * 1.25, Y + b * .30) + 1.7 * wob) / .55; s.film = np.maximum(s.film, k * m * (.50 + .50 * np.sin(ph)) * (.55 + .75 * fbm(s.h, s.w, s.W / 3, 3)) + .30 * k * m)
    def wipe(s, cx, cy, R, w, a0, a1, k):
        """arc left by a cloth: fine streaks along the stroke, fading at both ends"""
        r, a = np.hypot(s.x - cx, s.y - cy), np.degrees(np.arctan2(s.y - cy, s.x - cx)); line = R0.random(400).astype(np.float32); line = cv2.GaussianBlur(line[None], (0, 0), .8)[0]; u = np.clip((r - R + w / 2) / w, 0, 1); st = np.interp(u * 399, np.arange(400), line); st = np.clip((st - .48) * 5, 0, 1); s.film = np.maximum(s.film, k * st * sst(0, .12, u) * sst(1, .88, u) * sst(a0, a0 + 12, a) * sst(a1, a1 - 16, a) * (.5 + .8 * fbm(s.h, s.w, s.W / 9, 3)))
    def smear(s, cx, cy, L, w, rot, k):
        """finger that slid: a print drawn out into streaks, strong where it landed, gone where it lifted"""
        c, q = np.cos(np.radians(rot)), np.sin(np.radians(rot)); X, Y = (s.x - cx) * c + (s.y - cy) * q, -(s.x - cx) * q + (s.y - cy) * c; Y = Y + .035 * X * X / 10; line = cv2.GaussianBlur(R0.random(64).astype(np.float32)[None], (0, 0), .7)[0]; st = np.interp((Y / w + .5) * 63, np.arange(64), line); s.film = np.maximum(s.film, k * np.clip((st - .30) * 2.2, 0, 1) * sst(.55, .30, np.abs(Y) / w) * sst(-2.5, 1.5, X) * np.clip(1 - X / L, 0, 1) ** 1.3 * (.6 + .6 * fbm(s.h, s.w, s.W / 4, 3)))
    def specks(s, n, r0, r1, hairs=2):
        z = 4; im = np.zeros((s.h, s.w), np.uint8)
        for _ in range(n): cv2.circle(im, (int(R0.random() * s.w * 16), int(R0.random() ** .8 * s.h * 16)), int(max(.35, (r0 + (r1 - r0) * R0.random() ** 3) * s.p) * 16), int(255 * R0.uniform(.35, 1)), -1, cv2.LINE_AA, 4)
        for _ in range(hairs): c = R0.random(2) * (s.w, s.h); t = R0.random() * 6.28; P = [c]; [P.append(P[-1] + np.array((np.cos(t + .5 * j * R0.uniform(-1, 1)), np.sin(t + .5 * j * R0.uniform(-1, 1)))) * .45 * s.p) for j in range(9)]; cv2.polylines(im, [np.int32(np.array(P))], False, 170, 1, cv2.LINE_AA)
        s.speck = np.maximum(s.speck, im.astype(np.float32) / 255)
    def band(s, p, ang, w, soft, k, fade=None):
        """bright stripe through point p at angle ang (degrees); fade = (dx, dy, length): gets weaker in that direction"""
        n = (-np.sin(np.radians(ang)), np.cos(np.radians(ang))); d = (s.x - p[0]) * n[0] + (s.y - p[1]) * n[1]; b = k * sst(-w / 2 - soft, -w / 2 + soft, d) * sst(w / 2 + soft, w / 2 - soft, d)
        if fade: f = ((s.x - p[0]) * fade[0] + (s.y - p[1]) * fade[1]) / np.hypot(fade[0], fade[1]); b = b * np.exp(-np.clip(f, 0, None) / fade[2])
        s.light = np.maximum(s.light, b)
    def save(s, name):
        im = np.stack([s.light * (1 - .62 * np.clip(s.film * 1.3 - .18, 0, 1)), s.speck, s.film], 2)      # grease scatters: inside the reflection a print shows as a dull patch, outside it as a pale one
        cv2.imwrite(os.path.join(OUT, name), np.uint8(np.clip(im, 0, 1) * 255 + .5)); print(name, s.w, s.h, "film mean %.2f, specks %.4f, light %.2f" % (s.film.mean(), s.speck.mean(), s.light.mean()))
# centre screen: a corner of bright side window slides over its right part, with the thin line of a frame beside it
q = Sheet(138, 69, 7.4); q.dust(.13, .30); q.finger(104, 50, 8.0, 10.4, 24, 1.0); q.finger(122, 30, 7.6, 10.0, 30, .95); q.smear(92, 58, 34, 9, -14, .80); q.finger(46, 50, 7.4, 9.6, -16, .50); q.wipe(40, 150, 108, 26, -112, -52, .42); q.specks(900, .03, .16, 3); q.band((128, 6), 62, 48, 6, 1.0, (-1, .60, 40)); q.band((84, 8), 62, 7, 2.5, .34, (-.5, 1, 40)); q.save("cover_center.png")
# instrument cluster (uv square is 323 x 161 mm, the driver sees it through four windows): light falls in from the upper left, each window has its own share
q = Sheet(323, 161.5, 6.0); q.dust(.13, .0); q.finger(228, 66, 7.8, 10, 12, .60); q.finger(276, 118, 7.4, 9.6, -20, .55); q.wipe(190, 250, 172, 34, -112, -58, .45); q.specks(1900, .04, .15, 6); q.band((162, 56), 48, 40, 9, .75, (.6, 1, 46)); q.band((205, 40), 48, 8, 3, .35, (.6, 1, 44)); q.band((262, 82), 55, 22, 7, .60, (1, .8, 26)); q.band((92, 96), 50, 24, 7, .55, (.6, 1, 30)); q.save("cover_cluster.png")
# lap timer: small glass, handled every session
q = Sheet(61.4, 29.8, 14); q.dust(.12, .26); q.finger(50, 21, 6.6, 8.6, 34, .80); q.finger(11, 22, 6.2, 8.2, -24, .50); q.wipe(20, 74, 58, 12, -100, -58, .45); q.specks(420, .03, .14, 2); q.band((8, 2), 118, 26, 3.5, .85, (1, .7, 20)); q.band((29, 2), 118, 3.0, 1.2, .40, (1, .7, 22)); q.save("cover_timer.png")
# gloss black panel, 96 x 172 mm: x = panel x + 48, y = 92 - panel y. a window with its frame runs slanting behind the start cover, prints where fingers reach for the cover and the knob
q = Sheet(96, 172, 7.0); q.dust(.15, .08); X, Y = lambda x: x + 48, lambda y: 92 - y
for a in ((-28, 18, 5.6, 8.6, 38, .42), (-31, 24, 5.4, 8.0, 52, .30), (30, 14, 5.6, 8.4, -40, .40), (34, 37, 5.2, 7.8, -20, .28), (-38, 40, 5.4, 7.8, 16, .24)): q.finger(X(a[0]), Y(a[1]), *a[2:])
for a in ((-22, 12, 26, 8.5, 118, .62), (25, 20, 24, 8, 62, .58), (28, 52, 20, 7, 28, .45), (-40, 14, 22, 7.5, 74, .42), (42, 6, 20, 7, 104, .40), (-10, -57.5, 24, 5, 4, .45)): q.smear(X(a[0]), Y(a[1]), *a[2:])
q.wipe(X(-60), Y(-30), 74, 22, -72, -8, .45); q.wipe(X(70), Y(70), 58, 16, 118, 172, .38); q.specks(2600, .03, .20, 5); q.band((X(-36), Y(26)), -25, 21, 3.2, .85, (1, -.45, 120)); q.band((X(-36), Y(9)), -25, 5, 1.6, .45, (1, -.45, 110)); q.band((X(40), Y(-40)), -25, 16, 5, .35); q.save("panel_dirt.png")
