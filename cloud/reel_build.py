"""Puts the reel together on Modal. modal run cloud/reel_build.py --out reel1 --audio audio/reel/v2/mix.wav [--w 3840] [--draft 1] [--only 382-549]
Every picture of the reel is made from its source (graded film pictures, reel renders on the volume), grade and wipes included, then encoded. The cut list is CUT below (reel pictures count from 1)."""
import modal, os, sys, json, subprocess, re, time
VOL = modal.Volume.from_name("ring-render"); HERE = os.path.dirname(os.path.abspath(__file__)); I = os.path.join
image = (modal.Image.debian_slim(python_version="3.12").apt_install("ffmpeg", "libgl1", "libglib2.0-0", "fonts-inter").pip_install("numpy", "scipy", "opencv-python-headless", "OpenEXR", "pillow"))
for a, b in ((I(HERE, "../scripts/grade.py"), "/app/grade.py"), (I(HERE, "../scripts/reel_finish.py"), "/app/reel_finish.py"), (I(HERE, "reel.py"), "/app/reel.py"), (I(HERE, "try.json"), "/app/try.json"), (I(HERE, "../data/exposure_4k.json"), "/app/exposure_4k.json"), (I(HERE, os.environ.get("REEL_CUT", "reel_cut.json")), "/app/reel_cut.json"), (I(HERE, "../progress/fonts/b400.ttf"), "/app/b400.ttf")): image = image.add_local_file(a, b)
app = modal.App("ring-reel", image=image)
def sh(c): q = subprocess.run(c, shell=True, capture_output=True, text=True); assert q.returncode == 0, (c, q.stderr[-1500:]); return q.stdout
def cutlist(): p = "/app/reel_cut.json"; return json.load(open(p if os.path.exists(p) else I(HERE, os.environ.get("REEL_CUT", "reel_cut.json"))))
@app.function(cpu=2, memory=12288, timeout=900, volumes={"/vol": VOL}, max_containers=100, retries=3)
def make(out, n, w, draft):
    import numpy as np, cv2; sys.path.insert(0, "/app"); import grade as G, reel, reel_finish as F; C = cutlist(); s = next(q for q in C["shots"] if q["a"] <= n <= q["b"]); k = n - s["a"] + 1; h = round(w*818/1920)
    def fit(v): return v if v.shape[1] == w else cv2.resize(v, (w, h), interpolation=cv2.INTER_AREA if v.shape[1] > w else cv2.INTER_CUBIC)
    def film(f): v = cv2.imread(f"/vol/out/{C['film']}/g_{f:04d}.png", cv2.IMREAD_UNCHANGED); assert v is not None, f; return fit(v[..., ::-1].astype(np.float32)/(65535 if v.dtype == np.uint16 else 255))
    def shot(name, run, i, z={}):
        p = f"/vol/out/{run}/f_{i:04d}.exr"
        if "alt" in z and i <= z["x1"]: q = f"/vol/out/{z['alt']}/f_{i:04d}.exr"; g = min(1.0, max(0.0, (i - z["x0"])/(z["x1"] - z["x0"]))); g = g*g*(3 - 2*g); p = q if g <= 0 else p if g >= 1 else [(q, 1 - g), (p, g)]
        if "bare" in z and z["b0"] <= i <= z["b1"]:                  # the pane fades out while the lens goes through it
            h = (i - z["b0"] + 1)/(z["b1"] - z["b0"] + 2); q = f"/vol/out/{z['bare']}/f_{i:04d}.exr"; L = p if isinstance(p, list) else [(p, 1.0)]; m = f"/vol/out/{run}/f_{i:04d}.exr"; p = [r for (x, g) in L for r in ([(x, g*(1 - h)), (q, g*h)] if x == m else [(x, g)])]
        return fit(F.picture(p, name, i, w))
    def raw(f):                                                     # what the camera recorded: S-Log3, before any grading
        c = G.patched(G.read(f"/vol/out/{C['exr']}/f_{f:04d}.exr")[0], f, dict(patch=[tuple(p) for p in C["patch"]])); e = F.ev_film(); c = np.minimum(np.nan_to_num(np.maximum(c, 0), posinf=80), 80)*2.0**(G.P["ev"] + e["offset"].get(str(f), 0.0)); return fit(np.clip(G.slog3(c @ G.TO.T), 0, 1).astype(np.float32))
    def rgba(f):
        import OpenEXR
        with OpenEXR.File(f, separate_channels=False) as e: c = e.parts[0].channels; return np.nan_to_num(np.asarray(c[next(q for q in c if q.endswith("Combined"))].pixels, np.float32), posinf=80)
    def src(z, k):
        t = z["kind"]
        if t == "wirescan":                                         # glowing mesh of the cabin, behind it the laser scan through the same camera
            f = z["from"] + k - 1; a = rgba(f"/vol/out/{z['wire']}/f_{f:04d}.exr"); b = rgba(f"/vol/out/{z['scan']}/f_{f:04d}.exr"); c = a[..., :3]*z.get("gw", 1.0) + b[..., :3]*z.get("gs", 1.0)*(1 - np.clip(a[..., 3:4], 0, 1)); p = dict(G.P, windows=(), vig=.10, ca=.35, corner=.25, cabev=0.0, seed=77); return fit(G.grade(c, None, None, n, p, z.get("ev", 0.0), None))
        if t == "black": return np.zeros((h, w, 3), np.float32)
        if t == "film": return film(z["from"] + k - 1)
        if t == "reel": return shot(z["shot"], z["run"], z.get("first", 1) + k - 1, z)
        if t == "raw": return raw(z["from"] + k - 1)
        if t == "sum":                                              # scan points + finished world, added in linear light
            i = z.get("first", 1) + k - 1; c = sum(np.nan_to_num(np.maximum(G.read(f"/vol/out/{r}/f_{i:04d}.exr")[0], 0), posinf=80) for r in z["runs"]); p = dict(G.P, windows=(), vig=.10, ca=.35, corner=.25, cabev=0.0, seed=77); p.update(z.get("grade", {})); return fit(G.grade(c, None, None, n, p, z.get("ev", 0.0), None))
        if t == "own": i = z.get("first", 1) + k - 1; c = G.read(f"/vol/out/{z['run']}/f_{i:04d}.exr")[0]; p = dict(G.P, windows=(), vig=.10, ca=.35, corner=.25, cabev=0.0, seed=77); p.update(z.get("grade", {})); return fit(G.grade(c, None, None, n, p, z.get("ev", 0.0), None))
        raise ValueError(t)
    P = s.get("parts")
    if not P: v = src(s, k)
    else:                                                           # several versions of the same moment, one wipes into the next
        j = max(i for i, q in enumerate(P) if q["at"] <= k); H = s.get("half", 6); a = b = None
        if j + 1 < len(P) and k >= P[j+1]["at"] - H: a, b, u = j, j + 1, (k - (P[j+1]["at"] - H) + .5)/(2*H)
        elif j and k < P[j]["at"] + H: a, b, u = j - 1, j, (k - (P[j]["at"] - H) + .5)/(2*H)
        if a is None: v = src(dict(P[j], **{"from": s["from"]}), k)
        else: u = u*u*(3 - 2*u); x = u*(w + 60) - 30; A, B = (src(dict(P[i], **{"from": s["from"]}), k) for i in (a, b)); r = np.arange(w, dtype=np.float32); m = np.clip(x - r, 0, 1)[None, :, None]; ln = np.clip(1.4*w/1920 - np.abs(r - x), 0, 1)[None, :, None]*.9; v = (B*m + A*(1 - m))*(1 - ln) + np.array([.98, .97, .95], np.float32)*ln
    if s.get("in"): v = v*min(1.0, k/s["in"])
    if s.get("out"): v = v*min(1.0, max(0.0, (s["b"] - n + .5)/s["out"]))
    for t in C.get("text", []):
        if t["a"] <= n <= t["b"]:
            from PIL import Image, ImageDraw, ImageFont
            S = w/1920; z = min(1, (n - t["a"] + 1)/t.get("fade", 6), (t["b"] - n + 1)/t.get("fade", 6)); im = Image.new("L", (w, h), 0); D = ImageDraw.Draw(im); fo = ImageFont.truetype("/app/b400.ttf", round(t.get("size", 36)*S)); D.text((w/2, h/2), t["s"], font=fo, fill=235, anchor="mm") if t.get("pos") == "c" else D.text((round(70*S), round(h - 64*S)), t["s"], font=fo, fill=240, anchor="ls"); q = np.asarray(im, np.float32)[..., None]/255*z; sd = cv2.GaussianBlur(q[..., 0], (0, 0), 6*S)[..., None]; v = v*(1 - .5*sd); v = v*(1 - q) + q*.94
    d = f"/vol/out/{out}"; os.makedirs(d, exist_ok=True); v = np.clip(v, 0, 1)[..., ::-1]; p = f"/tmp/g_{n:04d}." + ("jpg" if draft else "png"); cv2.imwrite(p, (v*255 + .5).astype(np.uint8) if draft else (v*65535 + .5).astype(np.uint16), [cv2.IMWRITE_JPEG_QUALITY, 95] if draft else []); sh(f"cp {p} {d}/"); os.remove(p); VOL.commit(); return n
@app.function(cpu=32, memory=65536, timeout=3000, volumes={"/vol": VOL}, ephemeral_disk=700*1024)
def encode(out, first, n, wav, draft):
    VOL.reload(); x = "jpg" if draft else "png"; sh(f"mkdir -p /tmp/p; rm -f /tmp/p/*; ls /vol/out/{out}/g_*.{x} | xargs -P 16 -I% cp % /tmp/p/"); open("/tmp/a.wav", "wb").write(wav); D = n/25; ss = (first - 1)/25; col = "-color_primaries bt709 -color_trc bt709 -colorspace bt709 -color_range tv"; src = f"-framerate 25 -start_number {first} -i /tmp/p/g_%04d.{x} -ss {ss} -i /tmp/a.wav -t {D}"; sc = "scale=out_color_matrix=bt709:out_range=tv"; d = f"/vol/out/{out}/film"; os.makedirs(d, exist_ok=True); J = {}
    J["hd"] = f"ffmpeg -y -v error {src} -vf 'scale=1920:-2:flags=lanczos:out_color_matrix=bt709:out_range=tv,format=yuv420p' -c:v libx264 -preset {'veryfast' if draft else 'slow'} -crf {20 if draft else 17} {col} -c:a aac -b:a 320k -movflags +faststart {d}/hd.mp4"
    if not draft:
        J["h264"] = f"ffmpeg -y -v error {src} -vf '{sc},format=yuv420p' -c:v libx264 -preset slow -crf 19 -tune grain -profile:v high {col} -c:a aac -b:a 320k -movflags +faststart {d}/h264.mp4"; J["h265"] = f"ffmpeg -y -v error {src} -vf '{sc},format=yuv420p10le' -c:v libx265 -preset medium -crf 17 -x265-params log-level=error -tag:v hvc1 {col} -c:a aac -b:a 320k -movflags +faststart {d}/h265.mp4"; J["master"] = f"ffmpeg -y -v error {src} -vf '{sc},format=yuv422p10le' -c:v prores_ks -profile:v 3 -vendor apl0 {col} -c:a pcm_s24le {d}/master.mov"
    P = {k: subprocess.Popen(c, shell=True, stderr=subprocess.PIPE, text=True) for k, c in J.items()}; r = {k: (p.communicate()[1][-500:], p.returncode) for k, p in P.items()}; VOL.commit(); return r, sh(f"ls -la {d} | awk '{{print $5,$9}}'; ffprobe -v error -show_entries stream=codec_name,width,height,nb_frames,duration -of csv=p=0 {d}/hd.mp4")
@app.local_entrypoint()
def main(out: str, audio: str, w: int = 3840, draft: int = 0, only: str = "", save: str = "", redo: int = 1):
    t = time.time(); C = cutlist(); N = max(q["b"] for q in C["shots"]); a, b = (map(int, only.split("-")) if only else (1, N)); fr = list(range(a, b + 1)); have = set()
    if not redo:
        try: have = {int(m.group(1)) for e in VOL.listdir(f"/out/{out}") if (m := re.search(r"/g_(\d+)\.", e.path))}
        except Exception: pass
    bad = []; k = 0
    for r in make.starmap([(out, n, w, draft) for n in fr if n not in have], order_outputs=False, return_exceptions=True):
        if isinstance(r, Exception): bad.append(repr(r)[:300])
        else: k += 1
    print("pictures", k, "failed", len(bad), bad[:3], "after", round(time.time() - t), "s", flush=True)
    if bad: raise SystemExit(1)
    r, info = encode.remote(out, a, len(fr), open(audio, "rb").read(), bool(draft)); print(r, info, flush=True)
    if save:
        os.makedirs(os.path.dirname(save) or ".", exist_ok=True)
        for x, y in (("hd.mp4", "_1080p.mp4"),) + (() if draft else (("h264.mp4", "_4k.mp4"), ("h265.mp4", "_4k_10bit.mp4"), ("master.mov", "_4k_master.mov"))):
            with open(save + y, "wb") as h: [h.write(q) for q in VOL.read_file(f"/out/{out}/film/{x}")]
    print("ALL DONE in", round((time.time() - t)/60, 1), "min", flush=True)
