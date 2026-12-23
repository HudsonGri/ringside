"""Grades and encodes a finished cloud render, all on Modal. modal run cloud/finish.py --run NAME --audio audio/v5/mix.wav --name film/NAME [--ride 1] [--patch '{"ev":2.8}'] [--hd 1]
measures every frame -> iris ride + cabin ride -> grades (16 bit PNG on the volume) -> ProRes 422 HQ master, H.264 and H.265 10 bit, 1920 review copy; downloads them"""
import modal, os, sys, json, time, subprocess, re
VOL = modal.Volume.from_name("ring-render"); HERE = os.path.dirname(os.path.abspath(__file__))
image = (modal.Image.debian_slim(python_version="3.12").apt_install("ffmpeg", "libgl1", "libglib2.0-0").pip_install("numpy", "scipy", "opencv-python-headless", "OpenEXR", "pillow").add_local_file(os.path.join(HERE, "../scripts/grade.py"), "/app/grade.py").add_local_file(os.path.join(HERE, "../scripts/cabin_ride.py"), "/app/cabin_ride.py"))
app = modal.App("ring-finish", image=image)
def sh(c): q = subprocess.run(c, shell=True, capture_output=True, text=True); assert q.returncode == 0, (c, q.stderr[-1500:]); return q.stdout
@app.function(cpu=2, memory=6144, timeout=900, volumes={"/vol": VOL}, max_containers=100)
def measure(run, f):
    sys.path.insert(0, "/app"); import grade as G, cabin_ride as C; p = f"/vol/out/{run}/f_{f:04d}.exr"; return f, G.metric(p), C.one(p)
@app.function(cpu=2, memory=10240, timeout=900, volumes={"/vol": VOL}, max_containers=100, retries=2)
def grade_one(run, out, f, look, ev, cab):
    sys.path.insert(0, "/app"); import grade as G, cv2; p = dict(G.P, **look); p["cabev"] = cab; os.makedirs(f"/vol/out/{out}", exist_ok=True); t = f"/tmp/g_{f:04d}.png"; G.job((f"/vol/out/{run}/f_{f:04d}.exr", t, f, p, ev)); sh(f"cp {t} /vol/out/{out}/g_{f:04d}.png"); im = cv2.imread(t); hd = cv2.resize(im, (1920, round(im.shape[0]*1920/im.shape[1])), interpolation=cv2.INTER_AREA); os.remove(t); VOL.commit(); return f, cv2.imencode(".jpg", hd, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes() if f % 25 == 1 else b"", float(im.mean())
@app.function(cpu=32, memory=65536, timeout=3000, volumes={"/vol": VOL}, ephemeral_disk=600*1024)
def encode(out, first, n, wav, fade, master, quick=False):
    VOL.reload(); sh("mkdir -p /tmp/p"); sh(f"ls /vol/out/{out}/*.png | xargs -P 16 -I% cp % /tmp/p/"); open("/tmp/a.wav", "wb").write(wav); D = n/25; st = max(0, D - .56); vf = f"fade=t=out:st={st}:d=0.56," if fade else ""; af = f"afade=t=in:st=0:d=0.03,afade=t=out:st={st}:d=0.56" if fade else "anull"
    col = "-color_primaries bt709 -color_trc bt709 -colorspace bt709 -color_range tv"; src = f"-framerate 25 -start_number {first} -i /tmp/p/g_%04d.png -i /tmp/a.wav -t {D}"; sc = "scale=out_color_matrix=bt709:out_range=tv"; d = f"/vol/out/{out}/film"; os.makedirs(d, exist_ok=True); W = int(sh(f"ffprobe -v error -show_entries stream=width -of csv=p=0 /tmp/p/g_{first:04d}.png")); jobs = {}
    jobs["h264"] = f"ffmpeg -y -v error {src} -vf '{vf}{sc},format=yuv420p' -af '{af}' -c:v libx264 -preset slow -crf 16 -tune grain -profile:v high {col} -c:a aac -b:a 320k -movflags +faststart {d}/h264.mp4"
    jobs["review"] = f"ffmpeg -y -v error {src} -vf '{vf}scale=1920:-2:flags=lanczos:out_color_matrix=bt709:out_range=tv,format=yuv420p' -af '{af}' -c:v libx264 -preset medium -crf 17 -tune grain {col} -c:a aac -b:a 256k -movflags +faststart {d}/hd.mp4"
    if master:
        jobs["master"] = f"ffmpeg -y -v error {src} -vf '{vf}{sc},format=yuv422p10le' -af '{af}' -c:v prores_ks -profile:v 3 -vendor apl0 {col} -c:a pcm_s24le {d}/master.mov"
        jobs["h265"] = f"ffmpeg -y -v error {src} -vf '{vf}{sc},format=yuv420p10le' -af '{af}' -c:v libx265 -preset medium -crf 16 -x265-params log-level=error -tag:v hvc1 {col} -c:a aac -b:a 320k -movflags +faststart {d}/h265.mp4"
    if quick: jobs = {"h264": jobs["review"].replace("-preset medium", "-preset veryfast").replace("/hd.mp4", "/hd.mp4").replace("-tune grain", "")}
    P = {k: subprocess.Popen(c, shell=True, stderr=subprocess.PIPE, text=True) for k, c in jobs.items()}; r = {k: (p.communicate()[1][-600:], p.returncode) for k, p in P.items()}; VOL.commit(); return dict(width=W, codes=r, files=sh(f"ls -la {d} | awk '{{print $5,$9}}'; ffprobe -v error -show_entries stream=codec_name,width,height,nb_frames,duration -of csv=p=0 {d}/{'hd' if quick else 'h264'}.mp4"))
@app.local_entrypoint()
def main(run: str, audio: str, name: str, ride: int = 1, evfile: str = "", patch: str = "{}", master: int = 1, fade: int = 1, encode_only: int = 0, share: float = .5, quick: int = 0):
    sys.path.insert(0, os.path.join(HERE, "../scripts")); import numpy as np, grade as G; t = time.time(); out = os.path.basename(name) + "_g"; look = json.loads(patch); fr = sorted(int(m.group(1)) for e in VOL.listdir(f"/out/{run}") if (m := re.search(r"/f_(\d+)\.exr$", e.path))); print("frames", len(fr), fr[0], fr[-1], "missing", [f for f in range(fr[0], fr[-1] + 1) if f not in set(fr)][:20], flush=True)
    if not encode_only:
        if evfile: J = json.load(open(evfile))
        else:
            r = sorted(measure.starmap([(run, f) for f in fr])); m, c = np.array([q[1] for q in r]), np.array([q[2] for q in r]); p = dict(G.P, **look); off = G.ride(m, p) if ride and len(fr) > 20 else np.zeros(len(fr)); x = np.arange(-30, 31); g = np.exp(-x*x/(2*81.0)); g /= g.sum(); sm = np.convolve(np.pad(c, 30, mode="edge"), g, "valid"); v = np.clip(-(sm - np.median(sm))*share, -.45, .45) if ride and len(fr) > 60 else np.zeros(len(fr)); J = dict(ev=p["ev"], offset={str(f): round(float(o), 4) for f, o in zip(fr, off)}, cabin={str(f): round(float(o), 4) for f, o in zip(fr, v)}, meter=[round(float(q), 3) for q in m]); os.makedirs(os.path.dirname(name) or ".", exist_ok=True); json.dump(J, open(name + "_exposure.json", "w")); print("iris", off.min().round(2), off.max().round(2), "cabin", v.min().round(2), v.max().round(2), "measured after", round(time.time() - t), "s", flush=True)
        n = 0
        for f, j, lv in grade_one.starmap([(run, out, f, look, J["offset"].get(str(f), 0.0), J["cabin"].get(str(f), 0.0)) for f in fr], order_outputs=False): n += 1
        print("graded", n, "after", round(time.time() - t), "s", flush=True)
    r = encode.remote(out, fr[0], len(fr), open(audio, "rb").read(), bool(fade), bool(master) and not quick, bool(quick)); print(r["files"], r["codes"], flush=True); os.makedirs(os.path.dirname(name) or ".", exist_ok=True)
    for a, b in (("hd.mp4", "_1080p.mp4"),) + (() if quick else (("h264.mp4", "_4k.mp4" if r["width"] > 2000 else ".mp4"),)) + ((("h265.mp4", "_4k_hevc10.mp4"), ("master.mov", "_4k_master.mov")) if master and not quick else ()):
        with open(name + b, "wb") as h: [h.write(q) for q in VOL.read_file(f"/out/{out}/film/{a}")]
    print("ALL DONE in", round((time.time() - t)/60, 1), "min", flush=True)
