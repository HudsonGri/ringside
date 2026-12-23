"""Grades a running render frame by frame with a fixed exposure curve, so that the film is finished shortly after the last frame. grade_live.py EXRDIR OUTDIR EVFILE FROM TO [workers=2]"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import grade
from concurrent.futures import ProcessPoolExecutor
src, out, J, a, b = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3])), int(sys.argv[4]), int(sys.argv[5]); ev, cab = J["offset"], J.get("cabin", {}); k = dict(q.split("=", 1) for q in sys.argv[6:]); os.makedirs(out, exist_ok=True); ok = lambda n: n < 1 or n > 425 or (os.path.exists(f"{src}/f_{n:04d}.exr") and os.path.getsize(f"{src}/f_{n:04d}.exr") > 1000000); done = set()
with ProcessPoolExecutor(int(k.get("workers", 2))) as ex:
    while True:
        stop = os.path.exists(src + "/STOP"); todo = [n for n in range(a, b + 1) if n not in done and ok(n) and ((ok(n - 1) and ok(n + 1)) or stop)]
        if not todo:
            if stop: break
            time.sleep(3); continue
        todo = todo[:8]; list(ex.map(grade.job, [(f"{src}/f_{n:04d}.exr", f"{out}/g_{n:04d}.png", n, dict(grade.P, cabev=cab.get(str(n), 0.0)), ev[str(n)]) for n in todo])); done |= set(todo); print("graded", len(done), flush=True)
print("DONE", len(done))
