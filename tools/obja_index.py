"""Build a compact searchable index of Objaverse 1.0 metadata -> ~/ring/tmp/obja.sqlite"""
import json, gzip, os, sqlite3, urllib.request, concurrent.futures as cf, io
db = os.path.expanduser("~/ring/tmp/obja.sqlite")
if os.path.exists(db): os.remove(db)
c = sqlite3.connect(db); c.execute("create table m(uid text primary key, name text, tags text, cats text, faces int, verts int, likes int, views int, lic text, user text, descr text, anim int, tex int)")
def one(i):
    u = f"https://huggingface.co/datasets/allenai/objaverse/resolve/main/metadata/000-{i:03d}.json.gz"
    for t in range(4):
        try:
            d = json.load(gzip.open(io.BytesIO(urllib.request.urlopen(u, timeout=180).read()))); break
        except Exception as e: err = e
    else: print(i, "ERR", err, flush=True); return []
    rows = []
    for uid, a in d.items():
        rows.append((uid, a.get("name") or "", " ".join(t.get("name", "") for t in a.get("tags") or []), " ".join(t.get("name", "") for t in a.get("categories") or []), a.get("faceCount") or 0, a.get("vertexCount") or 0, a.get("likeCount") or 0, a.get("viewCount") or 0, a.get("license") or "", (a.get("user") or {}).get("username") or "", (a.get("description") or "")[:400], a.get("animationCount") or 0, 0))
    return rows
n = 0
with cf.ThreadPoolExecutor(8) as ex:
    for rows in ex.map(one, range(160)):
        c.executemany("insert or replace into m values(?,?,?,?,?,?,?,?,?,?,?,?,?)", rows); n += len(rows); c.commit()
print("indexed", n)
