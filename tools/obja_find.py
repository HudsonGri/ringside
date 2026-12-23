"""obja_find.py [-n N] [-min FACES] term1 term2 ... ; each arg is AND of words (a|b alternatives) matched on name+tags"""
import sqlite3, os, sys
a = sys.argv[1:]; n = 14; mf = 0
if a[0] == "-n": n = int(a[1]); a = a[2:]
if a[0] == "-min": mf = int(a[1]); a = a[2:]
c = sqlite3.connect(os.path.expanduser("~/ring/tmp/obja.sqlite"))
for q in a:
    cond, args = [], []
    for w in q.split():
        alts = w.split("|"); cond.append("(" + " or ".join(["lower(name||' '||tags) like ?"] * len(alts)) + ")"); args += [f"%{x}%" for x in alts]
    print("##", q)
    for r in c.execute(f"select uid,name,faces,likes,lic,user from m where {' and '.join(cond)} and faces>=? order by likes desc limit ?", args + [mf, n]):
        print(f"  {r[0]} L{r[3]} F{r[2]//1000}k [{r[4]}] {r[1][:58]} | {r[5]}")
