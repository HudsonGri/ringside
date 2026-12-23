#!/bin/bash
# lamp_check.sh RUN : ratio seat strip / seat shell in the "day" lamps, frame by frame; a jump above .7 stops means that the two seat lamps traded places again
cd ~/ring; nice -n 12 python tools/lightscan.py renders/$1 tmp/ls_$1.npz workers=3 | tail -n +2 | grep -E "^day" | cut -c1-300; python - $1 <<'E'
import numpy as np, sys
q = np.load(f"tmp/ls_{sys.argv[1]}.npz"); A, n = q["A"], q["n"]; d = A[:, list(q["G"]).index("day")]*1e4; r = np.log2(d[:, 11:13, 4].mean(1)/d[:, 13:15, 2].mean(1)); j = [(int(n[i+1]), round(float(r[i+1]-r[i]), 2)) for i in range(len(r)-1) if n[i+1]-n[i] == 1 and abs(r[i+1]-r[i]) > .7]; print("frames", len(n), "range", r.min().round(2), r.max().round(2), "jumps", j)
E
