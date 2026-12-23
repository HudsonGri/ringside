#!/bin/bash
# final3.sh up|down NAME TESTFRAMES BORDER : assemble, check, one small test crop, then all frames from one end; 80 samples, threshold .03 (about 30 % faster than version 1, denoised result practically the same)
cd ~/ring; N=$2; mkdir -p renders/$N logs
if [ "$1" = up ]; then L=$(seq -s, 1 425); else L=$(seq -s, 425 -1 1); fi
blender -b --factory-startup -P scripts/assemble.py -- out=$HOME/ring/scenes/$N.blend > logs/${N}_s.log 2>&1
blender -b scenes/$N.blend -P scripts/scene_check.py 2>&1 | grep CHECK > logs/${N}_c.log
rm -rf renders/${N}_t; blender -b scenes/$N.blend -P scripts/render.py -- frames=$3 outdir=renders/${N}_t spp=80 thr=.03 fmt=exr border=$4 > logs/${N}_t.log 2>&1
for try in 1 2 3; do blender -b scenes/$N.blend -P scripts/render.py -- frames=$L outdir=renders/$N spp=80 thr=.03 fmt=exr >> logs/$N.log 2>&1; [ $(ls renders/$N/*.exr | wc -l) -ge 425 ] && break; sleep 5; done
echo DONE >> logs/$N.log
