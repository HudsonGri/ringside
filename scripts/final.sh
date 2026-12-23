#!/bin/bash
# final.sh up|down [NAME] : assemble the film with the current parts, check it, render all frames at full quality from one end. Two cards start at opposite ends and are stopped where they meet.
cd ~/ring; N=${2:-final}; mkdir -p renders/$N logs
if [ "$1" = up ]; then L=$(seq -s, 1 425); else L=$(seq -s, 425 -1 1); fi
blender -b --factory-startup -P scripts/assemble.py -- out=$HOME/ring/scenes/$N.blend > logs/${N}_s.log 2>&1
blender -b scenes/$N.blend -P scripts/scene_check.py 2>&1 | grep CHECK > logs/${N}_c.log
for try in 1 2 3; do blender -b scenes/$N.blend -P scripts/render.py -- frames=$L outdir=renders/$N spp=120 thr=.022 fmt=exr >> logs/$N.log 2>&1; [ $(ls renders/$N/*.exr | wc -l) -ge 425 ] && break; sleep 5; done
echo DONE >> logs/$N.log
