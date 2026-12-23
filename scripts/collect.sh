#!/bin/bash
# collect.sh RUN FROM TO : pack the frames of a run in a range for the other box
cd ~/ring/renders; F=$(for n in $(seq $2 $3); do f=$(printf "$1/f_%04d.exr" $n); [ -s $f ] && echo $f; done); tar cf /tmp/$1_part.tar $F; ls -la /tmp/$1_part.tar | awk '{print $5}'; echo $F | wc -w
