#!/bin/bash
# Wait until no e2_/e3_ jobs remain, then evaluate and plot E2 and E3. Run with nohup on the login node.
T=/proj/uppmax2026-1-299/jimcai/task3
while squeue -u jimcai -h -o %j | grep -qE "^e[23]_"; do sleep 60; done
date
module load Python/3.12.3-GCCcore-13.3.0 >/dev/null 2>&1
PY=$T/envs/geo/bin/python
cd $T/code/eval
sacct -X -n -S 2026-12-06T00:40 -o JobID,JobName,State,Elapsed | grep -E "e[23]_"
for k in 2 4 6 8 10 12 14 16; do
  [ -d $T/runs/e3_k$k ] && $PY evaluate.py --exp $T/runs/e3_k$k --models dvlt > $T/runs/e3_k$k/eval.log 2>&1
done
$PY evaluate.py --exp $T/runs/e2 --models pi3,dvlt,zipmap,lingbot --pixel-stride 4 > $T/runs/e2/eval.log 2>&1
mkdir -p $T/runs/figs
$PY plot_results.py e3 --runs $T/runs --out $T/runs/figs/e3_dvlt_k.png
$PY plot_results.py e2 --exp $T/runs/e2 --out $T/runs/figs/e2_scaling.png
echo POST_DONE; date
