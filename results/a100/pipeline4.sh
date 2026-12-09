#!/bin/bash
export OMP_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32 MKL_NUM_THREADS=32
cd ~/neo-e-means
PY=/venv/main/bin/python
until grep -q PIPELINE_DONE results/pipeline.log; do sleep 10; done
$PY experiments/run_suite.py cpu_threads > results/cpu_threads.log 2>&1; echo "threads done $(date)" >> results/pipeline.log
$PY experiments/run_suite.py cpu_numpy > results/cpu_numpy.log 2>&1; echo "numpy done $(date)" >> results/pipeline.log
$PY - > results/rerun.log 2>&1 <<'PYEOF'
import sys, os
sys.argv = ["x"]; sys.path.insert(0, "experiments")
import run_suite as S
base = S.ensure_data(10 ** 7, 32, 1024, 0.1, 0.01)
S.run(dict(base, method="neoem-cuda", seed=0, T=3), os.path.join(S.ROOT, "results", "scale_rerun.jsonl"))
PYEOF
echo "rerun done $(date)" >> results/pipeline.log
echo ALL_DONE >> results/pipeline.log
