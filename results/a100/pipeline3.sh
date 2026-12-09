#!/bin/bash
export OMP_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32 MKL_NUM_THREADS=32
cd ~/neo-e-means
PY=/venv/main/bin/python
while pgrep -f "run_suite.py scale_gpu" > /dev/null; do sleep 10; done
echo "scale1e7 done $(date)" >> results/pipeline.log
$PY experiments/run_suite.py cpu > results/cpu.log 2>&1; echo "cpu done $(date)" >> results/pipeline.log
$PY experiments/run_suite.py scale_neokm > results/scale_neokm.log 2>&1; echo "neokm done $(date)" >> results/pipeline.log
$PY experiments/real_data.py > results/real.log 2>&1; echo "real done $(date)" >> results/pipeline.log
$PY experiments/paper_synth.py > results/paper_synth.log 2>&1; echo "paper done $(date)" >> results/pipeline.log
$PY experiments/revival_ablation.py > results/revival.log 2>&1; echo "revival done $(date)" >> results/pipeline.log
$PY experiments/run_suite.py separation > results/separation.log 2>&1; echo "separation done $(date)" >> results/pipeline.log
$PY experiments/run_suite.py beta > results/beta.log 2>&1; echo "beta done $(date)" >> results/pipeline.log
$PY experiments/run_suite.py scale_gpu 100000000 >> results/scale_a100.log 2>&1; echo "scale1e8 done $(date)" >> results/pipeline.log
echo PIPELINE_DONE >> results/pipeline.log
