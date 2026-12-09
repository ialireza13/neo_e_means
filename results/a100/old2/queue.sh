#!/bin/bash
export OMP_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32 MKL_NUM_THREADS=32
cd ~/neo-e-means
while pgrep -f "run_suite.py scale_gpu" >/dev/null; do sleep 30; done
/venv/main/bin/python experiments/run_suite.py beta > results/beta.log 2>&1
/venv/main/bin/python experiments/run_suite.py separation > results/separation.log 2>&1
/venv/main/bin/python experiments/paper_synth.py > results/paper_synth.log 2>&1
echo QUEUE_DONE >> results/queue.log
