#!/bin/bash
# Fetch the two reference implementations into external/ (not redistributed here):
#   * faiss (MIT): contrib/e_means, the e-means reference implementation
#   * NEO-K-Means (GPL, authors' MATLAB code) from the KAIST BDI lab page; tests use its synth2.mat
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p external && cd external
if [ ! -d faiss ]; then
  git clone --depth 1 --filter=blob:none --sparse https://github.com/facebookresearch/faiss.git
  (cd faiss && git sparse-checkout set contrib/e_means benchs/e_means)
fi
mkdir -p neo-k-means && cd neo-k-means
for f in neo_k_means_vector.zip neo_k_means_graph.zip; do
  [ -f "$f" ] || curl -sSLO "https://bdi-lab.kaist.ac.kr/assets/down/$f"
  unzip -oq "$f" -d "${f%.zip}"
done
echo "external/ ready"
