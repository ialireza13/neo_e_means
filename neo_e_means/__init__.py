"""NEO-e-means: non-exhaustive, overlapping k-means with e-means updates."""

from ._assign import neo_select, threshold_select, topm_search
from .api import Emeans, NumpyEmeans, primary_labels
from .data import PAPER_SYNTH, make_neo_blobs, make_overlap_blobs
from .metrics import average_f1, ghost_pairs, labels_to_csr, outlier_scores, overlap_stats
from .neo_e_means import NeoEmeans, default_m
from .neo_kmeans import (cluster_means, estimate_alpha_beta, memberships_to_csr, neo_assign,
                         neo_assign_greedy, neo_kmeans, neo_objective)

__version__ = "0.2.1"

__all__ = [
    "Emeans", "NumpyEmeans", "primary_labels", "NeoEmeans", "default_m", "neo_kmeans", "neo_assign", "neo_assign_greedy",
    "neo_select", "threshold_select", "topm_search", "estimate_alpha_beta",
    "memberships_to_csr", "cluster_means", "neo_objective", "make_neo_blobs", "make_overlap_blobs",
    "PAPER_SYNTH", "average_f1", "ghost_pairs", "outlier_scores", "overlap_stats", "labels_to_csr",
]
