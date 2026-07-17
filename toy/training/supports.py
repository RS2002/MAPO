"""
Support-matrix construction and aggregation. Framework-agnostic: pure functions
on numpy arrays for graph construction, used by both the numpy reference tests
and the torch learner (which converts the (n,n) matrices to tensors once).

Two knobs of multi-agent PPO:
  advantage support S^A : credit_i = sum_j S^A[i,j] r_j
  ratio support     S^R : logw_i   = sum_j S^R[i,j] (logpi_j - logpi_j^old)

radius 0 -> identity (per-agent); radius >= diameter -> all-ones (joint);
in between -> k-hop neighborhood on the coupling graph.
"""
import numpy as np


def ring_adjacency(n, radius, self_loop=True):
    A = np.zeros((n, n))
    radius = int(min(radius, n // 2))
    for i in range(n):
        for d in range(1, radius + 1):
            A[i, (i + d) % n] = 1.0
            A[i, (i - d) % n] = 1.0
    if self_loop:
        np.fill_diagonal(A, 1.0)
    return A


def khop_support(adj0, k):
    """k-hop neighborhood (incl. self). k=0 -> I; k large -> reachable set."""
    n = adj0.shape[0]
    A = (adj0 > 0).astype(float)
    np.fill_diagonal(A, 0.0)
    reach = np.eye(n)
    frontier = np.eye(n)
    for _ in range(int(k)):
        frontier = (frontier @ A > 0).astype(float)
        reach = ((reach + frontier) > 0).astype(float)
    return reach


def support_from_spec(coupling_adj, spec, n):
    """spec: 'indep'|'joint'|int radius. coupling_adj: base (n,n) 0/1 or None
    (None -> ring). Returns (n,n) 0/1 support with self-loops."""
    if coupling_adj is None:
        base = ring_adjacency(n, 1, self_loop=False)
    else:
        base = coupling_adj
    if spec == "indep":
        return np.eye(n)
    if spec == "joint":
        return np.ones((n, n))
    return khop_support(base, int(spec))
