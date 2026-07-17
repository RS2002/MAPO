"""
Core support module (framework-agnostic reference, numpy).

The two knobs of multi-agent PPO, made explicit:
  * advantage support  S^A : credit_i = sum_j S^A[i,j] * r_j
  * ratio support      S^R : logratio_i = sum_{j} S^R[i,j] * (logpi_j - logpi_j^old)
                             w_i = exp(logratio_i)  (product of ratios over support)

Both are (n,n) matrices. This module builds them from a coupling graph /
radius and implements the aggregation used identically by the numpy toy
learner and the torch (GPU) learner, so the two never diverge.

Special cases:
  radius 0            -> identity (per-agent / independent)
  radius >= graphdiam -> all-ones (joint / fully centralized)
  0 < radius < diam   -> k-hop neighborhood on the coupling graph
"""
import numpy as np


def khop_support(adj0, k):
    """k-hop neighborhood (incl. self) support from a base adjacency adj0
    (0/1, no self-loop needed). k=0 -> identity; large k -> reachable set."""
    n = adj0.shape[0]
    A = (adj0 > 0).astype(float)
    np.fill_diagonal(A, 0.0)
    reach = np.eye(n)
    frontier = np.eye(n)
    for _ in range(k):
        frontier = (frontier @ A > 0).astype(float)
        reach = ((reach + frontier) > 0).astype(float)
    return reach  # (n,n) 0/1, symmetric if adj0 symmetric


def aggregate_advantage(per_agent_reward, SA):
    """credit_i = sum_j SA[i,j] r_j.  r:(...,n) SA:(n,n) -> (...,n)."""
    return per_agent_reward @ SA.T


def aggregate_logratio(per_agent_logratio, SR):
    """logw_i = sum_j SR[i,j] dlp_j ; return w:(...,n)."""
    return np.exp(np.clip(per_agent_logratio @ SR.T, -20, 20))


def effective_support(SR, SA):
    """tilde S = S^R S^A (matrix product, integer path-count matrix)."""
    return SR @ SA


# ----------------------------- unit tests ------------------------------------
def _tests():
    rng = np.random.default_rng(0)
    n = 6
    # ring adjacency
    adj = np.zeros((n, n))
    for i in range(n):
        adj[i, (i+1) % n] = adj[i, (i-1) % n] = 1
    I = np.eye(n)
    allones = np.ones((n, n))

    # (1) radius 0 == identity ; large radius == all-ones (connected ring)
    assert np.allclose(khop_support(adj, 0), I)
    assert np.allclose(khop_support(adj, n), allones), "large k should reach all"

    # (2) k-hop grows monotonically
    s1, s2 = khop_support(adj, 1), khop_support(adj, 2)
    assert (s2 >= s1).all() and s2.sum() > s1.sum()

    # (3) advantage aggregation matches explicit sum
    r = rng.standard_normal((4, n))
    SA = khop_support(adj, 1)
    agg = aggregate_advantage(r, SA)
    for b in range(4):
        for i in range(n):
            expect = sum(r[b, j] for j in range(n) if SA[i, j] > 0)
            assert abs(agg[b, i] - expect) < 1e-9

    # (4) per-agent ratio (SR=I) == exp(dlp); joint (SR=all-ones) == exp(sum dlp)
    dlp = 0.1 * rng.standard_normal((4, n))
    w_ind = aggregate_logratio(dlp, I)
    assert np.allclose(w_ind, np.exp(dlp), atol=1e-9)
    w_joint = aggregate_logratio(dlp, allones)
    assert np.allclose(w_joint, np.exp(dlp.sum(1, keepdims=True)).repeat(n, 1),
                       atol=1e-8)

    # (5) effective support redundancy: (SA=C,SR=I) and (SA=I,SR=C) share tildeS
    C = khop_support(adj, 1)
    assert np.allclose(effective_support(I, C), effective_support(C, I))
    assert np.allclose(effective_support(I, C), C)

    # (6) ratio mean == 1 under old policy (dlp=0 => w=1)
    assert np.allclose(aggregate_logratio(np.zeros((3, n)), C), 1.0)
    print("all support-module unit tests passed")


if __name__ == "__main__":
    _tests()
