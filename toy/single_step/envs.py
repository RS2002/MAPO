"""
Unified family of single-step cooperative games with a KNOWN coupling graph C,
used to test whether the optimal advantage support equals the coupling
neighborhood and whether the ratio support is redundant.

Every env exposes:
  n, K, C (n x n 0/1 coupling adjacency incl. self)
  rewards(actions, rng, noise=True) -> (B, n)
  true_gradient(logits) -> (n, K)   [via global return R = sum_i r_i]

Coupling families (all with a tunable radius rho and strength):
  * LocalCongestion : negative externality, agents split a resource's value
                      within radius rho (self-internalizing cost).
  * DirectedDilemma : directed externality (nuisance to rho successors); an
                      agent does not feel the harm it causes -> social dilemma.
  * DensePairwise   : symmetric pairwise payoff M[a_i,a_j] over radius rho;
                      externality on neighbors as strong as own effect.
  * BlockCommunity  : agents partitioned into blocks; full coupling within a
                      block, none across -> non-geometric (community) structure.
"""
import numpy as np


def ring_adj(n, r, self_loop=True):
    A = np.zeros((n, n))
    r = int(min(r, n // 2))
    for i in range(n):
        for d in range(1, r + 1):
            A[i, (i + d) % n] = 1.0
            A[i, (i - d) % n] = 1.0
    if self_loop:
        np.fill_diagonal(A, 1.0)
    return A


def _softmax(L):
    z = L - L.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)


class BaseEnv:
    def true_gradient(self, logits, n_mc=200000, seed=9):
        rng = np.random.default_rng(seed)
        n, K = self.n, self.K
        p = _softmax(logits)
        u = rng.random((n_mc, n, 1))
        a = np.clip((u > np.cumsum(p[None], -1)).sum(-1), 0, K - 1)
        R = self.rewards(a, rng, noise=False).sum(1, keepdims=True)
        sc = np.eye(K)[a] - p[None]
        return (R[:, :, None] * sc).mean(0)


class LocalCongestion(BaseEnv):
    name = "local_congestion"
    def __init__(self, n=20, K=4, rho=2, sigma=0.4, seed=0):
        self.n, self.K, self.rho, self.sigma = n, K, rho, sigma
        rng = np.random.default_rng(seed)
        self.val = rng.uniform(0.4, 2.2, size=K)
        self.C = ring_adj(n, rho, self_loop=True)
    def rewards(self, a, rng, noise=True):
        same = (a[:, :, None] == a[:, None, :]).astype(float)
        occ = np.einsum("bij,ij->bi", same, self.C)
        r = self.val[a] / np.maximum(occ, 1.0)
        if noise and self.sigma > 0:
            r = r + rng.normal(0, self.sigma, a.shape)
        return r


class DirectedDilemma(BaseEnv):
    name = "directed_dilemma"
    def __init__(self, n=20, K=3, rho=2, c=3.0, sigma=0.3, seed=0):
        self.n, self.K, self.rho, self.c, self.sigma = n, K, rho, c, sigma
        base = np.linspace(0.5, 0.5 + (K - 1), K)
        self.V = base.copy()
        self.nu = np.linspace(0.0, 1.0, K)
        # coupling: r_i depends on a_i and predecessors i-1..i-rho -> symmetric
        # closure for the support test is the ring of radius rho
        self.C = ring_adj(n, rho, self_loop=True)
    def rewards(self, a, rng, noise=True):
        B, n = a.shape
        own = self.V[a]
        nz = self.nu[a]
        harm = np.zeros((B, n))
        for d in range(1, self.rho + 1):
            harm += nz[:, (np.arange(n) - d) % n]
        r = own - (self.c / self.rho) * harm
        if noise and self.sigma > 0:
            r = r + rng.normal(0, self.sigma, a.shape)
        return r


class DensePairwise(BaseEnv):
    name = "dense_pairwise"
    def __init__(self, n=20, K=4, rho=4, sigma=0.6, seed=0):
        self.n, self.K, self.rho, self.sigma = n, K, rho, sigma
        rng = np.random.default_rng(seed)
        M = rng.uniform(-1, 1, (K, K)); self.M = (M + M.T) / 2
        self.adjC = ring_adj(n, rho, self_loop=False)
        self.C = ring_adj(n, rho, self_loop=True)
    def rewards(self, a, rng, noise=True):
        Mij = self.M[a[:, :, None], a[:, None, :]]
        r = np.einsum("bij,ij->bi", Mij, self.adjC)
        if noise and self.sigma > 0:
            r = r + rng.normal(0, self.sigma, a.shape)
        return r


class BlockCommunity(BaseEnv):
    name = "block_community"
    def __init__(self, n=20, K=4, block=5, sigma=0.5, seed=0):
        self.n, self.K, self.block, self.sigma = n, K, block, sigma
        rng = np.random.default_rng(seed)
        M = rng.uniform(-1, 1, (K, K)); self.M = (M + M.T) / 2
        C = np.zeros((n, n))
        for s in range(0, n, block):
            C[s:s+block, s:s+block] = 1.0
        self.C = C
        self.adjC = C - np.eye(n)
    def rewards(self, a, rng, noise=True):
        Mij = self.M[a[:, :, None], a[:, None, :]]
        r = np.einsum("bij,ij->bi", Mij, self.adjC)
        if noise and self.sigma > 0:
            r = r + rng.normal(0, self.sigma, a.shape)
        return r


REGISTRY = {c.name: c for c in
            [LocalCongestion, DirectedDilemma, DensePairwise, BlockCommunity]}
