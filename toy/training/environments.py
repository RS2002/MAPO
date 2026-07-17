"""
Batched episodic cooperative environments with KNOWN coupling graphs, for the
credit-support study. Each exposes:
  n, K, obs_dim, n_states (int, for tabular actor over phase index)
  coupling_adj  : (n,n) 0/1 base adjacency (no self-loop) = ground-truth graph
  coupling_radius : int (the rho^star)
  reset(B) -> obs (B,n) int phase-index states
  step(actions:(B,n) int) -> reward (B,n), next_obs (B,n), done bool

Families (each a genuine finite-horizon Markov game via a cycling phase):
  DirectedDilemma : directed externality (nuisance to rho successors) -> the
                    advantage support MUST cover successors to reach the social
                    optimum. Advantage radius changes the learned outcome.
  DensePairwise   : symmetric pairwise payoff over a ring radius rho.
  LocalCongestion : self-internalizing congestion (boundary case: independent
                    advantage already suffices; documents where the rule stops).
  BlockCommunity  : non-geometric block coupling (community structure).
Coupling strength / radius / n are all constructor arguments.
"""
import numpy as np


def _ring(n, r, self_loop=False):
    A = np.zeros((n, n)); r = int(min(r, n // 2))
    for i in range(n):
        for d in range(1, r + 1):
            A[i, (i + d) % n] = 1; A[i, (i - d) % n] = 1
    if self_loop:
        np.fill_diagonal(A, 1.0)
    return A


class _Base:
    obs_dim = 1
    def n_states(self):
        return self.P
    def reset(self, B):
        self.B = B
        self.p = np.random.randint(0, self.P, size=B)
        self.t = 0
        return self._obs()
    def _obs(self):
        # every agent observes the (shared) phase index -> (B, n)
        return np.broadcast_to(self.p[:, None], (self.B, self.n)).copy()
    def _advance(self):
        self.p = (self.p + 1) % self.P; self.t += 1
        return self.t >= self.H


class DirectedDilemma(_Base):
    name = "directed_dilemma"
    def __init__(self, n=12, K=3, rho=2, c=3.0, sigma=0.1, horizon=16, seed=0):
        self.n, self.K, self.P, self.rho = n, K, 3, rho
        self.c, self.sigma, self.H = c, sigma, horizon
        self.V = np.linspace(0.5, 0.5 + (K - 1), K)
        self.nu = np.linspace(0.0, 1.0, K)
        self.coupling_adj = _ring(n, rho, self_loop=False)
        self.coupling_radius = rho
    def step(self, a):
        B, n = a.shape if a.ndim == 2 else (self.B, self.n)
        own = self.V[a]; nz = self.nu[a]
        harm = np.zeros((self.B, self.n))
        for d in range(1, self.rho + 1):
            harm += nz[:, (np.arange(self.n) - d) % self.n]
        r = own - (self.c / self.rho) * harm
        if self.sigma > 0:
            r = r + np.random.normal(0, self.sigma, (self.B, self.n))
        done = self._advance()
        return r, self._obs(), done


class DensePairwise(_Base):
    name = "dense_pairwise"
    def __init__(self, n=20, K=4, rho=4, sigma=0.3, horizon=16, seed=0):
        self.n, self.K, self.P, self.rho = n, K, 3, rho
        self.sigma, self.H = sigma, horizon
        rng = np.random.default_rng(seed)
        M = rng.uniform(-1, 1, (self.P, K, K)); self.M = (M + M.transpose(0,2,1))/2
        self.adjC = _ring(n, rho, self_loop=False)
        self.coupling_adj = self.adjC.copy(); self.coupling_radius = rho
    def step(self, a):
        Mp = self.M[self.p]                                # (B,K,K)
        Mij = Mp[np.arange(self.B)[:,None,None], a[:,:,None], a[:,None,:]]
        r = np.einsum("bij,ij->bi", Mij, self.adjC)
        if self.sigma > 0:
            r = r + np.random.normal(0, self.sigma, (self.B, self.n))
        done = self._advance()
        return r, self._obs(), done


class LocalCongestion(_Base):
    name = "local_congestion"
    def __init__(self, n=20, K=3, rho=2, sigma=0.12, horizon=16, seed=0):
        self.n, self.K, self.P, self.rho = n, K, 3, rho
        self.sigma, self.H = sigma, horizon
        rng = np.random.default_rng(seed)
        self.val = rng.uniform(0.3, 2.5, size=(self.P, K))
        self.C = _ring(n, rho, self_loop=True)
        self.coupling_adj = _ring(n, rho, self_loop=False)
        self.coupling_radius = rho
    def step(self, a):
        same = (a[:, :, None] == a[:, None, :]).astype(float)
        occ = np.einsum("bij,ij->bi", same, self.C)
        r = self.val[self.p[:, None], a] / np.maximum(occ, 1.0)
        if self.sigma > 0:
            r = r + np.random.normal(0, self.sigma, (self.B, self.n))
        done = self._advance()
        return r, self._obs(), done


class BlockCommunity(_Base):
    name = "block_community"
    def __init__(self, n=20, K=4, block=5, sigma=0.3, horizon=16, seed=0):
        self.n, self.K, self.P, self.block = n, K, 3, block
        self.sigma, self.H = sigma, horizon
        rng = np.random.default_rng(seed)
        M = rng.uniform(-1, 1, (self.P, K, K)); self.M = (M + M.transpose(0,2,1))/2
        C = np.zeros((n, n))
        for s in range(0, n, block):
            C[s:s+block, s:s+block] = 1.0
        self.adjC = C - np.eye(n)
        self.coupling_adj = self.adjC.copy()
        self.coupling_radius = 1  # within-block = 1 hop on the block graph
    def step(self, a):
        Mp = self.M[self.p]
        Mij = Mp[np.arange(self.B)[:,None,None], a[:,:,None], a[:,None,:]]
        r = np.einsum("bij,ij->bi", Mij, self.adjC)
        if self.sigma > 0:
            r = r + np.random.normal(0, self.sigma, (self.B, self.n))
        done = self._advance()
        return r, self._obs(), done


REGISTRY = {c.name: c for c in
            [DirectedDilemma, DensePairwise, LocalCongestion, BlockCommunity]}
