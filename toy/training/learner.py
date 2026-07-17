"""
Configurable-support multi-agent PPO learner (PyTorch, GPU).

The ONLY thing that varies across experimental conditions is the pair of
support matrices (S^A, S^R). Everything else is a standard tabular/MLP PPO.

  advantage_i = sum_j S^A[i,j] * (return-to-go_j - baseline_j)
  logw_i      = sum_j S^R[i,j] * (logpi_j - logpi_j^old)
  w_i         = exp(logw_i)                       (product of ratios over S^R)
  L_i         = min(w_i A_i, clip(w_i,1+-eps) A_i)

Effective-step matching (optional): divide the gradient by the mean row-sum of
S^R so that the joint ratio does not merely act as an |S^R|x larger step
(Remark on the team-advantage scalar in the paper). Toggle with match_step.

This learner is deliberately generic: any environment exposing
  reset(batch) -> obs (B,n,obs_dim)
  step(actions) -> reward (B,n), next_obs (B,n,obs_dim), done (bool)
and a fixed coupling adjacency can be trained.
"""
import numpy as np
import torch
import torch.nn as nn


class TabularOrMLPActorCritic(nn.Module):
    """Shared-parameter per-agent actor + centralized-free per-agent critic.
    If obs is a small integer state index, uses an embedding (tabular); else MLP.
    """
    def __init__(self, obs_dim, n_actions, hidden=64, tabular_states=None):
        super().__init__()
        self.tabular = tabular_states is not None
        if self.tabular:
            self.actor = nn.Embedding(tabular_states, n_actions)
            self.critic = nn.Embedding(tabular_states, 1)
            nn.init.zeros_(self.actor.weight)
            nn.init.zeros_(self.critic.weight)
        else:
            self.actor = nn.Sequential(
                nn.Linear(obs_dim, hidden), nn.Tanh(),
                nn.Linear(hidden, hidden), nn.Tanh(),
                nn.Linear(hidden, n_actions))
            self.critic = nn.Sequential(
                nn.Linear(obs_dim, hidden), nn.Tanh(),
                nn.Linear(hidden, hidden), nn.Tanh(),
                nn.Linear(hidden, 1))

    def logits(self, obs):
        if self.tabular:
            return self.actor(obs.long())
        return self.actor(obs)

    def value(self, obs):
        if self.tabular:
            return self.critic(obs.long()).squeeze(-1)
        return self.critic(obs).squeeze(-1)


class SupportPPO:
    def __init__(self, env, SA, SR, device="cpu", lr=3e-3, clip=0.2,
                 gamma=0.95, lam=0.95, epochs=4, match_step=True,
                 ent_coef=0.0, hidden=64, seed=0):
        torch.manual_seed(seed); np.random.seed(seed)
        self.env, self.device = env, torch.device(device)
        self.n, self.K = env.n, env.K
        self.clip, self.gamma, self.lam = clip, gamma, lam
        self.epochs, self.ent_coef = epochs, ent_coef
        self.match_step = match_step
        self.SA = torch.tensor(SA, dtype=torch.float32, device=self.device)
        self.SR = torch.tensor(SR, dtype=torch.float32, device=self.device)
        self.sr_rowsum = float(SR.sum(1).mean())
        tab = getattr(env, "n_states", None)
        self.net = TabularOrMLPActorCritic(
            getattr(env, "obs_dim", 1), self.K, hidden=hidden,
            tabular_states=(tab() if callable(tab) else tab)).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)

    def _dist(self, obs):
        lg = self.net.logits(obs)
        return torch.distributions.Categorical(logits=lg), lg

    @torch.no_grad()
    def rollout(self, batch, horizon):
        env = self.env
        obs = torch.as_tensor(env.reset(batch), device=self.device)  # (B,n,·)/(B,n)
        O, A, R, LP, V = [], [], [], [], []
        for t in range(horizon):
            dist, _ = self._dist(obs)
            a = dist.sample()
            lp = dist.log_prob(a)
            v = self.net.value(obs)
            r, obs2, done = env.step(a.cpu().numpy())
            O.append(obs); A.append(a); R.append(torch.as_tensor(r, device=self.device, dtype=torch.float32))
            LP.append(lp); V.append(v)
            obs = torch.as_tensor(obs2, device=self.device)
            if done:
                break
        return (torch.stack(O), torch.stack(A), torch.stack(R),
                torch.stack(LP), torch.stack(V))

    def _gae(self, R, V):
        # R,V: (T,B,n). advantage per agent, then aggregate by S^A.
        T, B, n = R.shape
        adv = torch.zeros_like(R); last = torch.zeros((B, n), device=self.device)
        for t in reversed(range(T)):
            vnext = V[t+1] if t < T-1 else torch.zeros((B, n), device=self.device)
            delta = R[t] + self.gamma * vnext - V[t]
            last = delta + self.gamma * self.lam * last
            adv[t] = last
        ret = adv + V
        # advantage support aggregation: credit_i = sum_j SA[i,j] adv_j
        adv_agg = torch.einsum("tbn,mn->tbm", adv, self.SA)
        adv_agg = (adv_agg - adv_agg.mean()) / (adv_agg.std() + 1e-8)
        return adv_agg, ret

    def update(self, batch=64, horizon=16):
        O, A, R, LP_old, V = self.rollout(batch, horizon)
        T, B, n = R.shape
        with torch.no_grad():
            adv, ret = self._gae(R, V)
        clipfracs, gnorms = [], []
        for _ in range(self.epochs):
            dist, _ = self._dist(O)
            lp = dist.log_prob(A)                       # (T,B,n)
            dlp = lp - LP_old
            logw = torch.einsum("tbn,mn->tbm", dlp, self.SR)   # ratio support
            w = torch.exp(torch.clamp(logw, -12, 12))
            s1 = w * adv
            s2 = torch.clamp(w, 1-self.clip, 1+self.clip) * adv
            loss_pi = -torch.min(s1, s2).mean()
            v = self.net.value(O)
            loss_v = ((v - ret.detach())**2).mean()
            ent = dist.entropy().mean()
            loss = loss_pi + 0.5*loss_v - self.ent_coef*ent
            self.opt.zero_grad(); loss.backward()
            if self.match_step and self.sr_rowsum > 1:
                for p in self.net.parameters():
                    if p.grad is not None:
                        p.grad /= self.sr_rowsum
            gn = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 10.0)
            self.opt.step()
            with torch.no_grad():
                clipfracs.append(((w-1).abs() > self.clip).float().mean().item())
                gnorms.append(float(gn))
        team_ret = R.sum(-1).sum(0).mean().item()
        return {"team_ret": team_ret, "clipfrac": float(np.mean(clipfracs)),
                "gnorm": float(np.mean(gnorms))}

    def train(self, iters, batch, horizon, log_every=10):
        hist = {"it": [], "ret": [], "clipfrac": []}
        for t in range(iters):
            info = self.update(batch, horizon)
            if t % log_every == 0 or t == iters-1:
                hist["it"].append(t); hist["ret"].append(info["team_ret"])
                hist["clipfrac"].append(info["clipfrac"])
        return hist
