"""
Configurable-support MAPPO for sumo_rl traffic-signal control.

Replaces the CMAT agent with a standard shared-parameter MLP actor-critic whose
ONLY experimental knobs are the advantage-support matrix S^A and the ratio-
support matrix S^R, both built from the road-network coupling graph and a
radius. This mirrors exactly the toy learner (pkg/learner.py) so traffic results
plug into the same claims:

  advantage_i = sum_j S^A[i,j] (return-to-go_j - baseline_j)
  logw_i      = sum_j S^R[i,j] (logpi_j - logpi_j^old)
  w_i         = exp(logw_i)
  L_i         = min(w_i A_i, clip(w_i,1+-eps) A_i)

Supports are built by k-hop expansion on the coupling graph:
  radius 0            -> per-agent (identity)
  radius r            -> r-hop neighborhood
  radius >= diameter  -> joint (all-ones)

Reuses the user's env loop shape (reset -> act -> step) but with a clean buffer.
"""
import numpy as np
import torch
import torch.nn as nn


# ----------------------------- supports --------------------------------------
def khop_support(adj0, k):
    n = adj0.shape[0]
    A = (adj0 > 0).astype(float); np.fill_diagonal(A, 0.0)
    reach = np.eye(n); frontier = np.eye(n)
    for _ in range(int(k)):
        frontier = (frontier @ A > 0).astype(float)
        reach = ((reach + frontier) > 0).astype(float)
    return reach


def build_support(coupling_adj, spec):
    n = coupling_adj.shape[0]
    if spec == "indep":
        return np.eye(n)
    if spec == "joint":
        return np.ones((n, n))
    return khop_support(coupling_adj, int(spec))


# ----------------------------- network ---------------------------------------
class ActorCritic(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=64):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, n_actions))
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1))

    def forward(self, obs):                 # obs (..., obs_dim)
        return self.actor(obs), self.critic(obs).squeeze(-1)


# ----------------------------- learner ---------------------------------------
class SupportMAPPO:
    """Configurable-support MAPPO. Environment-agnostic given a coupling graph
    and an obs/act interface matching sumo_rl (dict per agent)."""

    def __init__(self, env, agent_ids, coupling_adj, adv_spec, ratio_spec,
                 device="cpu", lr=3e-4, clip=0.2, gamma=0.99, lam=0.95,
                 epochs=10, hidden=64, match_step=True, ent_coef=0.01,
                 add_timestep=True, horizon=60, seed=0):
        torch.manual_seed(seed); np.random.seed(seed)
        self.env = env; self.ids = sorted(agent_ids); self.n = len(self.ids)
        self.device = torch.device(device)
        self.clip, self.gamma, self.lam = clip, gamma, lam
        self.epochs, self.ent_coef = epochs, ent_coef
        self.match_step, self.add_timestep, self.H = match_step, add_timestep, horizon
        a0 = self.ids[0]
        self.obs_dim = env.observation_spaces[a0].shape[0] + (1 if add_timestep else 0)
        self.K = env.action_spaces[a0].n
        self.net = ActorCritic(self.obs_dim, self.K, hidden).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        SA = build_support(coupling_adj, adv_spec)
        SR = build_support(coupling_adj, ratio_spec)
        self.SA = torch.tensor(SA, dtype=torch.float32, device=self.device)
        self.SR = torch.tensor(SR, dtype=torch.float32, device=self.device)
        self.sr_rowsum = float(SR.sum(1).mean())
        self.step_i = 0

    # --- observation stacking ---
    def _obs_mat(self, observe):
        x = np.stack([observe[t] for t in self.ids])           # (n, obs_raw)
        if self.add_timestep:
            ts = np.full((self.n, 1), self.step_i / self.H)
            x = np.concatenate([x, ts], -1)
        return torch.tensor(x, dtype=torch.float32, device=self.device)  # (n,obs)

    @torch.no_grad()
    def rollout(self):
        observe, _ = self.env.reset(); self.step_i = 0
        O, A, R, LP, V = [], [], [], [], []
        for t in range(self.H):
            obs = self._obs_mat(observe)                       # (n,obs)
            logits, value = self.net(obs)                      # (n,K),(n)
            dist = torch.distributions.Categorical(logits=logits)
            a = dist.sample()                                  # (n)
            lp = dist.log_prob(a)                              # (n)
            adict = {t_id: int(ai) for t_id, ai in zip(self.ids, a.cpu().numpy())}
            nobs, rewards, dones, _, _ = self.env.step(adict)
            r = torch.tensor([rewards[t_id] for t_id in self.ids],
                             dtype=torch.float32, device=self.device)
            O.append(obs); A.append(a); R.append(r); LP.append(lp); V.append(value)
            observe = nobs; self.step_i += 1
            if any(dones.values()):
                break
        return (torch.stack(O), torch.stack(A), torch.stack(R),
                torch.stack(LP), torch.stack(V))               # each (T,n,·)

    def _gae(self, R, V):
        T, n = R.shape
        adv = torch.zeros_like(R); last = torch.zeros(n, device=self.device)
        for t in reversed(range(T)):
            vnext = V[t+1] if t < T-1 else torch.zeros(n, device=self.device)
            delta = R[t] + self.gamma * vnext - V[t]
            last = delta + self.gamma * self.lam * last
            adv[t] = last
        ret = adv + V
        adv_agg = torch.einsum("tn,mn->tm", adv, self.SA)      # advantage support
        adv_agg = (adv_agg - adv_agg.mean()) / (adv_agg.std() + 1e-8)
        return adv_agg, ret

    def update(self):
        O, A, R, LP_old, V = self.rollout()
        T, n = R.shape
        with torch.no_grad():
            adv, ret = self._gae(R, V)
        cfs = []
        for _ in range(self.epochs):
            logits, value = self.net(O)                        # (T,n,K),(T,n)
            dist = torch.distributions.Categorical(logits=logits)
            lp = dist.log_prob(A)                              # (T,n)
            dlp = lp - LP_old
            logw = torch.einsum("tn,mn->tm", dlp, self.SR)     # ratio support
            w = torch.exp(torch.clamp(logw, -12, 12))
            s1 = w * adv; s2 = torch.clamp(w, 1-self.clip, 1+self.clip) * adv
            loss_pi = -torch.min(s1, s2).mean()
            loss_v = ((value - ret.detach())**2).mean()
            ent = dist.entropy().mean()
            loss = loss_pi + 0.5*loss_v - self.ent_coef*ent
            self.opt.zero_grad(); loss.backward()
            if self.match_step and self.sr_rowsum > 1:
                for p in self.net.parameters():
                    if p.grad is not None:
                        p.grad /= self.sr_rowsum
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.opt.step()
            with torch.no_grad():
                cfs.append(((w-1).abs() > self.clip).float().mean().item())
        return {"team_ret": float(R.sum(-1).sum(0).mean().item()),
                "clipfrac": float(np.mean(cfs))}

    def train(self, iters, log_every=1, logger=None):
        hist = {"it": [], "ret": [], "clipfrac": []}
        for t in range(iters):
            info = self.update()
            if t % log_every == 0 or t == iters-1:
                hist["it"].append(t); hist["ret"].append(info["team_ret"])
                hist["clipfrac"].append(info["clipfrac"])
                if logger: logger(t, info)
        return hist
