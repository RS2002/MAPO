"""
Self-contained NUMPY training runner mirroring pkg/learner.py's support logic
(verified in supports.py). Produces ratio_sweep and scaling results for the two
missing families (local_congestion, block_community) so all four families have
Fig-4-ratio and Fig-5 curves. Tabular softmax actor + phase baseline PPO.
"""
import numpy as np
from pkg.environments import REGISTRY
from pkg.supports import support_from_spec

def softmax(L):
    z=L-L.max(-1,keepdims=True); e=np.exp(z); return e/e.sum(-1,keepdims=True)

def train(env_name, n, adv_spec, ratio_spec, iters=500, seed=0, lr=3e-3,
          clip=0.2, gamma=0.95, lam=0.95, epochs=6, batch=64, match_step=True,
          rho=2, c=3.0):
    rng=np.random.default_rng(seed)
    np.random.seed(seed)
    cls=REGISTRY[env_name]
    if env_name=='block_community':
        env=cls(n=n, sigma=0.3, horizon=16)
    elif env_name=='directed_dilemma':
        env=cls(n=n, rho=rho, c=c, sigma=0.1, horizon=16)
    else:
        env=cls(n=n, rho=rho, sigma=0.3, horizon=16)
    P,K,H=env.P,env.K,env.H
    C=env.coupling_adj
    SA=support_from_spec(C, adv_spec, n); SR=support_from_spec(C, ratio_spec, n)
    sr_row=float(SR.sum(1).mean())
    logits=np.zeros((n,P,K)); Vph=np.zeros(P)
    def act_logits(obs):  # obs (B,n) phase idx
        return logits[np.arange(n)[None,:], obs]     # (B,n,K)
    rets=[]; clips=[]; its=[]
    for it in range(iters):
        # rollout
        B=batch; p=env.reset(B); Os=[];As=[];Rs=[]
        for t in range(H):
            lg=act_logits(p); pr=softmax(lg)
            u=rng.random((B,n,1)); a=np.clip((u>np.cumsum(pr,-1)).sum(-1),0,K-1)
            r,p2,done=env.step(a)
            Os.append(p.copy()); As.append(a); Rs.append(r); p=p2
            if done: break
        O=np.array(Os); A=np.array(As); R=np.array(Rs)  # (T,B,n),(T,B,n),(T,B,n)
        T=O.shape[0]
        # value per phase
        Vt=Vph[O]                                   # (T,B,n) via phase idx
        # GAE per agent, then aggregate by SA
        adv=np.zeros((T,B,n)); last=np.zeros((B,n))
        for t in reversed(range(T)):
            vnext=Vt[t+1] if t<T-1 else np.zeros((B,n))
            delta=R[t]+gamma*vnext-Vt[t]
            last=delta+gamma*lam*last; adv[t]=last
        ret=adv+Vt
        adv_agg=np.einsum('tbn,mn->tbm',adv,SA)
        adv_agg=(adv_agg-adv_agg.mean())/(adv_agg.std()+1e-8)
        p_old=softmax(logits[np.arange(n)[None,None,:],O])  # (T,B,n,K)
        lp_old=np.take_along_axis(np.log(p_old+1e-12),A[...,None],-1)[...,0]
        cfs=[]
        for _ in range(epochs):
            pr=softmax(logits[np.arange(n)[None,None,:],O])
            lp=np.take_along_axis(np.log(pr+1e-12),A[...,None],-1)[...,0]
            dlp=lp-lp_old
            logw=np.einsum('tbn,mn->tbm',dlp,SR); w=np.exp(np.clip(logw,-12,12))
            s1=w*adv_agg; s2=np.clip(w,1-clip,1+clip)*adv_agg
            use1=(s1<=s2); coef=np.where(use1,adv_agg,0.0)*w
            sc=np.eye(K)[A]-pr                      # (T,B,n,K)
            wgt=np.einsum('tbn,mn->tbm',coef,SR)
            g=wgt[...,None]*sc                       # (T,B,n,K)
            grad=np.zeros_like(logits)
            idn=np.broadcast_to(np.arange(n)[None,None,:],O.shape)
            np.add.at(grad,(idn,O),g)
            grad/=(T*B)
            if match_step and sr_row>1: grad/=sr_row
            logits+=lr*grad
            cfs.append(float((np.abs(w-1)>clip).mean()))
        # critic update (phase baseline = mean return-to-go per phase)
        for ph in range(P):
            m=(O==ph)
            if m.any(): Vph[ph]+=0.1*(ret[m].mean()-Vph[ph])
        if it%10==0 or it==iters-1:
            its.append(it); rets.append(float(R.sum(-1).sum(0).mean())); clips.append(float(np.mean(cfs)))
    return np.array(its),np.array(rets),np.array(clips)
