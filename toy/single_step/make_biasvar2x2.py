"""Merged Fig 1: 2x2 bias/variance analysis of the two supports.
Top row (support sweeps, from twopanel): (a) advantage radius, (b) ratio radius,
  each showing bias^2 / variance / MSE and the MSE optimum.
Bottom row (matched-support P vs Q, from fig_pq): (c) bias coincides (redundancy),
  (d) variance diverges additive-vs-multiplicative (variance-ordering)."""
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from envs import DensePairwise, ring_adj, _softmax

env=DensePairwise(n=20,K=4,rho=4,sigma=0.6,seed=0)
rng=np.random.default_rng(0)
th_old=0.4*rng.standard_normal((env.n,env.K))
n,K=env.n,env.K
gstar=env.true_gradient(th_old)
theta=th_old+0.5*rng.standard_normal((n,K))
p_old=_softmax(th_old); p=_softmax(theta)
def logp(L,a):
    lse=L-L.max(-1,keepdims=True); lpa=lse-np.log(np.exp(lse).sum(-1,keepdims=True))
    return lpa[np.arange(n)[None,:],a]

# ---- top row: support sweep (bias/var/MSE) ----
radii=list(range(0,n//2+1)); BATCH,REPS=200,150
def sweep(axis):
    b2s,vrs,mse=[],[],[]
    for r in radii:
        S=ring_adj(n,r,self_loop=True); ests=np.zeros((REPS,n,K)); rr=np.random.default_rng(1)
        for t in range(REPS):
            u=rr.random((BATCH,n,1)); a=np.clip((u>np.cumsum(p_old[None],-1)).sum(-1),0,K-1)
            rw=env.rewards(a,rr); dlp=logp(theta,a)-logp(th_old,a)
            if axis=='adv':
                A=rw@S.T; ratio=np.exp(np.clip(dlp,-15,15)); w=ratio*A
            else:
                A=rw; grp=dlp@S.T; ratio=np.exp(np.clip(grp,-15,15)); w=(ratio*A)@S
            ests[t]=(w[:,:,None]*(np.eye(K)[a]-p[None])).mean(0)
        m=ests.mean(0); b2s.append(float(((m-gstar)**2).sum())); vrs.append(float(ests.var(0).sum()))
        mse.append(b2s[-1]+vrs[-1])
    return np.array(b2s),np.array(vrs),np.array(mse)
bA,vA,mA=sweep('adv'); bR,vR,mR=sweep('ratio')

# ---- bottom row: matched-support P vs Q ----
radii2=[1,2,3,4,6,8,10]; sizes=[]; biasP=[];biasQ=[];varP=[];varQ=[]
REPS2,BATCH2=200,64
for r in radii2:
    S=ring_adj(n,r,self_loop=True); sizes.append(int(S[0].sum()))
    def run(path):
        rr=np.random.default_rng(1); ests=np.zeros((REPS2,n,K))
        for t in range(REPS2):
            u=rr.random((BATCH2,n,1)); a=np.clip((u>np.cumsum(p_old[None],-1)).sum(-1),0,K-1)
            rw=env.rewards(a,rr); dlp=logp(theta,a)-logp(th_old,a)
            if path=='P': A=rw@S.T; ratio=np.exp(np.clip(dlp,-15,15)); w=ratio*A
            else: A=rw; grp=dlp@S.T; ratio=np.exp(np.clip(grp,-15,15)); w=(ratio*A)@S
            ests[t]=(w[:,:,None]*(np.eye(K)[a]-p[None])).mean(0)
        m=ests.mean(0); return float(((m-gstar)**2).sum()),float(ests.var(0).sum())
    bP,vP=run('P'); bQ,vQ=run('Q'); biasP.append(bP);biasQ.append(bQ);varP.append(vP);varQ.append(vQ)

fig,ax=plt.subplots(2,2,figsize=(11,7.4))
# (a) advantage sweep
a_=ax[0,0]
a_.plot(radii,bA,'o-',color='#1f77b4',label='bias$^2$'); a_.plot(radii,vA,'s-',color='#ff7f0e',label='variance')
a_.plot(radii,mA,'^-',color='#2ca02c',lw=2.2,label='MSE')
i=int(np.argmin(mA)); a_.scatter([radii[i]],[mA[i]],s=120,facecolors='none',edgecolors='k',zorder=6,label='MSE optimum')
a_.axvline(env.rho,color='r',ls='--',lw=1.2,label=f'coupling $\\rho^\\star$={env.rho}')
a_.set_yscale('log'); a_.set_xlabel('advantage support radius $\\rho_A$'); a_.set_ylabel('gradient error (log)')
a_.set_title('(a) advantage support (ratio per-agent)',fontsize=10); a_.legend(fontsize=7,loc='lower left')
# (b) ratio sweep
a_=ax[0,1]
a_.plot(radii,bR,'o-',color='#1f77b4',label='bias$^2$'); a_.plot(radii,vR,'s-',color='#ff7f0e',label='variance')
a_.plot(radii,mR,'^-',color='#2ca02c',lw=2.2,label='MSE')
i=int(np.argmin(mR)); a_.scatter([radii[i]],[mR[i]],s=120,facecolors='none',edgecolors='k',zorder=6,label='MSE optimum')
a_.axvline(env.rho,color='r',ls='--',lw=1.2,label=f'coupling $\\rho^\\star$={env.rho}')
a_.set_yscale('log'); a_.set_xlabel('ratio support radius $\\rho_R$')
a_.set_title('(b) ratio support (advantage per-agent)',fontsize=10); a_.legend(fontsize=7,loc='lower left')
# (c) P/Q bias
a_=ax[1,0]
a_.plot(sizes,biasP,'s-',color='#1f77b4',label='advantage path $\\mathbf{P}$')
a_.plot(sizes,biasQ,'o-',color='#d62728',label='ratio path $\mathbf{Q}$',zorder=5)
a_.set_yscale('log'); a_.set_xlabel('effective support size $|\\tilde S_i|$'); a_.set_ylabel('gradient bias$^2$ (log)')
a_.set_title('(c) bias: identical for both routes (redundancy)',fontsize=10); a_.legend(fontsize=8,loc='upper right')
# (d) P/Q variance
a_=ax[1,1]
a_.plot(sizes,varP,'s-',color='#1f77b4',label='advantage path $\\mathbf{P}$ (sum)')
a_.plot(sizes,varQ,'o-',color='#d62728',label='ratio path $\\mathbf{Q}$ (product)')
for x,q,pp in zip(sizes,varQ,varP):
    a_.annotate(f'{q/pp:.0f}$\\times$',(x,q),fontsize=7,xytext=(2,3),textcoords='offset points',color='#d62728')
a_.set_yscale('log'); a_.set_xlabel('effective support size $|\\tilde S_i|$'); a_.set_ylabel('gradient variance (log)')
a_.set_title('(d) variance: additive vs multiplicative (ordering)',fontsize=10); a_.legend(fontsize=8,loc='upper left')
fig.suptitle('Both supports reduce the same bias; only the ratio inflates variance multiplicatively---so its MSE-optimal support is smaller',fontsize=10.5)
fig.tight_layout(rect=[0,0,1,0.97]); fig.savefig('../fig_biasvar.png',dpi=145)
print('saved fig_biasvar.png')
