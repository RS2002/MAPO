"""Fig 7 (traffic), 3 seeds: reward, queue, wait, each with a zoom inset on the
three local curves (rho_A=0,1,2) over the last iterations where they nearly coincide."""
import numpy as np, glob, os, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=os.environ.get("DATA","../results/traffic")+"/"
tags=[('advR0',r'$\rho_A{=}0$ (independent)','#1f77b4'),
      ('advR1',r'$\rho_A{=}1$','#2ca02c'),
      ('advR2',r'$\rho_A{=}2$','#9467bd'),
      ('advJoint',r'team ($\rho_A{=}\infty$)','#d62728')]
local=['advR0','advR1','advR2']
colof=dict((t[0],t[2]) for t in tags)
def load(tag):
    fs=sorted(glob.glob(os.path.join(R,f'traffic_adv_{tag}_s*.npz')))
    if not fs: fs=[os.path.join(R,f'traffic_adv_{tag}.npz')]
    RET=[];Q=[];W=[];it=None
    for f in fs:
        if not os.path.exists(f): continue
        D=np.load(f); it=D['it']; RET.append(D['ret']); Q.append(D['queue']); W.append(D['wait'])
    return it,np.array(RET),np.array(Q),np.array(W)

data={t[0]:load(t[0]) for t in tags}
fig,axes=plt.subplots(1,3,figsize=(13.5,3.6))
metrics=[(0,'ret','team reward'),(1,'queue','avg queue length'),(2,'wait','avg waiting time')]
midx={'ret':1,'queue':2,'wait':3}
inset_bounds={'ret':[0.46,0.20,0.50,0.36],
              'queue':[0.42,0.26,0.55,0.40],
              'wait':[0.42,0.30,0.55,0.40]}
i0=140  # zoom start iteration
for col,key,ylab in metrics:
    ax=axes[col]; mi=midx[key]
    for tag,lab,c in tags:
        it,*_=data[tag]; M=data[tag][mi]
        if it is None or len(M)==0: continue
        mu=M.mean(0); sd=M.std(0) if M.shape[0]>1 else np.zeros_like(mu)
        ax.plot(it,mu,color=c,lw=2,label=lab)
        if M.shape[0]>1: ax.fill_between(it,mu-sd,mu+sd,color=c,alpha=0.15)
    ax.set_xlabel('PPO iteration'); ax.set_ylabel(ylab)
    # ---- zoom inset over the three local curves only ----
    axins=ax.inset_axes(inset_bounds[key])
    axins.set_facecolor('white'); axins.patch.set_alpha(1.0)  # opaque: hide team line behind
    for sp in axins.spines.values(): sp.set_zorder(6)
    axins.set_zorder(5)
    lo,hi=[],[]
    for tag in local:
        it,*_=data[tag]; M=data[tag][mi]; mu=M.mean(0); sd=M.std(0)
        axins.plot(it[i0:],mu[i0:],color=colof[tag],lw=1.5)
        axins.fill_between(it[i0:],mu[i0:]-sd[i0:],mu[i0:]+sd[i0:],color=colof[tag],alpha=0.18)
        lo.append((mu[i0:]-sd[i0:]).min()); hi.append((mu[i0:]+sd[i0:]).max())
    pad=(max(hi)-min(lo))*0.10
    axins.set_xlim(it[i0],it[-1]); axins.set_ylim(min(lo)-pad,max(hi)+pad)
    axins.tick_params(labelsize=6); axins.set_title('local, zoom',fontsize=6)
    ax.indicate_inset_zoom(axins,edgecolor='gray',lw=0.8,alpha=0.5)
axes[0].legend(fontsize=7,loc='upper left')
fig.suptitle('Traffic-signal control (196 intersections): team advantage fails on all three metrics; local advantages learn (insets zoom the near-coincident local curves)',fontsize=9.5)
fig.tight_layout(); fig.savefig(os.path.join(R,'..','..','figures','fig_traffic_curves.png'),dpi=150)
print('saved fig_traffic_curves.png (seeds/tag:',{t[0]:data[t[0]][1].shape[0] for t in tags},')')
