"""Fig 6: agent-count scaling, all four families, standard vs off-policy stress.
Main axis: joint/per-agent return RATIO with vertical error bars (seed std,
propagated); right axis: joint clip fraction (dashed). Server data for
dilemma/pairwise, numpy data for the other two families. The dense_pairwise
standard n=320 point is filled from a short numpy run (ratio is dimensionless)."""
import numpy as np, os, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os
R=os.environ.get("DATA","../../results/toy")+"/"
order=['directed_dilemma','dense_pairwise','local_congestion','block_community']
titles={'directed_dilemma':'Directed dilemma','dense_pairwise':'Dense pairwise',
        'local_congestion':'Local congestion','block_community':'Block community'}

def ratio_err(pf,ps,jf,js):
    pf=np.asarray(pf,float); jf=np.asarray(jf,float)
    r=jf/pf
    sr=r*np.sqrt((np.asarray(js,float)/np.maximum(jf,1e-9))**2+(np.asarray(ps,float)/np.maximum(pf,1e-9))**2)
    return r,sr

def load_server(fam):
    out={}
    for cfg,suf in [('std',''),('stress','_stress')]:
        D=np.load(R+f'scaling_{fam}{suf}.npz')
        ns=D['ns'].astype(float); pf=D['per_f'].copy(); ps=D['per_s'].copy()
        jf=D['joint_f'].copy(); js=D['joint_s'].copy(); cf=D['joint_cf'].copy()
        # fill dense_pairwise standard n=320 from the short numpy supplement
        if fam=='dense_pairwise' and cfg=='std' and 320.0 not in ns:
            f=R+'dp_std_n320.npz'
            if os.path.exists(f):
                E=np.load(f)
                per=np.array([float(E['per_0']),float(E['per_1'])])
                joi=np.array([float(E['joint_0']),float(E['joint_1'])])
                clj=np.mean([float(E['clip_0']),float(E['clip_1'])])
                ns=np.append(ns,320.0); pf=np.append(pf,per.mean()); ps=np.append(ps,per.std())
                jf=np.append(jf,joi.mean()); js=np.append(js,joi.std()); cf=np.append(cf,clj)
        r,sr=ratio_err(pf,ps,jf,js)
        out[cfg]=(ns,r,sr,cf)
    return out

def load_np(fam):
    D=np.load(R+f'npscale2_{fam}.npz'); res={}
    for cfg in ['std','stress']:
        ns=sorted({int(k.split('_')[2]) for k in D.files if k.startswith(cfg+'_per_') and not k.endswith('clip')})
        r=[]; sr=[]; cf=[]
        for n in ns:
            per=np.array([float(D[f'{cfg}_per_{n}_{s}']) for s in [0,1]])
            joi=np.array([float(D[f'{cfg}_joint_{n}_{s}']) for s in [0,1]])
            cl =np.array([float(D[f'{cfg}_joint_{n}_{s}_clip']) for s in [0,1]])
            ri,sri=ratio_err(per.mean(),per.std(),joi.mean(),joi.std())
            r.append(ri); sr.append(sri); cf.append(cl.mean())
        res[cfg]=(np.array(ns,float),np.array(r),np.array(sr),np.array(cf))
    return res

fig,axes=plt.subplots(1,4,figsize=(15,3.6))
for ax,fam in zip(axes,order):
    data=load_server(fam) if fam in ('directed_dilemma','dense_pairwise') else load_np(fam)
    ax2=ax.twinx()
    for cfg,col in [('std','#1f77b4'),('stress','#d62728')]:
        ns,r,sr,cf=data[cfg]
        ax.errorbar(ns,r,yerr=sr,fmt='-o',color=col,ms=4,lw=2,capsize=3,elinewidth=1.2,label=f'{cfg} return ratio')
        ax2.plot(ns,cf,'--s',color=col,ms=3,lw=1.3,alpha=0.6)
    ax.set_xscale('log'); ax.set_xlabel('number of agents $n$'); ax.set_title(titles[fam],fontsize=10)
    ax.set_ylim(0.5,1.10); ax.axhline(1.0,color='gray',lw=0.6,ls=':')
    ax2.set_ylim(0,0.6)
    if fam==order[0]: ax.set_ylabel('joint / per-agent return')
    if fam==order[-1]: ax2.set_ylabel('joint clip fraction')
axes[0].plot([],[],'-o',color='#1f77b4',label='standard'); axes[0].plot([],[],'-o',color='#d62728',label='stress')
axes[0].legend(fontsize=7,loc='lower left')
fig.suptitle('Scaling: joint-ratio return degrades and clipping (dashed) rises only under off-policy stress (red); error bars are $\\pm1$ std over seeds',fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(R,'..','..','figures','fig_scaling.png'),dpi=140); print('saved fig_scaling.png')
