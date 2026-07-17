"""Fig 2 (advantage-support sweep): final team return vs advantage radius rho_A,
across the four coupling families, with the coupling radius marked.
Data: advsweep_<family>_n<N>.npz  (produced by toy/training/run_experiment.py --exp advantage_sweep).
Usage:  DATA=../../results/toy python plot_advsweep.py
"""
import numpy as np, os, glob, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
DATA=os.environ.get("DATA","../../results/toy")
files={'directed_dilemma':'advsweep_directed_dilemma_n20.npz',
       'dense_pairwise':'advsweep_dense_pairwise_n24.npz',
       'local_congestion':'advsweep_local_congestion_n20.npz',
       'block_community':'advsweep_block_community_n20.npz'}
titles={'directed_dilemma':'Directed dilemma','dense_pairwise':'Dense pairwise',
        'local_congestion':'Local congestion','block_community':'Block community'}
order=['directed_dilemma','dense_pairwise','local_congestion','block_community']
fig,axes=plt.subplots(1,4,figsize=(15,3.4))
for ax,fam in zip(axes,order):
    D=np.load(os.path.join(DATA,files[fam])); radii=D['radii']; cr=int(D['coupling'])
    mu=[]; sd=[]
    for r in radii:
        C=D[f'rho_{r}'][:,-5:].mean(1)   # final return per seed
        mu.append(C.mean()); sd.append(C.std())
    mu=np.array(mu); sd=np.array(sd)
    ax.errorbar(radii,mu,yerr=sd,fmt='-o',color='#1f77b4',ms=4,capsize=3,lw=2)
    ax.axvline(cr,color='r',ls='--',lw=1.2,label=f'coupling $\\rho^\\star$={cr}')
    ax.set_title(titles[fam],fontsize=10); ax.set_xlabel('advantage radius $\\rho_A$')
    ax.legend(fontsize=8,loc='best')
axes[0].set_ylabel('final team return')
fig.suptitle('Advantage-support sweep (per-agent ratio) across four coupling families',fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(DATA,'..','..','figures','fig_advsweep.png'),dpi=140)
print('saved fig_advsweep.png')
