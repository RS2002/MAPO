"""Fig 5 (ratio redundancy): ratio-support training curves, 4 families, shaded bands.
Color semantics match Fig 4 (advantage): smallest support = red, joint = blue."""
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os
R=os.environ.get("DATA","../../results/toy")+"/"
srv={'directed_dilemma':'ratiosweep_directed_dilemma_n20.npz',
     'dense_pairwise':'ratiosweep_dense_pairwise_n24.npz'}
npd={'local_congestion':'npret_local_congestion.npz',
     'block_community':'npret_block_community.npz'}
titles={'directed_dilemma':'Directed dilemma','dense_pairwise':'Dense pairwise',
        'local_congestion':'Local congestion','block_community':'Block community'}
order=['directed_dilemma','dense_pairwise','local_congestion','block_community']
fig,axes=plt.subplots(1,4,figsize=(15,3.4))
for ax,fam in zip(axes,order):
    f=srv.get(fam) or npd.get(fam)
    D=np.load(R+f); it=D['it']
    for tag,c,lab in [('indep','#d62728',r'$\rho_R=0$ (per-agent)'),
                      ('nbr','#2ca02c',r'$\rho_R$ (=coupling)'),
                      ('joint','#1f77b4','joint')]:
        C=D['ret_'+tag]; mu=C.mean(0); sd=C.std(0)
        ax.plot(it,mu,color=c,lw=2,label=lab); ax.fill_between(it,mu-sd,mu+sd,color=c,alpha=0.15)
    ax.set_title(titles[fam],fontsize=10); ax.set_xlabel('PPO iteration')
    ax.legend(fontsize=7,loc='lower right')
axes[0].set_ylabel('team return')
fig.suptitle('Ratio-support redundancy (team advantage): per-agent / coupling-radius / joint ratio coincide',fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(R,'..','..','figures','fig_ratiocurves.png'),dpi=140)
print('saved fig_ratiocurves.png')
