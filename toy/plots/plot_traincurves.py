"""Fig 4 (advantage training curves), matched to Fig 5 (ratio) styling, plus a
contrast note: enlarging the ADVANTAGE support can change the outcome, unlike the
ratio support in Fig 5. Color semantics: smallest support=red, joint=blue."""
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import os
R=os.environ.get("DATA","../../results/toy")+"/"
files={'directed_dilemma':'advsweep_directed_dilemma_n20.npz',
       'dense_pairwise':'advsweep_dense_pairwise_n24.npz',
       'local_congestion':'advsweep_local_congestion_n20.npz',
       'block_community':'advsweep_block_community_n20.npz'}
titles={'directed_dilemma':'Directed dilemma','dense_pairwise':'Dense pairwise',
        'local_congestion':'Local congestion','block_community':'Block community'}
order=['directed_dilemma','dense_pairwise','local_congestion','block_community']
fig,axes=plt.subplots(1,4,figsize=(15,3.4))
for ax,fam in zip(axes,order):
    D=np.load(R+files[fam]); it=D['it']; rmax=int(D['radii'].max()); cr=int(D['coupling'])
    series=[('rho_0','#d62728',r'$\rho_A=0$ (indep)'),
            ('rho_%d'%cr,'#2ca02c',r'$\rho_A=%d$ (=coupling)'%cr),
            ('rho_%d'%rmax,'#1f77b4','joint')]
    for key,c,lab in series:
        C=D[key]; mu=C.mean(0); sd=C.std(0)
        ax.plot(it,mu,color=c,lw=2,label=lab); ax.fill_between(it,mu-sd,mu+sd,color=c,alpha=0.15)
    ax.set_title(titles[fam],fontsize=10); ax.set_xlabel('PPO iteration')
    ax.legend(fontsize=7,loc='lower right')
axes[0].set_ylabel('team return')
fig.suptitle('Advantage-support training curves (per-agent ratio): indep / coupling-radius / joint advantage',fontsize=11,y=0.995)
fig.text(0.5,0.915,
         r'Contrast with Fig. 5 (ratio): enlarging the $\bf{advantage}$ support $\bf{can}$ change the outcome '
         r'(directed dilemma, left panel)---the ratio support never does.',
         ha='center',va='top',fontsize=8.5,style='italic')
fig.tight_layout(rect=[0,0,1,0.89])
fig.savefig(os.path.join(R,'..','..','figures','fig_traincurves.png'),dpi=140); print('saved fig_traincurves.png')
