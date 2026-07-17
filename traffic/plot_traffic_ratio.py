"""Fig 7 + Table 3 (traffic ratio-support study): two advantage baselines
(1-hop neighborhood / independent), each sweeping the ratio support over
per-agent / 1-hop / 2-hop / joint. Prints the LaTeX table rows and saves the 2x3
figure. Data: traffic_ratio_rat{Indep,Nbr,Nbr2,Joint}[_A0]_s{0,1,2}.npz
Usage:  DATA=../results/traffic python plot_traffic_ratio.py
"""
import numpy as np, glob, os, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
DATA=os.environ.get("DATA","../results/traffic")
def load(tag):
    fs=sorted(glob.glob(os.path.join(DATA,f"traffic_ratio_{tag}_s[0-9].npz")))
    if not fs: return None,None
    Q=[np.load(f) for f in fs]
    return {k:np.array([d[k] for d in Q]) for k in ("ret","queue","wait","clip")}, Q[0]["it"]
# (label, colour, nbr-baseline tag, indep-baseline tag)
rows=[("per-agent ($\\rho_R{=}0$)","#1f77b4","ratIndep","ratIndep_A0"),
      ("1-hop","#2ca02c","ratNbr","ratNbr_A0"),
      ("2-hop","#9467bd","ratNbr2","ratNbr2_A0"),
      ("joint (196-way)","#d62728","ratJoint","ratJoint_A0")]
bases=[("neighborhood advantage",0),("independent advantage",1)]
metrics=[("ret","team reward"),("queue","avg queue"),("wait","avg waiting time")]
fig,ax=plt.subplots(2,3,figsize=(15,7))
for bi,(btitle,_) in enumerate(bases):
    for mi,(mk,ml) in enumerate(metrics):
        a=ax[bi,mi]
        for lab,c,tn,ta in rows:
            D,it=load(tn if bi==0 else ta)
            if D is None: print("MISSING",tn if bi==0 else ta); continue
            M=D[mk]; mu=M.mean(0); sd=M.std(0)
            a.plot(it,mu,color=c,lw=2,label=lab); a.fill_between(it,mu-sd,mu+sd,color=c,alpha=0.15)
        a.set_title(f"{btitle}: {ml}",fontsize=10); a.set_xlabel("PPO iteration")
        if mi==0: a.set_ylabel(ml)
        if bi==0 and mi==0: a.legend(fontsize=7,loc='center right')
fig.suptitle("Ratio-support study on the traffic network (standard config): 0/1/2-hop ratios coincide; the joint 196-way ratio collapses, under either advantage baseline",fontsize=10.5)
fig.tight_layout(rect=[0,0,1,0.96]); fig.savefig(os.path.join(DATA,'..','..','figures','fig_traffic_ratio.png'),dpi=140)
print("saved fig_traffic_ratio.png")
# LaTeX table rows (Table 3), last 20% of training
def rowvals(tag):
    D,it=load(tag); k=max(1,int(0.2*len(it)))
    def ms(x): v=x[:,-k:].mean(1); return v.mean(),v.std()
    r=ms(D["ret"]);q=ms(D["queue"]);w=ms(D["wait"]);c=D["clip"][:,-k:].mean()
    return f"${r[0]:.1f}{{\\pm}}{r[1]:.1f}$ & ${q[0]:.2f}{{\\pm}}{q[1]:.2f}$ & ${w[0]:.1f}{{\\pm}}{w[1]:.1f}$ & ${c:.3f}$"
labels=["per-agent ($\\rho_R{=}0$)","$1$-hop","$2$-hop","joint ($196$-way)"]
print("\n% ==== Table 3 rows: 1-hop-nbr advantage baseline ====")
for lab,(_,_,tn,_) in zip(labels,rows): print(f" & {lab:24s}& {rowvals(tn)} \\\\")
print("% ==== Table 3 rows: independent advantage baseline ====")
for lab,(_,_,_,ta) in zip(labels,rows): print(f" & {lab:24s}& {rowvals(ta)} \\\\")
