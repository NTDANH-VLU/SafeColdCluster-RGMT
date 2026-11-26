import pandas as pd,numpy as np,matplotlib
matplotlib.use("Agg");import matplotlib.pyplot as plt
import sys
# usage: python plot_four_datasets.py docs/results/four_ds_cases.csv
d=pd.read_csv(sys.argv[1] if len(sys.argv)>1 else "docs/results/four_ds_cases.csv")
names={"Q":"Quantium","D":"dunnhumby","O":"Online Retail II","M":"Moon Lashes"}
pols=[("silhouette","Silhouette-only gate","#9c9c9c"),("frozen","Full warm-start + robustness gate","#f47230"),("rgmt","RGMT (proposed)","#257de0")]
fig,axes=plt.subplots(1,3,figsize=(11,3.6))
for j,(p,lab,col) in enumerate(pols):
    for i,ds in enumerate("QDOM"):
        x=d[(d.ds==ds)&(d.policy==p)];bt=x.groupby("unit").gain.agg(["sum","count"]).values
        b=bt[np.random.default_rng(0).integers(len(bt),size=(4000,len(bt)))];boot=b[:,:,0].sum(1)/b[:,:,1].sum(1)
        y=i+(j-1)*0.22;m=x.gain.mean()
        axes[0].errorbar(m,y,xerr=[[m-np.quantile(boot,.025)],[np.quantile(boot,.975)-m]],fmt="o",color=col,ms=6,capsize=0,lw=1.6,label=lab if i==0 else None)
        acc=x[x.acc==1];mh=100*(acc.gain<-0.02).mean() if len(acc) else 0
        axes[1].plot(mh,y,"o",color=col,ms=6);axes[2].plot(x.gain.min(),y,"o",color=col,ms=6)
for ax,t in zip(axes,["Mean Silhouette gain vs local (95% interval)","Material harm (% of accepted, loss > 0.02)","Worst loss in any case"]):
    ax.set_yticks(range(4));ax.set_yticklabels([names[k] for k in "QDOM"] if ax is axes[0] else []);ax.invert_yaxis()
    ax.set_xlabel(t,fontsize=9);ax.grid(axis="x",color="#e6e6e6");ax.set_axisbelow(True)
    for s in("top","right"):ax.spines[s].set_visible(False)
axes[0].axvline(0,color="#bbb",lw=1);axes[2].axvline(0,color="#bbb",lw=1);axes[2].set_xticks([-0.15,-0.10,-0.05,0])
fig.legend(loc="lower center",ncol=3,frameon=False,fontsize=8.5)
fig.tight_layout(rect=(0,0.08,1,1));fig.savefig("fig2_four_datasets.png",dpi=220)
m=d[d.ds=="M"].copy();m["age"]=m.cutoff-1318
fig,ax=plt.subplots(figsize=(7,3.2))
for p,lab,col in pols:
    g=m[m.policy==p].groupby("age").gain.mean();ax.plot(g.index,g.values,"-o",color=col,ms=4,lw=1.6,label=lab)
ax.axhline(0,color="#bbb",lw=1);ax.set_xlabel("Age of Location 2 at the cutoff (days since opening)");ax.set_ylabel("Mean Silhouette gain vs local")
ax.set_xticks(sorted(m.age.unique()));ax.grid(color="#eee");ax.set_axisbelow(True)
for s in("top","right"):ax.spines[s].set_visible(False)
ax.legend(frameon=False,fontsize=8);fig.tight_layout();fig.savefig("fig3_moon_age.png",dpi=220)
