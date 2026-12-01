import json,sys,numpy as np,matplotlib
matplotlib.use('Agg');import matplotlib.pyplot as plt
c=json.load(open(sys.argv[1]))
plt.rcParams.update({'font.family':'serif','font.size':8})
fig,ax=plt.subplots(figsize=(3.87,2.73),dpi=300)
keys=list(c); n=[c[k]['runs'][0]['n_train'] for k in keys]
for name,get,col,ls,mk in [('mAP@50 (IoU 0.5)',lambda r:r['mAP50'],'#3a6ea5','-','o'),('mAP@0.3 (IoU 0.3)',lambda r:r['lenient']['mAP@0.3'],'#c0504d','--','s')]:
    v=[[get(r) for r in c[k]['runs']] for k in keys]
    m=[np.mean(x) for x in v]; s=[np.std(x,ddof=1) for x in v]
    for xi,x in zip(n,v): ax.scatter([xi]*len(x),x,s=9,color=col,alpha=.45,lw=0)
    ax.errorbar(n,m,yerr=s,color=col,ls=ls,marker=mk,ms=3.5,capsize=2.5,lw=1.2,label=name)
ax.set_xticks(n); ax.set_xticklabels([f'{a}\n({int(round(float(k)*100))}%)' for a,k in zip(n,keys)])
ax.set_ylim(0,0.42); ax.set_xlabel('Training images (share of the 605)'); ax.set_ylabel('Test mAP')
ax.spines[['top','right']].set_visible(False); ax.legend(frameon=False,loc='upper left')
fig.tight_layout(); fig.savefig(sys.argv[2])
