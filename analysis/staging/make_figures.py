import pandas as pd, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
O=Path('/path/to/study_v2/manuscript5/analysis/stability_screen_20260923'); D=pd.read_csv(O/'variants_per_exam.tsv',sep='\t');M=pd.read_csv(O/'metrics_by_variant_perturbation.tsv',sep='\t');R=pd.read_csv(O/'ranking.tsv',sep='\t')
# BA top six
fig,ax=plt.subplots(2,3,figsize=(12,7)); top=R.head(6)
for a,(_,r) in zip(ax.ravel(),top.iterrows()):
 d=D[(D['mask']==r['mask'])&(D.variant==r['variant'])].pivot_table(index='ms5r_key',columns='arm',values='value',aggfunc='mean').dropna(); x=(d.historical+d.reexecuted)/2; y=d.reexecuted-d.historical;a.scatter(x,y,s=10);a.axhline(y.mean(),c='r');a.set_title(r['mask']+':'+r['variant']);a.set_xlabel('mean');a.set_ylabel('after-before')
plt.tight_layout();plt.savefig(O/'bland_altman_top6.png',dpi=150);plt.close()
# scatter
q=M[M.perturbation=='P1_diff'].dropna(subset=['between_sd','within_pair_sd']);plt.figure(figsize=(8,6));plt.scatter(q.between_sd,q.within_pair_sd); 
for _,r in q.iterrows(): plt.text(r.between_sd,r.within_pair_sd,r.variant,fontsize=6)
plt.xscale('log');plt.yscale('log');plt.xlabel('between-subject SD');plt.ylabel('within-pair SD');plt.tight_layout();plt.savefig(O/'between_vs_within_sd.png',dpi=150);plt.close()
