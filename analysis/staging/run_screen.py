import os,glob,json,math
import numpy as np,pandas as pd,nibabel as nib
from scipy import ndimage,stats
import matplotlib.pyplot as plt
from pathlib import Path
from ms5_adc_recovery.frozen import measure
OUT=Path('/path/to/study_v2/manuscript5/analysis/stability_screen_20260923/rerun'); ST=OUT.parent/'staged'; MAP=ST/'maps'; MASK=ST/'masks'
ALT=Path('/path/to/study_v2/manuscript5/analysis/mri_segmentation/segmentation_extension_20260908/analysis_masks'); MON=ALT.parent/'monai_outputs_gland_crop_20260922'
OUT.mkdir(exist_ok=True)
# pre-spec rule before computing
(OUT/'MILESTONES.md').write_text('Stage 1: prespecified ranking rule recorded before computation.\n')
report_intro='''# Outcome-blind ADC stability screen\n\nRanking rule (prespecified before computation): primary rank is ICC(A,1) in the 18 different-source P1 pairs; ties use within-subject CV in those pairs, then ICC under P2. A variant is rankable only when between-subject SD > 0 in all 82 paired exams. Ratios and volumes use natural-log transformed values. No outcome/pathology files were opened.\n\n'''
# inputs
wf=pd.read_csv(ST/'workflow_strata.tsv',sep='\t'); wf=wf[wf.existing_adc_evaluable==1]
keys=sorted(set(wf.ms5r_key));
# bridge
bridge=json.load(open('/path/to/study_v2/delegated_tasks/ms5-segmentation-completion-20260908/main_anatomy_manifest/identity_bridge.json'))
ms5as={x['analysis_key']:x['staging_key'] for x in bridge['crosswalk_tokens'].values()}
qc=pd.read_csv(MON/'qc/qc_per_case.tsv',sep='\t'); qcpass=set(qc.loc[(qc.new_dice>=.5)&(qc.new_outside_fraction<.05),'case_id'].astype(str)) if 'case_id' in qc else set()
# helpers
def load(p): return nib.load(str(p))
def vals(A,m):
 v=A[m]; return v[np.isfinite(v)&(v>1)]
def p40(A,m,pct=40):
 v=vals(A,m)
 if len(v)==0:return np.nan
 th=np.percentile(v,pct); low=m&np.isfinite(A)&(A<th); lab,n=ndimage.label(low,np.ones((3,3,3)))
 if n==0:return np.nan
 sz=ndimage.sum(low,lab,index=np.arange(1,n+1)); reg=lab==(np.argmax(sz)+1); return float(np.median(A[reg]))
def feats(A,m,kind='level',seg=None):
 v=vals(A,m)
 if len(v)==0:return {}
 q10,q90=np.percentile(v,[10,90]); q25,q75=np.percentile(v,[25,75]); med=np.median(v); mean=np.mean(v)
 hist,_=np.histogram(v,bins=np.arange(0,3000+25,25)); pr=hist[hist>0]/len(v); ent=float(-(pr*np.log2(pr)).sum())
 d={'gland_median':med,'gland_mean':mean,'p10':q10,'p90':q90,'p40_index':p40(A,m,40),'iqr':q75-q25,'mad':np.median(np.abs(v-med)),'cv':np.std(v,ddof=1)/mean if mean else np.nan,'entropy':ent,'p90_minus_p10':q90-q10,'frac_below_1000':np.mean(v<1000)}
 return d
rows=[]; repro=[]
hist=pd.read_csv(ST/'adc_full_corrected_historical.tsv',sep='\t').set_index('ms5r_key'); reex=pd.read_csv(ST/'adc_full_adjudicated_reexecuted.tsv',sep='\t').set_index('ms5r_key')
for k in keys:
 for arm,suf,tab in [('historical','historical',hist),('reexecuted','reexecuted',reex)]:
  mp=MAP/f'{k}_adc_{suf}.nii.gz'; gm=MASK/f'{k}_gland_totalseg.nii.gz'
  if not mp.exists() or not gm.exists(): continue
  img=load(mp); A=img.get_fdata(); M=load(gm).get_fdata()==17
  fr=measure(A,M,img); repro.append({'ms5r_key':k,'arm':arm,'recomputed_gland_med':fr.get('gland_med'),'frozen_gland_med':tab.loc[k,'gland_med'],'recomputed_p40':fr.get('idx_p40_med'),'frozen_p40':tab.loc[k,'idx_p40_med']})
  masks={'TS':M}
  ad=ALT/'anatomy-admit-unverified-20260908'/k
  bamfdir=ALT/'bamf-comparator-verified-20260908'/k
  for nm,pat in [('BAMF',bamfdir/f'{k}_comparator_bamf_whole_gland.nii.gz'),('MONAI',None)]:
   if nm=='BAMF' and pat.exists(): masks[nm]=load(pat).get_fdata()>0
  ak=ms5as.get(k); mon=MON/ak/f'{ak}_t2_seg000.nii.gz' if ak else None
  if mon and mon.exists() and ak in qcpass: masks['MONAI']=np.isin(load(mon).get_fdata(),[1,2])
  for maskname,m in masks.items():
   f=feats(A,m); vol=float(m.sum()*np.prod(img.header.get_zooms()[:3])/1000)
   f['gland_volume_cc']=vol
   for name,val in f.items(): rows.append({'ms5r_key':k,'arm':arm,'mask':maskname,'variant':name,'value':val,'source_stratum':wf.set_index('ms5r_key').loc[k,'source_state_stratum']})
  # zonal and lesion on TS only
  zdir=ad
  pz=zdir/f'{k}_pz.nii.gz'; cg=zdir/f'{k}_cg.nii.gz'
  if pz.exists() and cg.exists():
   pm=load(pz).get_fdata()>0; cm=load(cg).get_fdata()>0
   pv=vals(A,pm); cv=vals(A,cm)
   if len(pv) and len(cv):
    z={'pz_median':np.median(pv),'cg_median':np.median(cv),'pz_p10':np.percentile(pv,10),'pz_p40_index':p40(A,pm),'pz_cg_ratio':np.median(pv)/np.median(cv),'pz_p10_cg_ratio':np.percentile(pv,10)/np.median(cv),'pz_volume_fraction':pm.sum()/(pm.sum()+cm.sum())}
    for n,v in z.items(): rows.append({'ms5r_key':k,'arm':arm,'mask':'zonal','variant':n,'value':v,'source_stratum':wf.set_index('ms5r_key').loc[k,'source_state_stratum']})
  cand=ALT/'detection-main-verified-20260908'/k/f'{k}_cand_01.nii.gz'
  if cand.exists():
   cm=load(cand).get_fdata()>0; cv=vals(A,cm); gv=vals(A,M)
   if len(cv):
    for n,v in {'candidate_median':np.median(cv),'candidate_median_pz_ratio':np.median(cv)/(np.median(pv) if 'pv' in locals() and len(pv) else np.nan),'candidate_median_gland_ratio':np.median(cv)/np.median(gv),'candidate_p10':np.percentile(cv,10)}.items(): rows.append({'ms5r_key':k,'arm':arm,'mask':'lesion','variant':n,'value':v,'source_stratum':wf.set_index('ms5r_key').loc[k,'source_state_stratum']})
D=pd.DataFrame(rows); D.to_csv(OUT/'variants_per_exam.tsv',sep='\t',index=False); pd.DataFrame(repro).to_csv(OUT/'reproduction_check.tsv',sep='\t',index=False)
# metrics
def icc(a,b):
 x=np.column_stack([a,b]); n=x.shape[0]; gm=x.mean(); row=x.mean(1); col=x.mean(0); ssr=2*((row-gm)**2).sum(); sse=((x-row[:,None]-col[None,:]+gm)**2).sum(); msr=ssr/(n-1); mse=sse/(n-1); msc=((col-gm)**2).sum(); return (msr-mse)/(msr+(2-1)*mse+2*(msc-mse)/n)
def met(a,b,log=False):
 a=np.asarray(a,float); b=np.asarray(b,float); ok=np.isfinite(a)&np.isfinite(b)&(a>0)&(b>0) if log else np.isfinite(a)&np.isfinite(b); a=a[ok];b=b[ok]
 if log:a=np.log(a);b=np.log(b)
 if len(a)<3:return [np.nan]*11
 d=b-a; between=np.std((a+b)/2,ddof=1); within=np.std(d,ddof=1)/np.sqrt(2); rel=between**2/(between**2+within**2) if between>0 else np.nan
 cov=np.cov(a,b,ddof=1)[0,1]; ccc=2*cov/(np.var(a,ddof=1)+np.var(b,ddof=1)+(a.mean()-b.mean())**2); bias=d.mean(); sd=d.std(ddof=1)
 return [icc(a,b),ccc,np.mean(np.abs(d)/((a+b)/2)),2.77*within,bias,bias-1.96*sd,bias+1.96*sd,between,within,rel,np.sqrt(rel) if rel>=0 else np.nan]
metrows=[]
for (mask,var),g in D.groupby(['mask','variant']):
 piv=g.pivot_table(index='ms5r_key',columns='arm',values='value');
 for pert,subkeys in [('P1_all',set(piv.index)),('P1_same',set(wf.loc[wf.source_state_stratum=='same_source_same_state','ms5r_key'])),('P1_diff',set(wf.loc[wf.source_state_stratum=='different_source','ms5r_key']))]:
  q=piv.loc[piv.index.intersection(subkeys)].dropna(); mm=met(q.get('historical',pd.Series()),q.get('reexecuted',pd.Series()),'ratio' in var or 'volume' in var)
  metrows.append({'mask':mask,'variant':var,'perturbation':pert,'n':len(q),'icc_a1':mm[0],'ccc':mm[1],'within_cv':mm[2],'repeatability_coefficient':mm[3],'bias':mm[4],'loa_low':mm[5],'loa_high':mm[6],'between_sd':mm[7],'within_pair_sd':mm[8],'reliability':mm[9],'attenuation':mm[10]})
M=pd.DataFrame(metrows); M.to_csv(OUT/'metrics_by_variant_perturbation.tsv',sep='\t',index=False)
R=M[(M.perturbation=='P1_diff')&(M.between_sd>0)].copy(); R=R.sort_values(['icc_a1','within_cv'],ascending=[False,True]); R.insert(0,'rank',range(1,len(R)+1)); R.to_csv(OUT/'ranking.tsv',sep='\t',index=False)
# plots
if len(R):
 top=R.head(20); plt.figure(figsize=(10,6)); plt.barh(top.variant,top.icc_a1); plt.xlabel('ICC(A,1), different-source'); plt.tight_layout(); plt.savefig(OUT/'ranked_icc.png',dpi=160); plt.close()
# report
rep=pd.DataFrame(repro); report=report_intro+f'Paired exams: {len(keys)}; strata: '+wf.source_state_stratum.value_counts().to_string()+'\nQC-passing zonal cases: {len(qcpass)}; candidate cases: {D[D.mask=="lesion"].ms5r_key.nunique()}\n\nReproduction exact matches: '+str(bool(((rep.recomputed_gland_med==rep.frozen_gland_med)&(rep.recomputed_p40==rep.frozen_p40)).all()))+'\n\nTop three different-source variants:\n'+R.head(3).to_string(index=False)+'\n\nICC formula: (MS_rows−MS_error)/(MS_rows+(k−1)MS_error+k(MS_columns−MS_error)/n), k=2. CCC is 2 covariance divided by the sum of variances and squared mean difference. Reliability=between-subject SD²/(between-subject SD²+within-pair SD²); attenuation=sqrt(reliability).\n\nLimitations: only 18 different-source pairs; source perturbation is observational; reproducibility does not establish clinical informativeness; no expert masks.\n'
(OUT/'REPORT.md').write_text(report)
(OUT/'MILESTONES.md').open('a').write('Stage 2: variants, metrics, ranking, reproduction table and report written.\n')
