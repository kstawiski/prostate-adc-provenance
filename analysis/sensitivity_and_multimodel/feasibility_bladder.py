"""Aggregate-only feasibility check: is the urinary bladder (TotalSegmentator label 16) covered by the staged ADC maps?
Prints counts and quantiles only, never examination identifiers."""
import csv, json, glob
import numpy as np, nibabel as nib
from scipy import ndimage
MS5="/path/to/study_v2/manuscript5"
ST=MS5+"/analysis/stability_screen_20260923/staged"
REF=MS5+"/submission/20260925_rev21_inputs/supplement/supplementary_table_S3_paired_values_and_region_measurements.tsv"
ref={r["case_token"]:r for r in csv.DictReader(open(REF),delimiter="\t")}
out=[]
for tok in sorted(ref):
    M=nib.load(f"{ST}/masks/{tok}_gland_totalseg.nii.gz"); lab=np.asanyarray(M.dataobj)
    b=lab==16
    rec={"state":ref[tok]["workflow_state"],"bladder_vox":int(b.sum())}
    if b.sum()>0:
        be=ndimage.binary_erosion(b,iterations=2)  # in-plane and through-plane erosion to limit wall partial volume
        rec["eroded_vox"]=int(be.sum())
        for arm in ("historical","reexecuted"):
            A=nib.load(f"{ST}/maps/{tok}_adc_{arm}.nii.gz").get_fdata()
            v=A[be]; v=v[np.isfinite(v)&(v>1)]
            rec[arm+"_n"]=int(v.size); rec[arm+"_median"]=float(np.median(v)) if v.size>=50 else None
    out.append(rec)
json.dump(out,open("feasibility_bladder_private.json","w"))
n=len(out); hb=[r for r in out if r["bladder_vox"]>0]
cov=[r for r in hb if r.get("reexecuted_median") is not None and r.get("historical_median") is not None]
print("exams",n,"bladder labelled",len(hb),"eroded bladder covered by both maps (>=50 voxels)",len(cov))
for arm in ("historical","reexecuted"):
    x=np.array([r[arm+"_median"] for r in cov]); print(arm,"bladder median ADC quantiles 5/25/50/75/95",np.round(np.percentile(x,[5,25,50,75,95])).tolist())
for st in sorted(set(r["state"] for r in cov)):
    s=[r for r in cov if r["state"]==st]
    d=np.array([100*(r["reexecuted_median"]-r["historical_median"])/r["historical_median"] for r in s])
    print(st,len(s),"relative bladder difference % median/min/max",round(float(np.median(d)),1),round(float(d.min()),1),round(float(d.max()),1))
