from __future__ import annotations
import json, hashlib
import numpy as np
import nibabel as nib

def select_bvalues(bvalues):
    b=np.asarray(bvalues,float); ok=(b>=0)&(b<=1000)
    vals=np.unique(b[ok]);
    if len(vals)<2 or not (np.min(vals)<=100 and 800<=np.max(vals)<=1000): return vals
    return vals if len(vals)>=3 else vals

def fit_adc(signal, bvalues):
    b=np.asarray(bvalues,float); use=select_bvalues(b)
    if len(use)<2: raise ValueError("at least two distinct measured b values required")
    idx=np.array([np.where(np.isclose(b,x))[0][0] for x in use])
    y=np.asarray(signal,dtype=float)[...,idx]
    valid=np.all(y>0,axis=-1)
    X=np.stack([np.ones(len(use)), -use],axis=1)
    flat=np.log(np.where(y>0,y,np.nan)).reshape(-1,len(use))
    coef=np.linalg.lstsq(X,flat.T,rcond=None)[0]
    adc=(coef[1].reshape(y.shape[:-1])*1e6).astype(np.float32); adc[~valid]=np.nan
    return adc,use

def save_adc(adc, affine, out_nii, series_uids, bvalues):
    nib.save(nib.Nifti1Image(np.asarray(adc,np.float32),affine),out_nii)
    meta={'series_uid_sha256':[hashlib.sha256(str(x).encode()).hexdigest() for x in series_uids], 'b_values_s_per_mm2':[float(x) for x in bvalues], 'fit_method':'monoexponential log-linear least squares','units':'um^2/s'}
    with open(str(out_nii)+'.json','w') as f: json.dump(meta,f,indent=2)
