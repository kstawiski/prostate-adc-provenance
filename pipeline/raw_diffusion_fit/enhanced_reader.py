"""DICOM frames to (row, column, slice, b) arrays and NIfTI RAS affines."""
from __future__ import annotations
import numpy as np

def item(p,s,name):
    seq=getattr(p,name,None) or getattr(s,name,None)
    return seq[0] if seq else None

def bvalue(ds):
    b=getattr(ds,'DiffusionBValue',None)
    if b is None and (0x0019,0x100c) in ds: b=ds[(0x0019,0x100c)].value
    if b is None and (0x0043,0x1039) in ds:
        v=ds[(0x0043,0x1039)].value
        b=float(v[0] if not isinstance(v,str) else v.split('\\')[0])%100000
    return float(b) if b is not None else np.nan

def frames(ds):
    arr=ds.pixel_array.astype(float)
    if hasattr(ds,'PerFrameFunctionalGroupsSequence'):
        shared=getattr(ds,'SharedFunctionalGroupsSequence',[None])[0]
        for i,p in enumerate(ds.PerFrameFunctionalGroupsSequence):
            pos=item(p,shared,'PlanePositionSequence'); ori=item(p,shared,'PlaneOrientationSequence'); pm=item(p,shared,'PixelMeasuresSequence')
            diff=item(p,shared,'MRDiffusionSequence'); trans=item(p,shared,'PixelValueTransformationSequence')
            scale=float(getattr(trans,'RescaleSlope',getattr(ds,'RescaleSlope',1))); intercept=float(getattr(trans,'RescaleIntercept',getattr(ds,'RescaleIntercept',0)))
            yield arr[i]*scale+intercept,np.array(pos.ImagePositionPatient,float),np.array(ori.ImageOrientationPatient,float),np.array(pm.PixelSpacing,float),float(getattr(diff,'DiffusionBValue',np.nan)),float(getattr(pm,'SliceThickness',1))
    else:
        yield arr*float(getattr(ds,'RescaleSlope',1))+float(getattr(ds,'RescaleIntercept',0)),np.array(ds.ImagePositionPatient,float),np.array(ds.ImageOrientationPatient,float),np.array(ds.PixelSpacing,float),bvalue(ds),float(getattr(ds,'SliceThickness',1))

def assemble(fs):
    fs=list(fs); ori=fs[0][2]; ps=fs[0][3]; normal=np.cross(ori[:3],ori[3:])
    if not np.allclose(np.linalg.norm(ori[:3]),1,atol=1e-4) or not np.allclose(np.dot(ori[:3],ori[3:]),0,atol=1e-4): raise ValueError('invalid orientation')
    if any(not np.allclose(f[2],ori,atol=1e-4) or not np.allclose(f[3],ps,atol=1e-4) or f[0].shape!=fs[0][0].shape for f in fs): raise ValueError('inconsistent frame geometry')
    coords=np.array([f[1]@normal for f in fs]); z=np.unique(np.round(coords,4)); bs=np.array([f[4] for f in fs]); keys=np.unique(bs[np.isfinite(bs)])
    if len(keys)==0: keys=np.array([np.nan])
    if np.isfinite(bs).any() and not np.isfinite(bs).all(): raise ValueError('mixed missing b values')
    out=np.full((*fs[0][0].shape,len(z),len(keys)),np.nan,np.float32)
    origins=[]
    for iz,zz in enumerate(z):
        ids=np.where(np.abs(coords-zz)<1e-3)[0]; origin=fs[ids[0]][1]; origins.append(origin)
        if any(not np.allclose(fs[j][1],origin,atol=1e-3) for j in ids): raise ValueError('b stack position mismatch')
        for ib,b in enumerate(keys):
            ix=[j for j in ids if (not np.isfinite(b)) or abs(bs[j]-b)<1e-3]
            if len(ix)!=1: raise ValueError('missing or duplicate diffusion frame')
            out[:,:,iz,ib]=fs[ix[0]][0]
    step=(origins[-1]-origins[0])/(len(z)-1) if len(z)>1 else normal*fs[0][5]
    if len(z)>1 and not np.allclose(origins,np.array(origins[0])+np.arange(len(z))[:,None]*step,atol=.02): raise ValueError('irregular slice geometry')
    aff=np.eye(4); aff[:3,0]=ori[3:]*ps[0]; aff[:3,1]=ori[:3]*ps[1]; aff[:3,2]=step; aff[:3,3]=origins[0]
    return out,np.diag([-1,-1,1,1])@aff,keys

def read_enhanced(ds): return assemble(frames(ds))
