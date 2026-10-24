from __future__ import annotations
import numpy as np, nibabel as nib
from scipy.ndimage import map_coordinates

def resample_to_reference(src, src_affine, ref_img, order=1):
    inv=np.linalg.inv(src_affine); shape=ref_img.shape[:3]
    ijk=np.indices(shape,dtype=float).reshape(3,-1); xyz=ref_img.affine@np.vstack([ijk,np.ones(ijk.shape[1])]); q=inv@xyz
    out=map_coordinates(np.asarray(src,float),q[:3],order=order,mode='constant',cval=np.nan).reshape(shape)
    return out.astype(np.float32)

def gland_stats(adc, mask):
    from .frozen import measure
    ref=nib.Nifti1Image(np.asarray(mask,dtype=np.uint8),np.eye(4))
    row=measure(np.asarray(adc),np.asarray(mask)>0,ref)
    return row.get('gland_med'),row.get('idx_p40_med')
