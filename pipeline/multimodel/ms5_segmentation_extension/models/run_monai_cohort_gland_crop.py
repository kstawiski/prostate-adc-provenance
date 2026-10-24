"""Gland-centred MONAI prostate zonal segmentation runner.

This module keeps crop geometry independent and testable; inference delegates to
the existing, hash-verified MONAI adapter.  Outputs are restored to the native
T2 grid with background outside the crop.
"""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, time
from pathlib import Path
import numpy as np
import nibabel as nib

ROOT = Path('/path/to/study_v2/manuscript5/analysis/mri_segmentation/segmentation_extension_20260908')
MASK_ROOT = ROOT/'analysis_masks/anatomy-admit-unverified-20260908'
BRIDGE = Path('/path/to/study_v2/delegated_tasks/ms5-segmentation-completion-20260908/main_anatomy_manifest/identity_bridge.json')
MODEL_ROOT = ROOT/'model_assets/monai_prostate_mri_anatomy'

def crop_geometry(shape, affine, mask, inplane_mm=120.0, z_margin_mm=20.0, min_slices=8):
    """Return requested crop bounds, padding, centroid and bbox in voxel/world mm."""
    idx = np.argwhere(mask > 0)
    if idx.size == 0: raise ValueError('empty gland mask')
    # nibabel arrays are x,y,z; affine is assumed non-sheared by the source validator.
    sp = np.sqrt((np.asarray(affine)[:3,:3] ** 2).sum(axis=0))
    centroid_v = idx.mean(axis=0)
    world = nib.affines.apply_affine(affine, centroid_v)
    lo, hi = idx.min(axis=0), idx.max(axis=0)
    bbox_mm = [[float(lo[i]*sp[i]), float((hi[i]+1)*sp[i])] for i in range(3)]
    nx, ny = [max(1, int(np.ceil(inplane_mm/sp[i]))) for i in (0,1)]
    nz = max(min_slices, int(np.ceil(((hi[2]-lo[2]+1)*sp[2] + 2*z_margin_mm)/sp[2])))
    start = np.floor(centroid_v).astype(int) - np.array([nx,ny,nz])//2
    stop = start + np.array([nx,ny,nz])
    pad_before = np.maximum(0, -start); pad_after = np.maximum(0, stop-np.asarray(shape))
    return {'start':start.tolist(),'stop':stop.tolist(),'size':(stop-start).tolist(),
            'pad_before':pad_before.tolist(),'pad_after':pad_after.tolist(),
            'centroid_voxel':centroid_v.tolist(),'centroid_mm':world.tolist(),
            'bbox_voxel_min':lo.tolist(),'bbox_voxel_max_exclusive':(hi+1).tolist(),
            'bbox_mm':bbox_mm,'spacing_mm':sp.tolist()}

def crop_array(arr, geom, fill=0):
    start=np.asarray(geom['start']); stop=np.asarray(geom['stop']); shape=np.asarray(arr.shape)
    out=np.full(tuple(stop-start), fill, dtype=arr.dtype)
    src0=np.maximum(start,0); src1=np.minimum(stop,shape)
    dst0=src0-start; dst1=dst0+(src1-src0)
    if np.all(src1>src0): out[tuple(slice(int(a),int(b)) for a,b in zip(dst0,dst1))]=arr[tuple(slice(int(a),int(b)) for a,b in zip(src0,src1))]
    return out

def paste_back(crop, native_shape, geom, fill=0):
    out=np.full(native_shape,fill,dtype=crop.dtype); start=np.asarray(geom['start']); stop=np.asarray(geom['stop']); shape=np.asarray(native_shape)
    src0=np.maximum(0,-start); src1=src0+np.minimum(stop,shape)-np.maximum(start,0)
    dst0=np.maximum(start,0); dst1=np.minimum(stop,shape)
    if np.all(src1>src0): out[tuple(slice(int(a),int(b)) for a,b in zip(dst0,dst1))]=crop[tuple(slice(int(a),int(b)) for a,b in zip(src0,src1))]
    return out

def _sha(path):
    h=hashlib.sha256();
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def run_case(case_id, t2_path, mask_path, out_root, device='auto'):
    import tempfile
    t0=time.time(); out_root=Path(out_root); case_dir=out_root/case_id; case_dir.mkdir(parents=True,exist_ok=True)
    t2=nib.load(str(t2_path)); arr=np.asanyarray(t2.dataobj); mask_img=nib.load(str(mask_path)); mask=np.asanyarray(mask_img.dataobj)
    if mask.shape != arr.shape or not np.allclose(mask_img.affine,t2.affine,atol=1e-5):
        from nibabel.processing import resample_from_to
        mask=np.asanyarray(resample_from_to(mask_img,(arr.shape,t2.affine),order=0).dataobj)
        resampled=True
    else: resampled=False
    geom=crop_geometry(arr.shape,t2.affine,mask)
    c_arr=crop_array(arr,geom); c_aff=t2.affine.copy(); c_aff[:3,3]=nib.affines.apply_affine(t2.affine,np.asarray(geom['start']))
    work=case_dir/'_work'; work.mkdir(exist_ok=True)
    cpath=work/f'{case_id}_crop.nii.gz'; nib.save(nib.Nifti1Image(c_arr,c_aff,t2.header),str(cpath))
    import sys; sys.path.insert(0,str(Path(__file__).resolve().parent))
    import monai_prostate_anatomy as adapter
    adapter.run([str(cpath)],MODEL_ROOT,work,device,True,None,False)
    labels=list(work.glob('*seg*.nii*'))
    if len(labels)!=1: raise RuntimeError(f'expected one adapter label, found {len(labels)}')
    pred=np.asanyarray(nib.load(str(labels[0])).dataobj).astype(np.uint8)
    native=paste_back(pred,arr.shape,geom)
    out_path=case_dir/f'{case_id}_t2_seg000.nii.gz'; nib.save(nib.Nifti1Image(native,t2.affine,t2.header),str(out_path))
    rec={'case_id':case_id,'status':'completed','crop':geom,'mask_resampled_nearest':resampled,'device':device,
         'wall_seconds':round(time.time()-t0,3),'label_counts':{str(int(k)):int((native==k).sum()) for k in np.unique(native)},
         'output_sha256':_sha(out_path),'bundle_model_sha256':_sha(MODEL_ROOT/'models/model.pt'),'bundle_config_sha256':_sha(MODEL_ROOT/'configs/inference.json')}
    (case_dir/f'{case_id}.json').write_text(json.dumps(rec,indent=2)); shutil.rmtree(work,ignore_errors=True); return rec

def main(argv=None):
    ap=argparse.ArgumentParser(); ap.add_argument('--inputs-dir',type=Path,default=ROOT/'monai_inputs'); ap.add_argument('--outputs-dir',type=Path,default=ROOT/'monai_outputs_gland_crop_20260922'); ap.add_argument('--case-id',action='append'); ap.add_argument('--device',default='auto'); args=ap.parse_args(argv)
    args.outputs_dir.mkdir(parents=True,exist_ok=True); ids=args.case_id or sorted(p.name.split('_')[0] for p in args.inputs_dir.glob('MS5AS*_t2.nii.gz'))
    bridge=json.loads(BRIDGE.read_text()); cross=bridge['crosswalk_tokens']; rev={v['staging_key']:v['analysis_key'] for v in cross.values()}; results=[]
    for i,cid in enumerate(ids,1):
        try: results.append(run_case(cid,args.inputs_dir/f'{cid}_t2.nii.gz',MASK_ROOT/rev[cid]/f'{rev[cid]}_comparator_ts_prostate.nii.gz',args.outputs_dir,args.device))
        except Exception as e: results.append({'case_id':cid,'status':'failed','error':f'{type(e).__name__}: {e}'})
        if i%10==0: (Path('/path/to/PROSTAT...') if False else Path('/path/to/study_v2/delegated_tasks/ms5-fixable-20260922/zonal_crop/MILESTONES.md')).write_text(f'cases_done: {i}\nfailures: {sum(r["status"]=="failed" for r in results)}\n')
    (args.outputs_dir/'run_summary.json').write_text(json.dumps({'cases':results},indent=2)); return 0
if __name__=='__main__': raise SystemExit(main())
