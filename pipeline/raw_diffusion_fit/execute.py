from __future__ import annotations
import warnings; warnings.filterwarnings('ignore')
import os,csv,json,sys,traceback,subprocess,hashlib
from pathlib import Path
import numpy as np,nibabel as nib,pydicom
from scipy import ndimage
from .enhanced_reader import frames,assemble
from .fit_adc import fit_adc,save_adc
from .project_to_t2 import resample_to_reference
from .frozen import measure,declared_adc_normalization
BASE=Path('/path/to/study_v2/manuscript5/analysis/mri_segmentation')
OUT=BASE/'adc_recovery_20260922'; R=OUT/'restricted'; RES=OUT/'results'
DOC=Path('/path/to/study_v2/delegated_tasks/ms5-fixable-20260922/adc_recovery_exec')
for d in [RES,R/'adc_fitted',R/'t2_nifti',R/'segmentations',RES/'montages',DOC]: d.mkdir(parents=True,exist_ok=True)
def table(p): return list(csv.DictReader(p.open(),delimiter='\t'))
INDEX=table(R/'series_index_restricted.tsv')
CROSS=table(BASE/'segmentation_extension_20260908/analysis/private_crosswalk/ms5r_source_crosswalk.tsv')
SOURCE={r['ms5r_key']:r['source_identifier'] for r in CROSS}
def write(name,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (RES/name).open('w') as f:
        w=csv.DictWriter(f,fields,delimiter='\t'); w.writeheader(); w.writerows(rows)
def milestone(k,msg):
    with (DOC/'MILESTONES.md').open('a') as f: f.write(f'- {k}: {msg}\n')
    print(k,msg,flush=True)
def files(r): return (R/'series_files'/f"{r['ms5r_key']}__{r['series_uid_sha256'][:16]}.txt").read_text().splitlines()
def load(ff):
    def gen():
        for f in ff: yield from frames(pydicom.dcmread(f))
    return assemble(gen())
def err(k):
    with (R/f'error_{k}.log').open('a') as f: traceback.print_exc(file=f)
def stats(k,source,vol,aff,bs):
    seg=nib.load(BASE/'segmentations'/SOURCE[k]/'segmentation.nii.gz'); mask=seg.get_fdata()==17
    if not mask.any(): raise ValueError('empty existing gland')
    a=resample_to_reference(vol,aff,seg); vals=a[mask]; finite=np.isfinite(vals)&(np.abs(vals)>1e-6)
    row=dict(ms5r_key=k,source=source,b_values_used=','.join(f'{b:g}' for b in bs if np.isfinite(b)))
    row['finite_overlap_fraction']=float(finite.mean())
    if finite.mean()<.5: row['status']='insufficient_finite_overlap'; return row
    med=float(np.median(vals[finite])); row['native_gland_median']=med
    try: scale,_=declared_adc_normalization(med,allow_thousand=source=='vendor')
    except ValueError: row['status']='units_unusable'; return row
    row['scale_factor_applied']=scale
    a=a*scale; m=measure(a,mask,seg)
    row.update(gland_median_um2_s=m.get('gland_med',''),p40=m.get('idx_p40_med',''),status=m['status'])
    row['region_voxels']=0
    if 'idx_p40_med' in m:
        v=a[mask]; v=v[np.isfinite(v)&(v>1)]; low=mask&np.isfinite(a)&(a<np.percentile(v,40)); lab,n=ndimage.label(low,np.ones((3,3,3))); row['region_voxels']=int(np.max(np.bincount(lab.ravel())[1:]))
    row['projection_check']=f"RAS_affine;valid_ADC_coverage={m.get('coverage',0)}%;geometry_regular"
    return row

def recover():
    rows=[]
    for k in ['MS5R0001','MS5R0013','MS5R0015','MS5R0072','MS5R0011','MS5R0018','MS5R0042','MS5R0050','MS5R0068']:
        rr=[r for r in INDEX if r['ms5r_key']==k]
        try:
            if k in ['MS5R0011','MS5R0018','MS5R0042','MS5R0050']:
                r=next(r for r in rr if 'sFOV_ADC' in r['description']); exceptions=[]; delimiters=[]
                for f in files(r)[:3]:
                    data=Path(f).read_bytes(); delimiters.append(data.endswith(b'\xfe\xff\xdd\xe0\x00\x00\x00\x00'))
                    try: pydicom.dcmread(f).pixel_array; exceptions.append('decoded')
                    except Exception as e: exceptions.append(type(e).__name__)
                rows.append(dict(ms5r_key=k,source='vendor',status='unrecoverable-truncated' if all(x!='decoded' for x in exceptions) and not any(delimiters) else 'unexpected_decode_result',decode_exception_types=','.join(exceptions),ends_sequence_delimiter=str(delimiters)))
            elif k=='MS5R0068':
                r=next(r for r in rr if 'TRACEW' in r['description']); v,a,b=load(files(r)); rows.append(dict(ms5r_key=k,source='fitted',b_values_used=','.join(map(str,b)),status='unrecoverable-no-diffusion' if len(b)==1 else 'unexpected_bvalues'))
            else:
                vendors=[r for r in rr if '_ADC' in r['description'] and not r['description'].startswith('Results')]
                if vendors:
                    r=vendors[0]; v,a,b=load(files(r)); row=stats(k,'vendor',v[...,0],a,b); rows.append(row)
                raw=[r for r in rr if r['description']=='Reg - DWI_3b' or ('TRACEW' in r['description'] and not r['description'].startswith('Results') and ('b50_800_tra_' in r['description'] or k in ['MS5R0013','MS5R0072']))]
                ff=[f for r in raw for f in files(r)]
                if ff:
                    v,a,b=load(ff)
                    with (R/f'{k}_raw_evidence.json').open('w') as f: json.dump({'measured_b_values':b.tolist(),'shape':v.shape,'affine':a.tolist()},f)
                    if len(b[(b>=0)&(b<=1000)])>=2:
                        adc,used=fit_adc(v,b); save_adc(adc,a,R/'adc_fitted'/f'{k}_adc.nii.gz',[r['series_uid'] for r in raw],used); rows.append(stats(k,'fitted',adc,a,used))
                    else: rows.append(dict(ms5r_key=k,source='fitted',status='insufficient_measured_b_values',b_values_used=','.join(map(str,b))))
                if k=='MS5R0001':
                    evidence=[]
                    for r in rr:
                        if r['description'].startswith(('dReg','eReg')):
                            ds=pydicom.dcmread(files(r)[0],stop_before_pixels=True); evidence.append({'object':r['description'].split(' - ')[0],'image_type':list(getattr(ds,'ImageType',[])),'used_for_fit':False})
                    (RES/'derived_objects.json').write_text(json.dumps(evidence,indent=2))
        except Exception as e:
            err(k); rows.append(dict(ms5r_key=k,status='error_'+type(e).__name__))
        write('recovered_measurements.tsv',rows); milestone(k,'; '.join(r.get('source','')+':'+r['status'] for r in rows if r['ms5r_key']==k))

def glands():
    rows=[]; stopped=False
    for k in ['MS5R0016','MS5R0017','MS5R0035','MS5R0049','MS5R0063','MS5R0066','MS5R0082','MS5R0087','MS5R0021']:
        row=dict(ms5r_key=k)
        if k=='MS5R0021': row['status']='not_segmentable_no_axial_T2'
        elif stopped: row['status']='not_run_after_TotalSegmentator_failure'
        else:
            try:
                r=next(r for r in INDEX if r['ms5r_key']==k and (r['description'].startswith('t2_tse_tra') or r['description']=='Ax T2 FRFSE SFOV'))
                # dcm2niix receives only the indexed selected series, via restricted symlinks.
                stage=R/'t2_dicom'/k; stage.mkdir(parents=True,exist_ok=True)
                for i,f in enumerate(files(r)):
                    q=stage/f'{i:05}.dcm'
                    if not q.exists(): q.symlink_to(f)
                env=os.environ.copy(); env['PYTHONWARNINGS']='ignore'; env['TMPDIR']=str(R/'tmp'); Path(env['TMPDIR']).mkdir(exist_ok=True)
                cmd=['/home/user/micromamba/envs/rtpipeline/bin/dcm2niix','-b','n','-z','y','-f',k+'_t2','-o',str(R/'t2_nifti'),str(stage)]
                with (R/f'stdout_convert_{k}.log').open('w') as o,(R/f'stderr_convert_{k}.log').open('w') as e: subprocess.run(cmd,stdout=o,stderr=e,env=env,check=True)
                inp=R/'t2_nifti'/f'{k}_t2.nii.gz'; dest=R/'segmentations'/k
                env['TOTALSEG_HOME_DIR']=str(R/'totalseg_home'); th=Path(env['TOTALSEG_HOME_DIR']); th.mkdir(exist_ok=True)
                weights=th/'nnunet/results'; weights.parent.mkdir(exist_ok=True)
                if not weights.exists(): weights.symlink_to('/home/user/.totalsegmentator/nnunet/results',target_is_directory=True)
                cmd=['/home/user/micromamba/envs/rtpipeline/bin/TotalSegmentator','-i',str(inp),'-o',str(dest),'-ta','total_mr','-d','cpu']
                (R/f'command_{k}.json').write_text(json.dumps(cmd))
                print(k,'CPU segmentation started',flush=True)
                with (R/f'stdout_segment_{k}.log').open('w') as o,(R/f'stderr_segment_{k}.log').open('w') as e:
                    proc=subprocess.run(cmd,stdout=o,stderr=e,env=env)
                if proc.returncode:
                    stopped=True; row.update(status='TotalSegmentator_failed',error_class='CalledProcessError',exit_code=proc.returncode)
                else:
                    im=nib.load(inp); seg=nib.load(dest/'prostate.nii.gz'); m=seg.get_fdata()>0
                    row.update(status='segmented',non_empty=bool(m.any()),gland_volume_cc=float(m.sum()*np.prod(seg.header.get_zooms()[:3])/1000))
                    c=np.array(ndimage.center_of_mass(m)); row['centroid_central_third']=bool(m.any() and np.all(c[:2]>=np.array(m.shape[:2])/3) and np.all(c[:2]<=2*np.array(m.shape[:2])/3))
                    import matplotlib; matplotlib.use('Agg')
                    import matplotlib.pyplot as plt
                    data=im.get_fdata(); zz=np.where(m.any(axis=(0,1)))[0]; zs=np.quantile(zz,[.25,.5,.75]).astype(int) if len(zz) else np.array([m.shape[2]//2]*3)
                    fig,axs=plt.subplots(1,3,figsize=(9,3)); lo,hi=np.percentile(data[np.isfinite(data)],[2,98])
                    for ax,z in zip(axs,zs):
                        ax.imshow(data[:,:,z].T,cmap='gray',origin='lower',vmin=lo,vmax=hi)
                        if m[:,:,z].any(): ax.contour(m[:,:,z].T,levels=[.5],colors=['yellow'],linewidths=.7)
                        ax.axis('off')
                    fig.suptitle(k); fig.tight_layout(); fig.savefig(RES/'montages'/f'{k}.png',dpi=120); plt.close(fig)
            except Exception as e: err(k); row['status']='error_'+type(e).__name__
        rows.append(row); write('gland_failures.tsv',rows); milestone(k,row['status'])

if __name__=='__main__':
    {'recover':recover,'glands':glands}[sys.argv[1]]()
