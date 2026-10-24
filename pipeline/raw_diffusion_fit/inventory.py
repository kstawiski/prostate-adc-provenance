from __future__ import annotations
import csv, math, os, re
from pathlib import Path
import pydicom

def _num(ds,names):
    for n in names:
        if hasattr(ds,n):
            try:return float(getattr(ds,n))
            except: pass
    return None
def _bvals(ds):
    out=[]
    for n in ('DiffusionBValue',):
        x=_num(ds,[n]);
        if x is not None: out.append(x)
    for tag in [(0x0019,0x100c),(0x0043,0x1039),(0x2001,0x1003)]:
        if tag in ds:
            try:
                x=ds[tag].value
                if isinstance(x,(list,tuple)): out += [float(v) for v in x]
                else: out.append(float(str(x).split('\\')[0]))
            except: pass
    if hasattr(ds,'PerFrameFunctionalGroupsSequence'):
        for fg in ds.PerFrameFunctionalGroupsSequence:
            seq=getattr(fg,'MRDiffusionSequence',[])
            if seq and hasattr(seq[0],'DiffusionBValue'):
                try: out.append(float(seq[0].DiffusionBValue))
                except: pass
    return sorted(set(round(x,3) for x in out if math.isfinite(x)))
def _orient(ds):
    x=getattr(ds,'ImageOrientationPatient',None)
    if x is None and hasattr(ds,'PerFrameFunctionalGroupsSequence'):
        for fg in ds.PerFrameFunctionalGroupsSequence:
            s=getattr(fg,'PlaneOrientationSequence',None)
            if s: x=getattr(s[0],'ImageOrientationPatient',None); break
    if x is None:return 'unknown'
    try:
        import numpy as np
        n=np.abs(np.cross(np.asarray(x[:3],float),np.asarray(x[3:],float)))
        return ['sagittal','coronal','axial'][int(np.argmax(n))]
    except:return 'unknown'
def inventory_patient(ms5r, dicom_dir):
    groups={}
    files=[p for p in Path(dicom_dir).rglob('*') if p.is_file()]
    # Exports can contain tens of thousands of unrelated objects; inspect a
    # bounded deterministic prefix while retaining complete series seen there.
    for p in sorted(files)[:5000]:
        if not p.is_file(): continue
        try: ds=pydicom.dcmread(str(p),stop_before_pixels=True,force=True)
        except: continue
        suid=str(getattr(ds,'SeriesInstanceUID','')); 
        if not suid: continue
        groups.setdefault(suid,[]).append((p,ds))
    rows=[]
    for suid,items in groups.items():
        ds=items[0][1]; enhanced=hasattr(ds,'PerFrameFunctionalGroupsSequence'); nframes=int(getattr(ds,'NumberOfFrames',0) or 0)
        dec=0
        for p,q0 in items[:20]:
            try:
                q=pydicom.dcmread(str(p),stop_before_pixels=False,force=True)
                if 'PixelData' not in q: continue
                # Fast integrity test for native uncompressed data; compressed data
                # is decoded only when its payload is plausibly complete.
                bits=int(getattr(q,'BitsAllocated',16)); samp=int(getattr(q,'SamplesPerPixel',1))
                nf=int(getattr(q,'NumberOfFrames',1) or 1); expected=int(q.Rows)*int(q.Columns)*nf*samp*bits//8
                payload=len(q.PixelData)
                if str(getattr(q,'TransferSyntaxUID','')).endswith('.1') and payload < expected: continue
                _=q.pixel_array; dec+=1
            except: pass
        desc=str(getattr(ds,'SeriesDescription',''))
        low=desc.lower(); typ='vendor_adc' if ('adc' in low or 'apparent diffusion' in low) and not any(x in low for x in ('calc','computed','synth','tracew')) else ('trace_or_computed' if any(x in low for x in ('calc','computed','synth','tracew','trace')) else 'raw_diffusion')
        rows.append({'ms5r_key':ms5r,'series_uid_sha256':__import__('hashlib').sha256(suid.encode()).hexdigest(),'sop_class':'Enhanced MR' if enhanced else 'single-frame','modality':str(getattr(ds,'Modality','')),'series_description':re.sub(r'[^A-Za-z0-9_ .-]','_',desc)[:120],'orientation':_orient(ds),'rows':getattr(ds,'Rows',''),'columns':getattr(ds,'Columns',''),'pixel_spacing':'\\'.join(map(str,getattr(ds,'PixelSpacing',[]))),'slice_or_frame_count':nframes if enhanced else len(items),'pixel_decodable_all':dec==len(items) if len(items)<=20 else dec==min(len(items),20),'b_values':'\\'.join(map(str,_bvals(ds))),'series_type':typ})
    return rows
def write_inventory(rows,out_tsv):
    fields=list(rows[0]) if rows else ['ms5r_key']
    with open(out_tsv,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,delimiter='\t'); w.writeheader(); w.writerows(rows)
