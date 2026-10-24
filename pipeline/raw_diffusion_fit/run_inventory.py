import csv, pathlib, sys
sys.path.insert(0,str(pathlib.Path(__file__).parent))
from inventory import inventory_patient, write_inventory
base=pathlib.Path('/path/to/study_v2/manuscript5/analysis/mri_segmentation'); out=base/'adc_recovery_20260922/inventory'; out.mkdir(parents=True,exist_ok=True)
cw={r['source_identifier']:r['ms5r_key'] for r in csv.DictReader(open(base/'segmentation_extension_20260908/analysis/private_crosswalk/ms5r_source_crosswalk.tsv'),delimiter='\t')}
targets=[]
for fn, pred in [('inputs/adc_full_adjudicated.tsv',lambda r:r['status']=='adc_adjudication_unresolved'),('mri_prostate_volumes.tsv',lambda r:r['status']!='success')]:
 for r in csv.DictReader(open(base/fn),delimiter='\t'):
  if pred(r): targets.append((cw[r['pesel']],r['pesel']))
link={r['pesel']:r['dicom_dir'] for r in csv.DictReader(open('/path/to/study/analysis/dicom_cohort_linkage.tsv'),delimiter='\t')}
allrows=[]; summ=[]
for key,p in targets:
 rows=inventory_patient(key,link[p]); allrows.extend(rows); summ.append({'ms5r_key':key,'series_count':len(rows),'decodable_series':sum(bool(x['pixel_decodable_all']) for x in rows),'dicom_available':bool(rows)})
write_inventory(allrows,out/'series_inventory.tsv')
with open(out/'patient_summary.tsv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=summ[0].keys(),delimiter='\t');w.writeheader();w.writerows(summ)
print('inventory rows',len(allrows),'patients',len(summ))
