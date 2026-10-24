#!/usr/bin/env python3
"""Re-run the 510-variant subcapsular grid (search, maximum-search permutation, bootstrap reselection) and the selected
variant summaries on the corrected re-executed map of MS5R0003 (coded real-world value mapping applied before any region
or voxel step). All other staged inputs are the as-executed files, linked unchanged. Aggregate outputs only."""
import os, sys
from pathlib import Path
import nibabel as nib, numpy as np
sys.excepthook = lambda et, ev, tb: print(f"error {et.__name__} (message suppressed)", file=sys.stderr)
MS5 = Path("/path/to/study_v2/manuscript5")
SRC = MS5 / "analysis/stability_screen_20260923/staged"
HERE = Path(__file__).resolve().parent
VIEW = HERE / "staged_view"
for sub in ("masks", "maps"):
    (VIEW / sub).mkdir(parents=True, exist_ok=True)
    for f in (SRC / sub).iterdir():
        dst = VIEW / sub / f.name
        if f.name == "MS5R0003_adc_reexecuted.nii.gz":
            continue
        if not dst.exists():
            os.symlink(f, dst)
R = nib.load(str(SRC / "maps/MS5R0003_adc_reexecuted.nii.gz"))
dst = VIEW / "maps/MS5R0003_adc_reexecuted.nii.gz"
if not dst.exists():
    nib.save(nib.Nifti1Image((0.815406 * R.get_fdata() - 1168.59).astype(np.float32), R.affine, R.header), str(dst))
sys.path.insert(0, str(HERE.parent))
import run_grid as g, run_selected_variant as s
REF = MS5 / "analysis/work-weakness_20260926/corrected_20260930/private/paired_values_corrected.tsv"
for mod in (g, s):
    mod.STAGED = VIEW; mod.OUT = HERE
    if hasattr(mod, "REF"):
        mod.REF = REF
import contextlib, io
which = sys.argv[1]
with contextlib.redirect_stdout(io.StringIO()):
    (g if which == "grid" else s).main()
print("done", which)
