#!/usr/bin/env python3
"""Re-run the 10 mm band analysis (run_bagel) on the corrected staged view (MS5R0003 re-executed map with its coded
real-world value mapping applied; all other inputs linked unchanged), then the 76-pair statistics (stats_76). Aggregate outputs."""
import contextlib, io, os, runpy, sys
from pathlib import Path
sys.excepthook = lambda et, ev, tb: print(f"error {et.__name__} (message suppressed)", file=sys.stderr)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run_bagel as rb
rb.STAGED = HERE / "staged_view"; rb.OUT = HERE
rb.REF = HERE.parents[1] / "work-weakness_20260926/corrected_20260930/private/paired_values_corrected.tsv"
assert (rb.STAGED / "maps/MS5R0003_adc_reexecuted.nii.gz").exists() and not (rb.STAGED / "maps/MS5R0003_adc_reexecuted.nii.gz").is_symlink()
with contextlib.redirect_stdout(io.StringIO()):
    rb.main()
os.chdir(HERE)
with contextlib.redirect_stdout(io.StringIO()):
    runpy.run_path(str(HERE.parent / "stats_76.py"), run_name="__main__")
print("done bagel and stats_76")
