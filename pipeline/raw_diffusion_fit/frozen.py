import numpy as np
from scipy import ndimage
def declared_adc_normalization(native_gland_median, *, allow_thousand=True):
    """Return only the two declared unit normalizations; otherwise fail closed."""
    median = float(native_gland_median)
    if not np.isfinite(median):
        raise ValueError("native gland median is not finite")
    if 300.0 <= median <= 5000.0:
        return 1.0, "native_median_300_to_5000_um2_per_s;scale_1"
    if allow_thousand and 0.3 <= median <= 5.0:
        return (
            1000.0,
            "native_median_0.3_to_5_consistent_with_10^-3_mm2_per_s;"
            "scale_1000_to_um2_per_s",
        )
    raise ValueError(
        "native gland median is outside declared ADC normalization ranges"
    )

def measure(A_seg, mask, seg):
    row={}
    gland_values=A_seg[mask]
    good = np.isfinite(gland_values) & (gland_values > 1)
    coverage = good.sum() / mask.sum()
    row["coverage"] = round(100 * coverage, 1)
    if coverage < 0.85:
        row["status"] = "coverage_low"
        return row
    accepted_gland_values = gland_values[good]
    gland_median = float(np.median(accepted_gland_values))
    row["gland_med"] = int(gland_median)
    row["gland_iqr_lo"] = int(np.percentile(accepted_gland_values, 25))
    row["gland_iqr_hi"] = int(np.percentile(accepted_gland_values, 75))
    if not (300 <= gland_median <= 5000):
        row["status"] = "adc_range_suspicious"
        row["note"] = f"med={gland_median:.0f}"
        return row
    t2_spacing = np.asarray(seg.header.get_zooms()[:3])
    for percentile, key in ((40, "idx_p40"), (30, "idx_p30"), (50, "idx_p50")):
        threshold = np.percentile(accepted_gland_values, percentile)
        low = mask & np.isfinite(A_seg) & (A_seg < threshold)
        labels, region_count = ndimage.label(
            low, structure=np.ones((3, 3, 3))
        )
        if region_count == 0:
            continue
        sizes = ndimage.sum(
            low, labels, index=np.arange(1, region_count + 1)
        )
        largest_label = int(np.argmax(sizes)) + 1
        region = labels == largest_label
        row[f"{key}_med"] = int(np.median(A_seg[region]))
        if percentile == 40:
            row["idx_p40_cc"] = round(
                region.sum() * np.prod(t2_spacing) / 1000, 2
            )
            row["idx_p40_frac"] = round(
                100 * region.sum() / mask.sum(), 1
            )
    row["status"]="ok"
    return row
