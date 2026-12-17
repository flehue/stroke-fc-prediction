"""
lesion_volume_units.py

What units is LESION_VOLUME in? Two checks.

CHECK 1  Plausible range. In cc (= mL), stroke lesions go from well under 1 cc
         (small lacunes) to a few hundred cc (large middle cerebral artery
         infarcts). One hemisphere is about 500-600 cc. If the median is in the
         thousands, the units are mm3 or voxels instead.

CHECK 2  Consistency with the atlas region sizes (if the LUT has a size column).
         The overlap is the percent of the lesion inside each region, so
             lesion volume inside region i = overlap_i / 100 * LESION_VOLUME
         and that can never be larger than the region itself. For each guess of
         units, the script computes the fraction of each lesioned region that
         would be destroyed. The right guess has almost no impossible values
         (fraction > 1) and a maximum near 1 (some small regions fully inside
         big lesions). A guess that is too small gives tiny fractions everywhere;
         one that is too big gives many values above 1.

Run from the repo folder.
"""
import os
import numpy as np
import pandas as pd

from data_utils import INPUT_DIR, load_clinical, load_overlap

clin = load_clinical("BARTHEL")
overlap = load_overlap()
subs = [s for s in overlap if s in clin.index and np.isfinite(clin.loc[s, "LESION_VOLUME"])]
volume = clin.loc[subs, "LESION_VOLUME"].to_numpy(float)

#%% CHECK 1: range
print("CHECK 1 LESION_VOLUME percentiles 0 / 10 / 50 / 90 / 100:",
      np.round(np.percentile(volume, [0, 10, 50, 90, 100]), 3), f"(N = {len(subs)})")

#%% CHECK 2: consistency with the region sizes
lut = pd.read_csv(os.path.join(INPUT_DIR, "atlas", "BN_Atlas_246_LUT_with_size.csv"))
size_cols = [c for c in lut.columns if any(k in c.lower() for k in ("size", "vox", "vol"))]
print("CHECK 2 LUT columns:", list(lut.columns))

if not size_cols:
    print("CHECK 2 no size column in the LUT, skipped")
else:
    size = lut[size_cols[0]].to_numpy(float)
    print(f"CHECK 2 using column '{size_cols[0]}': regions from {size.min():.0f} to "
          f"{size.max():.0f}, total {size.sum():.0f} (in its own units)")
    guesses = {"LESION_VOLUME in cc, sizes in mm3 (1 mm voxels)": 1000,
               "LESION_VOLUME in cc, sizes in 2 mm voxels": 125,
               "LESION_VOLUME and sizes in the same units": 1}
    for label, factor in guesses.items():
        frac = np.concatenate([
            (np.nan_to_num(overlap[s]) / 100 * v * factor / size)[np.nan_to_num(overlap[s]) > 0]
            for s, v in zip(subs, volume)])
        atlas_cc = f"{size.sum() / factor:.0f} cc" if factor > 1 else "same units as LESION_VOLUME"
        print(f"  {label}:\n"
              f"      fraction of each lesioned region destroyed: median {np.median(frac):.3f}, "
              f"99th percentile {np.percentile(frac, 99):.2f}, max {frac.max():.2f}, "
              f"impossible (> 1) {np.mean(frac > 1):.1%}\n"
              f"      the whole atlas would be {atlas_cc}")
