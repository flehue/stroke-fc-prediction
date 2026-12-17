"""
neurosynth_motor_map.py: motor-ness of each Brainnetome node from the Neurosynth "motor" map, and where SPF and
IFG fall in it. Nothing here touches recovery.

THE RECIPE (fixed before looking)
    map:   Neurosynth term "motor", association test (reverse inference), as downloaded from neurosynth.org
    m_i  = mean of the map over the voxels of node i (Brainnetome 2 mm atlas), negatives set to 0,
           divided by the largest node value, so m runs from 0 to 1
    This m replaces the zone entirely: no SPF, no IFG, no SC step. It is used as is, whatever it covers.

WHAT IT SHOWS
    STEP 1  m for every node, sorted, with SPF and IFG nodes coloured; the top 20 nodes
    STEP 2  mean m in each atlas zone (Region_alter), SPF and IFG highlighted; m for each IFG subregion
    STEP 3  how this m compares with the m from the healthy SC (wiring to SPF) used so far
    Saves output/m_neurosynth_motor.npy (246 values, LUT order).

Expected before looking: published Neurosynth motor maps centre on M1, SMA, thalamus and putamen, so SPF should
rank high and IFG lower, maybe with some weight on its posterior part (area 44, next to ventral premotor cortex).

Run from the repo folder.
"""
import os
import numpy as np
import pandas as pd
import nibabel as nib
from matplotlib import pyplot as plt
from scipy.io import loadmat

from data_utils import INPUT_DIR, load_atlas

#SETTINGS
MAP_PATH = r"input_data/atlas/motor_association-test_z_FDR_0.01.nii.gz"        # FILL: the Neurosynth "motor" association-test map (.nii.gz)
ATLAS_PATH = r"input_data/atlas/BN_Atlas_246_1mm.nii.gz"      # FILL: the Brainnetome 2 mm atlas the overlaps were computed with (.nii.gz)
HEALTHY_SC_PATH = "input_data/ANTONIO_20regiones_DET_PROB.mat"
HIGHLIGHT = {"SPF": "k", "IFG": "tab:orange"}

#%% STEP 1. m from the map
names, zones = load_atlas()
lut = pd.read_csv(os.path.join(INPUT_DIR, "atlas", "BN_Atlas_246_LUT_with_size.csv"))
labels = lut["Number"].to_numpy(int)

atlas_img, map_img = nib.load(ATLAS_PATH), nib.load(MAP_PATH)
if map_img.shape[:3] != atlas_img.shape[:3] or not np.allclose(map_img.affine, atlas_img.affine):
    from nilearn.image import resample_to_img            # only needed if the grids differ
    map_img = resample_to_img(map_img, atlas_img, interpolation="continuous")
atlas = np.rint(atlas_img.get_fdata()).astype(int)
values = map_img.get_fdata()[..., 0] if map_img.ndim == 4 else map_img.get_fdata()

m_ns = np.array([values[atlas == label].mean() if np.any(atlas == label) else 0 for label in labels])
m_ns = np.clip(m_ns, 0, None)
m_ns = m_ns / m_ns.max()
os.makedirs("output", exist_ok=True)
np.save("output/m_neurosynth_motor.npy", m_ns)

top = np.argsort(m_ns)[::-1][:20]
print("STEP 1: top 20 nodes by Neurosynth motor-ness:")
print("        " + ", ".join(f"{names[i]} ({zones[i]}) {m_ns[i]:.2f}" for i in top))
print(f"        nodes with m > 0: {np.sum(m_ns > 0)} of {len(m_ns)}")

plt.figure(1, figsize=(10, 3))
plt.clf()
ax = plt.subplot(1, 1, 1)
order = np.argsort(m_ns)[::-1]
colors = [HIGHLIGHT.get(zones[i], "0.75") for i in order]
ax.bar(range(len(m_ns)), m_ns[order], color=colors, width=1)
ax.set_xlabel("nodes, sorted (black = SPF, orange = IFG)")
ax.set_ylabel("m, Neurosynth motor")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()

#%% STEP 2. by zone, and inside IFG
by_zone = pd.Series(m_ns).groupby(zones).mean().sort_values(ascending=False)
print("STEP 2: mean m per zone:", ", ".join(f"{z} {v:.2f}" for z, v in by_zone.items()))
ifg = zones == "IFG"
print("        IFG subregions:", ", ".join(f"{n} {v:.2f}" for n, v in zip(names[ifg], m_ns[ifg])))

plt.figure(2, figsize=(8, 3.5))
plt.clf()
ax = plt.subplot(1, 1, 1)
ax.bar(range(len(by_zone)), by_zone.to_numpy(), color=[HIGHLIGHT.get(z, "0.75") for z in by_zone.index])
ax.set_xticks(range(len(by_zone)), by_zone.index, rotation=90)
ax.set_ylabel("mean m in the zone")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()

#%% STEP 3. against the m used so far (wiring to SPF in the healthy SC)
C = loadmat(HEALTHY_SC_PATH)["Cprob"].astype(float)
np.fill_diagonal(C, 0)
spf = zones == "SPF"
total = C.sum(axis=1)
m_sc = np.divide(C[:, spf].sum(axis=1), total, out=np.zeros(len(C)), where=total > 0)
m_sc[spf] = 1
print(f"STEP 3: r(Neurosynth m, SC m) = {np.corrcoef(m_ns, m_sc)[0, 1]:.2f}")

plt.figure(3, figsize=(4.5, 4))
plt.clf()
ax = plt.subplot(1, 1, 1)
ax.scatter(m_sc, m_ns, s=12, c=[HIGHLIGHT.get(z, "0.75") for z in zones])
ax.set_xlabel("m from the healthy SC (wiring to SPF)")
ax.set_ylabel("m from Neurosynth motor")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()
