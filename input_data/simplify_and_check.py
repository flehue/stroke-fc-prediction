import numpy as np
import pandas as pd
from scipy.io import loadmat

def node_strength(matrix):
    """Node strength of an undirected N×N matrix: sum of each row, without the diagonal."""
    matrix = np.asarray(matrix, dtype=float)
    return matrix.sum(axis=1) - np.diag(matrix)


#%% first save everything in npz format

#save_sc_ns
def save_sc_ns():
    sc_h = loadmat("ANTONIO_20regiones_DET_PROB.mat")["Cprob"]
    pre_sc_subs = np.load("aligned_lesioned_SCs.npz")
    
    out = {}
    out["healthy"] = node_strength(sc_h)
    for sub in pre_sc_subs:
        if sub == "hand_mask": ##extra structural which is not a patient and antonio put in
            continue
        mat = pre_sc_subs[sub]
        sc_ns = node_strength(mat)
        out[sub] = sc_ns
        
    np.savez_compressed("sc_ns.npz",**out)

# lesion overlap    
def save_csv(path="lesion_overlaps_rois.csv",index_col="Lesion"):
    path_lut = r"C:\Users\flehu\OneDrive\Escritorio\postdocs\wael_post\fernando_stroke\data\atlas\BN_Atlas_246_LUT_with_size.csv"
    lut = pd.read_csv(path_lut)
    names = np.array(lut["Label"]) ##para ordenar areas
    
    table = pd.read_csv(path,index_col=index_col)
    table = table[names]                       # reorder columns to LUT order
    table_npz = {lesion: row.to_numpy(dtype=float) for lesion, row in table.iterrows() if lesion != "hand_mask"}
    
    np.savez_compressed(path.replace(".csv",".npz"),**table_npz)
    return table_npz
    
    
# save_sc_ns()
# dic_overlap = save_csv(path="lesion_overlaps_rois.csv",index_col = "Lesion")
# dic_peak_shift = save_csv(path="peak-diff_allsubs.csv",index_col = "Unnamed: 0")
# dic_wasserstein = save_csv(path="wasserstein_allsubs.csv",index_col = "Unnamed: 0")
# dic_jensen_shannon = save_csv(path="jensen-shannon_allsubs.csv",index_col = "Unnamed: 0")



#%% now a check
import matplotlib.pyplot as plt

sc = np.load("sc_ns.npz")
overlap = np.load("lesion_overlaps_rois.npz")
spectral = {"wasserstein": np.load("wasserstein_allsubs.npz"),
            "peak_shift": np.load("peak-diff_allsubs.npz"),
            "jensen_shannon": np.load("jensen-shannon_allsubs.npz")}

# 1) same patients everywhere?
patients = set(overlap.files)
print(f"overlap: {len(patients)} patients")
for name, f in [("sc_ns", sc)] + list(spectral.items()):
    subs = set(f.files) - {"healthy"}
    print(f"{name}: {len(subs)} patients, {len(subs & patients)} shared with overlap, "
          f"only here: {sorted(subs - patients)[:5]}, missing: {sorted(patients - subs)[:5]}")

# 2) a lesioned connectome can only lose strength
n_up = sum((sc[s] > sc["healthy"] * (1 + 1e-9)).sum() for s in sc.files if s != "healthy")
print(f"nodes where a patient's SC strength is above healthy: {n_up} (should be 0)")

# 3) nodal change per patient: SC loss and spectral distance from healthy, ideally greater in lesion
features = {"SC loss (relative)": {s: (sc["healthy"] - sc[s]) / sc["healthy"]
                                   for s in sc.files if s != "healthy"}}
for name, f in spectral.items():
    features[f"|{name}|"] = {s: np.abs(f[s]) for s in f.files}

# plot: overlap and each change along the nodes, for the largest and a median lesion
n_lesioned = {s: (overlap[s] > 0).sum() for s in overlap.files}
ranked = sorted((s for s in n_lesioned if n_lesioned[s] > 0), key=n_lesioned.get)
examples = [ranked[-1], ranked[len(ranked) // 2]]

n_rows = len(features) + 1
plt.figure(1, figsize=(12, 9)); plt.clf()
for col, s in enumerate(examples):
    lesioned = np.where(overlap[s] > 0)[0]
    ax = plt.subplot(n_rows, 2, col + 1)
    ax.bar(np.arange(len(overlap[s])), overlap[s], color="k")
    ax.set_title(f"{s}: {len(lesioned)} lesioned nodes (red)"); ax.set_ylabel("overlap")
    for row, (name, values) in enumerate(features.items()):
        ax = plt.subplot(n_rows, 2, 2 * (row + 1) + col + 1, sharex=ax)
        ax.plot(values[s], color="gray", lw=0.8)
        ax.plot(lesioned, values[s][lesioned], "r.")
        ax.set_ylabel(name, fontsize=8)
    ax.set_xlabel("node (LUT order)")
plt.tight_layout()
plt.savefig("aligned.png", dpi=150)
plt.show()

######### chequear si estan bien alineados viendo que el cambio es mayor en ipsilesional
path_lut = r"C:\Users\flehu\OneDrive\Escritorio\postdocs\wael_post\fernando_stroke\data\atlas\BN_Atlas_246_LUT_with_size.csv"
left = pd.read_csv(path_lut)["Label"].str.endswith("_L").to_numpy()

for name, f in spectral.items():
    same_side = [(overlap[s][left].sum() > overlap[s][~left].sum())
                 == (np.abs(f[s])[left].mean() > np.abs(f[s])[~left].mean())
                 for s in overlap.files if overlap[s].sum() > 0]
    v = np.abs(f["sub-180"])
    print(f"{name}: larger change on the lesion side in {100 * np.mean(same_side):.0f}% of patients | "
          f"sub-180 left {v[left].mean():.3g}, right {v[~left].mean():.3g}")
#%%


