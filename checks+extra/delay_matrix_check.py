"""
delay_matrix_check.py: what the zeros of the delay matrix are, and the distance from every node to SPF through
the tracts (shortest path), compared with the wiring-based motorness. Run from the repo folder.
"""
import numpy as np
from matplotlib import pyplot as plt
from scipy.io import loadmat
from scipy.sparse.csgraph import shortest_path

from data_utils import load_atlas
HEALTHY_SC_PATH = "input_data/ANTONIO_20regiones_DET_PROB.mat"

DELAY_PATH = HEALTHY_SC_PATH   # the same file as in feature_correlations.py
DELAY_KEY = "Dprob"                   # variable name inside the .mat (ignored for .npy)


D = loadmat(DELAY_PATH)[DELAY_KEY] if DELAY_PATH.endswith(".mat") else np.load(DELAY_PATH)
D = np.asarray(D, float)
names, zones = load_atlas()
spf = zones == "SPF"
outside = ~spf
C = loadmat(HEALTHY_SC_PATH)["Cprob"].astype(float)
np.fill_diagonal(C, 0)
off = ~np.eye(246, dtype=bool)

print(f"delays: {np.mean(D[off] > 0):.1%} of pairs nonzero (healthy SC: {np.mean(C[off] > 0):.1%}), "
      f"symmetric: {np.allclose(D, D.T)}")
print(f"        delay and tract: {np.sum((D > 0) & (C > 0))}, delay without a tract: {np.sum((D > 0) & (C == 0) & off)}, "
      f"tract without a delay: {np.sum((D == 0) & (C > 0))}")

# zeros = no tract, so the distance between two nodes is the shortest path through the tracts
geodesic = shortest_path(D, directed=False)                     # dense input: 0 means no edge
d_spf = geodesic[:, spf].min(axis=1)                            # to the nearest SPF node, 0 inside SPF
print(f"        distance to the nearest SPF node through the tracts, nodes outside SPF: "
      f"median {np.median(d_spf[outside]):.3g}, at 0: {np.sum(d_spf[outside] == 0)}, "
      f"unreachable: {np.sum(~np.isfinite(d_spf))}")

m_distance = np.exp(-d_spf / np.median(d_spf[outside]))         # motorness by distance
total = C.sum(axis=1)
m_wiring = np.divide(C[:, spf].sum(axis=1), total, out=np.zeros(246), where=total > 0)   # motorness by wiring
r = np.corrcoef(m_distance[outside], m_wiring[outside])[0, 1]
print(f"        motorness by distance vs by wiring, nodes outside SPF: r = {r:.2f}")

plt.figure(1, figsize=(16, 4))
plt.clf()
ax = plt.subplot(1, 4, 1)
im = ax.imshow(np.ma.masked_equal(D, 0), cmap="viridis")
plt.colorbar(im, ax=ax, fraction=0.046)
ax.set_title("delay matrix (white = 0)", fontsize=9)
ax = plt.subplot(1, 4, 2)
both = (D > 0) & (C > 0)
ax.scatter(D[both], C[both], s=2, alpha=0.3)
ax.set_yscale("log")
ax.set_xlabel("delay", fontsize=8)
ax.set_ylabel("healthy SC weight", fontsize=8)
ax.set_title("SC weight vs delay (pairs with both)", fontsize=9)
ax = plt.subplot(1, 4, 3)
ax.hist(d_spf[outside & np.isfinite(d_spf)], bins=30, color="0.5")
ax.set_xlabel("distance to the nearest SPF node, through the tracts", fontsize=8)
ax.set_ylabel("nodes outside SPF", fontsize=8)
ax.set_title("distance to SPF", fontsize=9)
ax = plt.subplot(1, 4, 4)
ax.scatter(m_wiring[outside], m_distance[outside], s=10, alpha=0.7)
ax.set_xlabel("motorness by wiring (share of wiring to SPF)", fontsize=8)
ax.set_ylabel("motorness by distance, exp(-d / median d)", fontsize=8)
ax.set_title(f"nodes outside SPF: r = {r:.2f}", fontsize=9)
for ax in plt.gcf().axes[1:]:
    if ax.get_label() != "<colorbar>":
        ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()