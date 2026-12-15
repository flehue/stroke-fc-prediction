"""
jsd_cap_checks.py

Does the Jensen-Shannon (JS) spectral feature saturate, and what does it
measure if it does?

JS compares a node's lesioned power spectrum with its healthy one, both
normalized to sum 1. It has a ceiling: it is maximal when the two spectra do
not overlap at all. With scipy's jensenshannon (natural log) the ceiling is
sqrt(ln 2) = 0.833. Kuramoto nodes have very narrow spectral peaks, so any shift
larger than the peak width makes the two spectra almost disjoint and JS hits
the ceiling: a node moving from 10 to 18 Hz and one moving from 10 to 35 Hz get
the same value. JS then works as a yes/no "did the peak move" measure.
Wasserstein (in Hz) and the peak shift keep growing with the size of the move.

STEP 1  Distribution of JS against the cap, for lesioned, mirror and other
        intact nodes.
STEP 2  Why: one node's spectrum, healthy vs lesioned (A6cvl_R in sub-003, the
        node that left the band in fc_phase_checks.py).
STEP 3  JS against measures without a ceiling: Wasserstein, |peak shift| and
        |median frequency change| (from the phases, filter free). Black line =
        mean JS in bins.
STEP 4  Is the JS feature a count? Per patient, mean JS over a region vs the
        fraction of that region's nodes at the cap. Then the lesion vs mirror
        contrast computed with JS, with that fraction, and with Wasserstein.

Expected before running:
    If many lesioned nodes sit at the cap and the binned JS flattens while the
    other measures keep growing, JS saturates.
    If mean JS over a region follows the fraction of saturated nodes (r near 1),
    the JS feature counts how many nodes moved their peak, not how far. That is
    not wrong, but it has to be described that way. Wasserstein keeps the "how
    far".

Run from the repo folder, after fc_phase_checks.py (uses output/phasecheck_freq.npz).
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.signal import welch
from scipy.spatial.distance import jensenshannon

from data_utils import load_atlas, load_overlap, region_nodes

#%% SETTINGS
SIM_PATH = "/media/elida/EA2AAEAE2AAE76EB/fernando/stroke/elida_stroke/KuramotoNetworksPackage-main/KuramotoNetworksPackage-main/output_timeseries"
LES_FOLDER = os.path.join(SIM_PATH, "lesiones_N_246")
HEALTHY_FILE = os.path.join(SIM_PATH, "healthy_N_246_OP", "N246_K400.000_MD0.024_seed335.mat")
FILE_END = "_N246_K400.000_MD0.024_seed335.mat"

FS = 1000             # Hz
TRANSIENT_S = 20      # same as in fc_phase_checks.py
CAP = np.sqrt(np.log(2))   # 1 if your JS used base=2, ln 2 if it is the squared divergence
NEAR = 0.95           # a node counts as saturated if JS >= NEAR * CAP
SUB = "sub-003"
NODE = "A6cvl_R"


def load_npz(path):
    d = dict(np.load(path))
    d.pop("healthy", None)
    return d


def finite(v):
    return v[np.isfinite(v)]


names, zones = load_atlas()
names = np.asarray(names)
overlap = load_overlap()
js = load_npz("input_data/jensen-shannon_allsubs.npz")
wass = load_npz("input_data/wasserstein_allsubs.npz")
peak = load_npz("input_data/peak-diff_allsubs.npz")
freq = dict(np.load("output/phasecheck_freq.npz"))

subs = [s for s in js if s in overlap and s in freq]
lesion = {s: region_nodes("lesion", overlap[s], names, zones) for s in subs}
mirror = {s: region_nodes("mirror", overlap[s], names, zones) for s in subs}
sat = {s: js[s] >= NEAR * CAP for s in subs}

#%% STEP 1: how often does JS sit at the cap, and where?
groups = {"lesioned": np.concatenate([js[s][lesion[s]] for s in subs]),
          "mirror": np.concatenate([js[s][mirror[s]] for s in subs]),
          "other intact": np.concatenate([js[s][~lesion[s] & ~mirror[s]] for s in subs])}

print(f"STEP 1 max JS = {np.nanmax(np.concatenate([js[s] for s in subs])):.4f}, "
      f"cap = {CAP:.4f}")
for label, v in groups.items():
    v = finite(v)
    print(f"STEP 1 {label} nodes: {np.mean(v >= NEAR * CAP):.0%} at the cap (n = {len(v)})")

plt.figure(1); plt.clf()
ax = plt.subplot(1, 1, 1)
bins = np.linspace(0, CAP * 1.02, 60)
for label, v in groups.items():
    ax.hist(finite(v), bins, alpha=0.5, density=True, label=label)
ax.axvline(CAP, color="k", ls="--", label="cap")
ax.set_xlabel("JS, node spectrum lesioned vs healthy"); ax.set_ylabel("density")
ax.legend()
plt.show()

#%% STEP 2: why it saturates: one node's spectrum, healthy vs lesioned
node = np.flatnonzero(names == NODE)[0]
spectra = {}
for key, path in [("healthy", HEALTHY_FILE), (SUB, os.path.join(LES_FOLDER, SUB + FILE_END))]:
    theta = loadmat(path)["theta"][int(TRANSIENT_S * FS):, node]
    f, P = welch(np.sin(theta), FS, nperseg=4 * FS)
    spectra[key] = P / P.sum()
d = jensenshannon(spectra["healthy"], spectra[SUB])
print(f"STEP 2 {NODE} in {SUB}: JS from these spectra = {d:.3f}, "
      f"stored = {js[SUB][node]:.3f}, cap = {CAP:.3f}")

plt.figure(2); plt.clf()
ax = plt.subplot(1, 1, 1)
for key, P in spectra.items():
    ax.plot(f, P, label=key)
ax.set_xlim(0, 50)
ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("normalized power")
ax.set_title(f"{NODE}, {SUB}: JS = {d:.3f} (cap {CAP:.3f})"); ax.legend()
plt.show()

#%% STEP 3: does JS stop growing while the spectrum keeps moving?
all_js = np.concatenate([js[s] for s in subs])
others = {"Wasserstein": np.concatenate([wass[s] for s in subs]),
          "|peak shift| (Hz)": np.abs(np.concatenate([peak[s] for s in subs])),
          "|median frequency change| (Hz)":
              np.concatenate([np.abs(freq[s] - freq["healthy"]) for s in subs])}

plt.figure(3); plt.clf()
for k, (label, x) in enumerate(others.items()):
    ok = np.isfinite(x) & np.isfinite(all_js)
    x, y = x[ok], all_js[ok]
    edges = np.linspace(0, np.percentile(x, 99), 21)
    centers = (edges[:-1] + edges[1:]) / 2
    idx = np.digitize(x, edges)
    means = np.array([y[idx == b].mean() if np.any(idx == b) else np.nan
                      for b in range(1, len(edges))])
    reach = centers[np.flatnonzero(means >= NEAR * CAP)]
    reach = f"{reach[0]:.2f}" if len(reach) else "never"
    print(f"STEP 3 binned JS reaches the cap at {label} = {reach}; "
          f"{label} keeps going up to {edges[-1]:.2f} (99th percentile)")
    ax = plt.subplot(1, 3, k + 1)
    ax.scatter(x, y, s=1, alpha=0.1)
    ax.plot(centers, means, "k-o", ms=3)
    ax.axhline(CAP, color="k", ls="--")
    ax.set_xlim(0, edges[-1])
    ax.set_xlabel(label); ax.set_ylabel("JS")
plt.tight_layout(); plt.show()

#%% STEP 4: is the JS feature a count of saturated nodes?
plt.figure(4); plt.clf()
for k, (label, region) in enumerate([("lesion", lesion), ("mirror", mirror)]):
    ok_subs = [s for s in subs if region[s].any()]
    mean_js = np.array([np.nanmean(js[s][region[s]]) for s in ok_subs])
    frac_sat = np.array([np.mean(sat[s][region[s]]) for s in ok_subs])
    ok = np.isfinite(mean_js)
    r = np.corrcoef(frac_sat[ok], mean_js[ok])[0, 1]
    print(f"STEP 4 {label}: mean JS vs fraction of nodes at the cap, "
          f"r = {r:.2f} (N = {ok.sum()})")
    ax = plt.subplot(1, 3, k + 1)
    ax.scatter(frac_sat, mean_js, s=10)
    ax.set_xlabel(f"fraction of {label} nodes at the cap")
    ax.set_ylabel(f"mean JS over {label} nodes"); ax.set_title(f"r = {r:.2f}")

both = [s for s in subs if lesion[s].any() and mirror[s].any()]
contrast = {
    "JS": np.array([np.nanmean(js[s][lesion[s]]) - np.nanmean(js[s][mirror[s]]) for s in both]),
    "fraction at cap": np.array([np.mean(sat[s][lesion[s]]) - np.mean(sat[s][mirror[s]]) for s in both]),
    "Wasserstein": np.array([np.nanmean(wass[s][lesion[s]]) - np.nanmean(wass[s][mirror[s]]) for s in both])}
for label, c in contrast.items():
    print(f"STEP 4 lesion > mirror with {label}: {np.mean(finite(c) > 0):.0%} of {len(finite(c))} patients")
ok = np.isfinite(contrast["JS"]) & np.isfinite(contrast["fraction at cap"])
r = np.corrcoef(contrast["fraction at cap"][ok], contrast["JS"][ok])[0, 1]
print(f"STEP 4 lesion - mirror contrast, JS vs fraction at cap: r = {r:.2f}")

ax = plt.subplot(1, 3, 3)
ax.scatter(contrast["fraction at cap"], contrast["JS"], s=10)
ax.axhline(0, color="k", ls="--"); ax.axvline(0, color="k", ls="--")
ax.set_xlabel("lesion - mirror, fraction at cap"); ax.set_ylabel("lesion - mirror, mean JS")
ax.set_title(f"r = {r:.2f}")
plt.tight_layout(); plt.show()
