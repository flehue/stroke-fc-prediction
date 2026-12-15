"""
fc_phase_checks.py

Is the envelope FC feature an artifact of the filter, and how does it compare
with phase measures that need no filter?
Uses the stored phases of the old single-seed simulations. Nothing is
re-simulated.

The envelope FC used in the paper:
    x = sin(theta) -> band-pass 5-15 Hz -> Hilbert envelope -> low-pass 1 Hz
    FC_ij = Pearson r between the envelopes of i and j
sin(theta) always has amplitude 1, so the envelope moves only when the node's
frequency moves in or out of the band. A node locked at a steady 10 Hz has a
flat envelope, so steady locking is invisible to envelope FC. What envelope FC
sees is nodes entering and leaving the band together (the Cabral et al. 2014
reading: groups that synchronize slow down into the band).

Phase measures, no filter. With C_ij = < exp(i(theta_j - theta_i)) >_t :
    PLV_ij  = |C_ij|      phase locking, blind to the mean lag
    cos_ij  = Re C_ij     phase locking times cos(mean lag)
    imag_ij = |Im C_ij|   lagged part only (the EEG-style measure)

STEP 1  Reproduce the stored envelope node strength (fc_ns_band5-15) for one
        patient and healthy. If r is not close to 1, swap envelope_fc() for the
        original code before reading anything else.
STEP 2  One hit motor node of that patient: instantaneous frequency against the
        band edges, and its envelope over time, healthy vs lesioned.
STEP 3  All patients: node strength of envelope FC, PLV, cos and imag, median
        frequency and fraction of time inside the band. Saved in output/ in the
        same format as fc_ns_band5-15.npz (keys = subjects + "healthy").
        Loaded from output/ if already there.
STEP 4  What does the envelope change track? Per patient, r across nodes between
        the envelope change (lesioned - healthy) and the change in PLV, cos and
        time inside the band. Then the paper's feature (mean over hit motor
        nodes) computed with each measure, against the envelope one.
STEP 5  Does losing structure lower FC? Per patient, r across nodes between the
        SC node strength change and the FC change, for each measure. Top row
        all nodes, bottom row intact nodes only (remote effects).

Expected before running:
    STEP 4: if the envelope change follows time-in-band (r near 1) more than
            PLV, the envelope tracks frequency, not locking.
    STEP 5: PLV should drop where SC drops (r > 0 in nearly all patients). If
            PLV does and the envelope does not, the negative SC signs in the
            neighbor analysis likely come from the envelope.

Run from the repo folder (where input_data/ and data_utils.py are).
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, hilbert,filtfilt
from scipy.ndimage import uniform_filter1d

from data_utils import load_atlas, load_overlap, region_nodes

#%% SETTINGS
SIM_PATH = "/media/elida/EA2AAEAE2AAE76EB/fernando/stroke/elida_stroke/KuramotoNetworksPackage-main/KuramotoNetworksPackage-main/output_timeseries"
LES_FOLDER = os.path.join(SIM_PATH, "lesiones_N_246")
HEALTHY_FILE = os.path.join(SIM_PATH, "healthy_N_246_OP", "N246_K400.000_MD0.024_seed335.mat")
FILE_END = "_N246_K400.000_MD0.024_seed335.mat"

FS = 1000             # Hz
BAND = (5, 15)        # Hz
LOWPASS = 1           # Hz, applied to the envelope
FILTER_ORDER = 4      # match the original pipeline
TRANSIENT_S = 20       # seconds dropped at the start
EDGE_S = 0            # seconds dropped at each end after filtering
FREQ_SMOOTH_S = 0.1   # window for smoothing the instantaneous frequency
SUB = "sub-003"       # patient for STEPS 1-2

MEASURES = ["env", "plv", "cos", "imag", "freq", "in_band"]


def load_theta(path):
    theta = loadmat(path)["theta"]
    return theta[int(TRANSIENT_S * FS):]


def cut(x):
    edge = int(EDGE_S * FS)
    return x[edge:len(x) - edge]



def bandpass_filter(x, low, high, fs, order=4, axis=0):
    nyq = fs / 2
    b, a = butter(order, [low / nyq, high / nyq], btype='band')
    return filtfilt(b, a, x, axis=axis)
 
 
def lowpass_filter(x, cutoff_freq, fs, order=4, axis=0):
    nyq = fs / 2
    b, a = butter(order, cutoff_freq / nyq, btype='low')
    return filtfilt(b, a, x, axis=axis)

def envelope_fc(theta):
    x = bandpass_filter(np.sin(theta), BAND[0], BAND[1], FS, axis=0)
    env = lowpass_filter(np.abs(hilbert(x, axis=0)), LOWPASS, FS, axis=0)
    env = cut(env)
    return np.corrcoef(env.T), env


def phase_fc(theta):
    z = np.exp(1j * cut(theta))
    C = z.conj().T @ z / len(z)
    return np.abs(C), C.real, np.abs(C.imag)


def inst_freq(theta):
    f = np.gradient(np.unwrap(theta, axis=0), axis=0) * FS / (2 * np.pi)
    return cut(uniform_filter1d(f, int(FREQ_SMOOTH_S * FS), axis=0))


def strength(M):
    return (M.sum(1) - np.diag(M)) / (len(M) - 1)


def node_measures(theta):
    env_fc, _ = envelope_fc(theta)
    plv, cos, imag = phase_fc(theta)
    f = inst_freq(theta)
    return {"env": strength(env_fc), "plv": strength(plv), "cos": strength(cos),
            "imag": strength(imag), "freq": np.median(f, axis=0),
            "in_band": np.mean((f >= BAND[0]) & (f <= BAND[1]), axis=0)}


def r_across_nodes(a, b, mask=None):
    ok = np.isfinite(a) & np.isfinite(b)
    if mask is not None:
        ok &= mask
    if ok.sum() < 3 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return np.nan
    return np.corrcoef(a[ok], b[ok])[0, 1]


#%% STEP 1: reproduce the stored envelope node strength
names, zones = load_atlas()
overlap = load_overlap()
fc_ns = np.load("input_data/fc_ns_band5-15.npz")
sc_ns = np.load("input_data/sc_ns.npz")

theta_h = load_theta(HEALTHY_FILE)
theta_s = load_theta(os.path.join(LES_FOLDER, SUB + FILE_END))
fc_h, env_h = envelope_fc(theta_h)
fc_s, env_s = envelope_fc(theta_s)

plt.figure(1); plt.clf()
for k, (key, fc) in enumerate([("healthy", fc_h), (SUB, fc_s)]):
    r = r_across_nodes(strength(fc), fc_ns[key])
    print(f"STEP 1 {key}: r with stored node strength = {r:.3f}")
    ax = plt.subplot(1, 2, k + 1)
    ax.scatter(fc_ns[key], strength(fc), s=8)
    ax.set_xlabel("stored node strength (fc_ns_band5-15)")
    ax.set_ylabel("recomputed node strength")
    ax.set_title(f"{key}, r = {r:.3f}")
plt.tight_layout(); plt.show()

#%% STEP 2: one hit motor node, frequency vs band edges
hit = region_nodes("intersection", overlap[SUB], names, zones)
if not hit.any():
    hit = region_nodes("lesion", overlap[SUB], names, zones)
node = np.flatnonzero(hit)[np.nanargmax(overlap[SUB][hit])]

freq_h, freq_s = inst_freq(theta_h), inst_freq(theta_s)
f_h, f_s = freq_h[:, node], freq_s[:, node]
t = np.arange(len(f_h)) / FS
center = np.mean(BAND)

for key, f, env in [("healthy", f_h, env_h[:, node]), (SUB, f_s, env_s[:, node])]:
    in_band = np.mean((f >= BAND[0]) & (f <= BAND[1]))
    r = np.corrcoef(env, np.abs(f - center))[0, 1]
    print(f"STEP 2 {key}, node {names[node]}: time in band = {in_band:.2f}, "
          f"r(envelope, |freq - {center:g} Hz|) over time = {r:.2f}")

plt.figure(2); plt.clf()
ax = plt.subplot(2, 2, 1)
ax.axhspan(*BAND, color="0.9")
ax.plot(t, f_h, lw=0.5, label="healthy")
ax.plot(t, f_s, lw=0.5, label=SUB)
ax.set_xlabel("time (s)"); ax.set_ylabel("instantaneous frequency (Hz)")
ax.set_title(f"node {names[node]}"); ax.legend()
ax = plt.subplot(2, 2, 2)
ax.plot(t, env_h[:, node], lw=0.5, label="healthy")
ax.plot(t, env_s[:, node], lw=0.5, label=SUB)
ax.set_xlabel("time (s)"); ax.set_ylabel(f"envelope {BAND[0]}-{BAND[1]} Hz")
ax = plt.subplot(2, 2, 3)
bins = np.linspace(min(f_h.min(), f_s.min()), max(f_h.max(), f_s.max()), 80)
ax.hist(f_h, bins, alpha=0.5, label="healthy")
ax.hist(f_s, bins, alpha=0.5, label=SUB)
for edge in BAND:
    ax.axvline(edge, color="k", ls="--")
ax.set_xlabel("instantaneous frequency, this node (Hz)")
ax = plt.subplot(2, 2, 4)
med_h, med_s = np.median(freq_h, axis=0), np.median(freq_s, axis=0)
bins = np.linspace(min(med_h.min(), med_s.min()), max(med_h.max(), med_s.max()), 40)
ax.hist(med_h, bins, alpha=0.5, label="healthy")
ax.hist(med_s, bins, alpha=0.5, label=SUB)
for edge in BAND:
    ax.axvline(edge, color="k", ls="--")
ax.set_xlabel("median frequency, all 246 nodes (Hz)")
plt.tight_layout(); plt.show()

#%% STEP 3: node measures for all patients (slow the first time)
os.makedirs("output", exist_ok=True)
paths = {m: f"output/phasecheck_{m}.npz" for m in MEASURES}
if all(os.path.exists(p) for p in paths.values()):
    res = {m: dict(np.load(paths[m])) for m in MEASURES}
else:
    from joblib import Parallel, delayed
    N_JOBS = 10   # each worker needs about 1.5 GB of RAM

    def file_measures(file):
        theta = load_theta(os.path.join(LES_FOLDER, file))
        return file.replace(FILE_END, ""), node_measures(theta)

    files = sorted(f for f in os.listdir(LES_FOLDER)
                   if f.endswith(FILE_END) and f.replace(FILE_END, "") in overlap)
    outs = Parallel(n_jobs=N_JOBS, verbose=5)(delayed(file_measures)(f) for f in files)
    outs.append(("healthy", node_measures(theta_h)))
    res = {m: {sub: out[m] for sub, out in outs} for m in MEASURES}
    for m in MEASURES:
        np.savez(paths[m], **res[m])

#%% STEP 4: what does the envelope change track?
subs = [s for s in res["env"] if s != "healthy" and s in overlap]
change = {m: {s: res[m][s] - res[m]["healthy"] for s in subs} for m in MEASURES}

plt.figure(3); plt.clf()
for k, m in enumerate(["plv", "cos", "in_band"]):
    r = np.array([r_across_nodes(change["env"][s], change[m][s]) for s in subs])
    r = r[np.isfinite(r)]
    print(f"STEP 4 envelope change vs {m} change: median r across nodes = "
          f"{np.median(r):.2f} ({len(r)} patients)")
    ax = plt.subplot(1, 3, k + 1)
    ax.hist(r, 30)
    ax.axvline(0, color="k", ls="--")
    ax.set_xlabel("r across nodes (one per patient)")
    ax.set_title(f"envelope change vs {m} change")
plt.tight_layout(); plt.show()

hit_mask = {s: region_nodes("intersection", overlap[s], names, zones) for s in subs}
hit_subs = [s for s in subs if hit_mask[s].any()]
feature = {m: np.array([res[m][s][hit_mask[s]].mean() for s in hit_subs])
           for m in MEASURES}

plt.figure(4); plt.clf()
for k, m in enumerate(["plv", "cos", "in_band"]):
    r, p = stats.pearsonr(feature[m], feature["env"])
    print(f"STEP 4 feature, envelope vs {m}: r = {r:.2f}, p = {p:.3g}, "
          f"N = {len(hit_subs)}")
    ax = plt.subplot(1, 3, k + 1)
    ax.scatter(feature[m], feature["env"], s=10)
    ax.set_xlabel(f"{m}, mean over hit motor nodes")
    ax.set_ylabel("envelope node strength, same nodes")
    ax.set_title(f"r = {r:.2f}")
plt.tight_layout(); plt.show()

#%% STEP 5: does losing structure lower FC?
sc_change = {s: sc_ns[s] - sc_ns["healthy"] for s in subs}
intact = {s: ~region_nodes("lesion", overlap[s], names, zones) for s in subs}

plt.figure(5); plt.clf()
for row, (label, masks) in enumerate([("all nodes", None), ("intact nodes", intact)]):
    for k, m in enumerate(["env", "plv", "cos"]):
        r = np.array([r_across_nodes(sc_change[s], change[m][s],
                                     None if masks is None else masks[s])
                      for s in subs])
        r = r[np.isfinite(r)]
        print(f"STEP 5 {label}, SC change vs {m} change: median r = "
              f"{np.median(r):.2f}, positive in {np.mean(r > 0):.0%} of {len(r)}")
        ax = plt.subplot(2, 3, 3 * row + k + 1)
        ax.hist(r, 30)
        ax.axvline(0, color="k", ls="--")
        ax.set_xlabel("r across nodes (one per patient)")
        ax.set_title(f"{label}: SC change vs {m} change")
plt.tight_layout(); plt.show()