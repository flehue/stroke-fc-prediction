"""
save_fc_matrices.py

Saves the full connectivity matrices of every patient and of healthy, small
enough to copy to another computer: envelope FC (the paper's), PLV and cos.

The matrices are symmetric with a diagonal of 1, so only the upper triangle is
stored: one vector of 246*245/2 = 30135 values per subject. One file per
measure, keys = subjects + "healthy", like the node-strength files.
float32 gives about 30 MB per measure. float16 halves that, with a resolution
of about 0.0005 near 1: fine to look at, too coarse for tiny differences.

To rebuild a matrix from a vector v:
    iu = np.triu_indices(246, 1)
    M = np.zeros((246, 246)); M[iu] = v; M = M + M.T; np.fill_diagonal(M, 1)

Same settings and filters as fc_phase_checks.py. Run from the repo folder.
"""
import os
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, filtfilt, hilbert
from joblib import Parallel, delayed

from data_utils import load_overlap

#%% SETTINGS
SIM_PATH = "/media/elida/EA2AAEAE2AAE76EB/fernando/stroke/elida_stroke/KuramotoNetworksPackage-main/KuramotoNetworksPackage-main/output_timeseries"
LES_FOLDER = os.path.join(SIM_PATH, "lesiones_N_246")
HEALTHY_FILE = os.path.join(SIM_PATH, "healthy_N_246_OP", "N246_K400.000_MD0.024_seed335.mat")
FILE_END = "_N246_K400.000_MD0.024_seed335.mat"

FS = 1000             # Hz
BAND = (5, 15)        # Hz
LOWPASS = 1           # Hz, applied to the envelope
TRANSIENT_S = 20      # same as fc_phase_checks.py
DTYPE = np.float32    # np.float16 halves the size
N_JOBS = 10
MEASURES = ["env", "plv", "cos"]

IU = np.triu_indices(246, 1)


def bandpass_filter(x, low, high, fs, order=4, axis=0):
    nyq = fs / 2
    b, a = butter(order, [low / nyq, high / nyq], btype='band')
    return filtfilt(b, a, x, axis=axis)


def lowpass_filter(x, cutoff_freq, fs, order=4, axis=0):
    nyq = fs / 2
    b, a = butter(order, cutoff_freq / nyq, btype='low')
    return filtfilt(b, a, x, axis=axis)


def matrices(path):
    theta = loadmat(path)["theta"][int(TRANSIENT_S * FS):]
    x = bandpass_filter(np.sin(theta), BAND[0], BAND[1], FS)
    env = lowpass_filter(np.abs(hilbert(x, axis=0)), LOWPASS, FS)
    z = np.exp(1j * theta)
    C = z.conj().T @ z / len(z)
    return {"env": np.corrcoef(env.T)[IU], "plv": np.abs(C)[IU], "cos": C.real[IU]}


def unpack(v):
    M = np.zeros((246, 246))
    M[IU] = v
    M = M + M.T
    np.fill_diagonal(M, 1)
    return M


#%% compute and save
overlap = load_overlap()
files = sorted(f for f in os.listdir(LES_FOLDER)
               if f.endswith(FILE_END) and f.replace(FILE_END, "") in overlap)
jobs = [("healthy", HEALTHY_FILE)] + [(f.replace(FILE_END, ""), os.path.join(LES_FOLDER, f))
                                      for f in files]
outs = Parallel(n_jobs=N_JOBS, verbose=5)(delayed(matrices)(path) for _, path in jobs)

os.makedirs("output", exist_ok=True)
for m in MEASURES:
    path = f"output/fc_matrices_{m}.npz"
    np.savez_compressed(path, **{sub: out[m].astype(DTYPE) for (sub, _), out in zip(jobs, outs)})
    print(f"{path}: {len(jobs)} subjects, {os.path.getsize(path) / 1e6:.0f} MB")

#%% check: healthy node strength from the saved file vs fc_phase_checks.py
if os.path.exists("output/phasecheck_env.npz"):
    M = unpack(np.load("output/fc_matrices_env.npz")["healthy"])
    ns = (M.sum(1) - 1) / 245
    r = np.corrcoef(ns, np.load("output/phasecheck_env.npz")["healthy"])[0, 1]
    print(f"check: healthy envelope node strength vs phasecheck_env, r = {r:.4f}")