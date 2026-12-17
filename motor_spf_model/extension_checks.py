"""
extension_checks.py: does the general feature carry information in the patients whose lesion does not touch SPF?

The original feature exists only for patients whose lesion touches SPF (the hit patients). The general feature
(lesion_motor_FC_rel, read with lesion_motor_match as a covariate; defined in feature_correlations.py) gives every
patient a value. With a graded MOTOR ("SPF" or "neurosynth"), a non-hit patient's value comes from how motor its
touched nodes are: how strongly they are wired to SPF, or how much they overlap the Neurosynth map.

The test: correlation of the general feature with the outcome in the non-hit patients only (covariates:
lesion_motor_match + COVARIATES). The hit patients and the whole cohort are printed for reference.
    positive  the feature extends the original one: its values in the non-hit patients carry information
    null      one definition for every patient that reduces to the original where the lesion reaches motor
              cortex, with the information concentrated there (not an extension). STEP 1 prints the smallest
              correlation the non-hit group can detect, so a null can be read against it.

With MOTOR = "SPF_binary" every non-hit patient gets 0: there is nothing to test, and the script stops.
Pearson r uses the raw values, Spearman rho the ranks (feature, outcome and covariates), as in
feature_correlations.py; both are reported. The figure (hit and non-hit patients side by side) is saved to
output/extension_check_<SCALE>_<OUTCOME>.png.
Run from the repo folder.
"""
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy import stats
from scipy.io import loadmat

from data_utils import load_atlas, load_clinical, load_overlap,scatter_with_fit
# from plot_utils import 

#SETTINGS
SCALE = "BARTHEL"           # "NIHSS" or "BARTHEL"
OUTCOME = "EFF"           # "EFF", or "ALT" (discharge score, with the admission score ING added to the covariates)
COVARIATES = []           # clinical covariates on top of lesion_motor_match, e.g. ["AGE", "SEX"], or []
MOTOR = "SPF"             # "SPF" (1 in SPF, elsewhere graded by healthy-SC wiring to SPF) or "neurosynth"
MEASURE = "env"           # which FC matrices: "env", "plv" or "cos"
MINUS_HEALTHY = False     # True: each node's strength minus its strength in the healthy simulation

# files
MATRICES_PATH = f"output/fc_matrices_{MEASURE}.npz"   # from save_fc_matrices.py
NEUROSYNTH_PATH = "output/m_neurosynth_motor.npy"     # from neurosynth_motor_map.py
HEALTHY_SC_PATH = "input_data/ANTONIO_20regiones_DET_PROB.mat"

#%% STEP 1. Features and groups
assert not MOTOR.endswith("_binary"), "with a binary zone every non-hit patient gets 0: nothing to test"
names, zones = load_atlas()
spf = zones == "SPF"
if MOTOR == "neurosynth":
    motorness = np.load(NEUROSYNTH_PATH).astype(float)
else:
    zone = zones == MOTOR
    C = loadmat(HEALTHY_SC_PATH)["Cprob"].astype(float)
    np.fill_diagonal(C, 0)
    total = C.sum(axis=1)
    motorness = np.divide(C[:, zone].sum(axis=1), total, out=np.zeros(len(C)), where=total > 0)
    motorness[zone] = 1


def new_feature(strength, overlap, motorness):
    """lesion_motor_match, lesion_motor_FC and lesion_motor_FC_rel for a group of patients (the same computation
    as feature_correlations.py, explained step by step there)."""
    rows = {}
    for patient, s in strength.items():
        touched = (np.nan_to_num(overlap[patient]) > 0).astype(float)
        motor_tissue = touched * motorness
        rows[patient] = {"lesion_motor_match": motor_tissue.sum() / touched.sum(),
                         "lesion_motor_FC": (motor_tissue * s).sum() / motor_tissue.sum()
                         if motor_tissue.sum() > 0 else np.nan}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out["lesion_motor_FC_rel"] = (out["lesion_motor_match"]
                                  * (out["lesion_motor_FC"] - out["lesion_motor_FC"].mean())).fillna(0)
    return out


def node_strength(v):
    """Each node's mean FC with the other 245 nodes, from a matrix saved as its upper triangle."""
    M = np.zeros((246, 246))
    M[np.triu_indices(246, 1)] = v
    return (M + M.T).sum(axis=1) / 245


clin = load_clinical(SCALE)
overlap = load_overlap()
matrices = np.load(MATRICES_PATH)
patients = [p for p in overlap if p in clin.index and p in matrices.files
            and np.isfinite(clin.loc[p, "EFF"]) and np.nan_to_num(overlap[p]).sum() > 0]
df = clin.loc[patients, ["EFF", f"ING {SCALE}", f"ALT {SCALE}", "SEX", "AGE", "LESION_VOLUME"]]
df = df.rename(columns={f"ING {SCALE}": "ING", f"ALT {SCALE}": "ALT"})
assert all(c in df.columns for c in COVARIATES), f"covariates must be among {list(df.columns)}"
df = df.dropna(subset=["EFF", "ING", "ALT"] + COVARIATES)

healthy = node_strength(matrices["healthy"]) if MINUS_HEALTHY else 0
strength = {p: node_strength(matrices[p]) - healthy for p in df.index}
df = df.join(new_feature(strength, overlap, motorness))

df["hit"] = [((np.nan_to_num(overlap[p]) > 0) & spf).any() for p in df.index]
covariates = ["lesion_motor_match"] + COVARIATES + (["ING"] if OUTCOME == "ALT" and "ING" not in COVARIATES else [])
groups = {"non-hit": df[~df["hit"]], "hit": df[df["hit"]], "whole cohort": df}

n_free = len(groups["non-hit"]) - 3 - len(covariates)
smallest = np.tanh((stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) / np.sqrt(n_free))
print(f"STEP 1: {SCALE} {OUTCOME}, {len(df)} patients: {df['hit'].sum()} hit SPF, {(~df['hit']).sum()} do not | "
      f"motor {MOTOR}, measure {MEASURE}" + (" minus healthy" if MINUS_HEALTHY else ""))
print(f"        non-hit group: smallest correlation it can detect (80% power, p < 0.05): {smallest:.2f}")


#%% STEP 2. Correlation with the outcome: non-hit patients (the test), hit and whole cohort for reference
def adjusted(column, data, covariates, ranked=False):
    """The column after a linear regression on the covariates, plus its mean (stays in its own units).
    With ranked=True, the column and the covariates are replaced by their ranks first (for Spearman)."""
    y = data[column].to_numpy(float)
    covs = [data[c].to_numpy(float) for c in covariates]
    if ranked:
        y = stats.rankdata(y)
        covs = [stats.rankdata(c) for c in covs]
    X = np.column_stack([np.ones(len(data))] + covs)
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0] + y.mean()


def correlation(x, y, n_covariates):
    """Pearson correlation (Spearman when x and y are ranks), and its p with the degrees of freedom left after
    the covariates."""
    r = np.corrcoef(x, y)[0, 1]
    dof = len(x) - 2 - n_covariates
    return r, 2 * stats.t.sf(abs(r) * np.sqrt(dof / (1 - r**2)), dof)


FEATURE = "lesion_motor_FC_rel"
rows = {}
for group, data in groups.items():
    r, p = correlation(adjusted(FEATURE, data, covariates), adjusted(OUTCOME, data, covariates), len(covariates))
    rho, p_rho = correlation(adjusted(FEATURE, data, covariates, ranked=True),
                             adjusted(OUTCOME, data, covariates, ranked=True), len(covariates))
    rows[group] = {"N": len(data), "r": r, "p": p, "rho": rho, "p (rho)": p_rho}
table = pd.DataFrame.from_dict(rows, orient="index")
print(f"\nSTEP 2: {FEATURE} with {OUTCOME} {SCALE}, adjusted for {', '.join(covariates)}")
print(table.round(4).to_string())

#%% Figure: hit patients and non-hit patients, side by side
adjusted_for = f", adjusted for {', '.join(covariates)}"
titles = {"hit": "Hit patients (lesion touches SPF)", "non-hit": "Non-hit patients (lesion does not touch SPF)"}
plt.figure(1, figsize=(12, 5))
plt.clf()
for k, group in enumerate(titles):
    data, result = groups[group], rows[group]
    ax = plt.subplot(1, 2, k + 1)
    scatter_with_fit(ax, adjusted(FEATURE, data, covariates), adjusted(OUTCOME, data, covariates),
                     line_label=f"Pearson r = {result['r']:+.2f}, p = {result['p']:.4f}\n"
                                f"Spearman rho = {result['rho']:+.2f}, p = {result['p (rho)']:.4f}",
                     title=f"{titles[group]}, N = {len(data)}",
                     xlabel=f"{FEATURE} ({MOTOR}){adjusted_for}", ylabel=f"{OUTCOME} {SCALE}{adjusted_for}")
plt.tight_layout()
plt.savefig(f"output/extension_check_{SCALE}_{OUTCOME}.png", dpi=200)
plt.show()