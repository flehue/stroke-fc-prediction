"""
feature_correlations.py: the old and new features and their correlation with recovery. Nothing else.

THE FEATURES (per patient, from the FC matrices of MEASURE; node strength = a node's mean FC with the other 245
nodes, or with MINUS_HEALTHY = True its difference from the healthy simulation, i.e. how much the lesion changed
it; the new features are computed in new_feature(), explained step by step there)
    old                  mean node strength over the lesioned SPF nodes (lesion ∩ precentral + paracentral);
                         exists only for patients whose lesion touches SPF (the motor-hit subcohort)
    touched_i            1 if the lesion touches node i (overlap > 0), else 0
    motorness_i          how motor node i is, the same for every patient (MOTOR): the Neurosynth motor map
                         ("neurosynth"); a zone name such as "SPF" (1 in the zone, elsewhere the fraction of the
                         node's healthy-SC wiring that goes to the zone); a zone name with "_distance", such as
                         "SPF_distance" (1 in the zone, elsewhere exp(-d / median d), d = the length of the node's
                         shortest direct tract to a zone node in DELAY_PATH, 0 = no tract = infinitely far, so
                         motorness 0; units cancel out); or a zone name with "_binary", such as
                         "SPF_binary" (1 in the zone, 0 elsewhere)
    lesion_motor_FC      the feature: the FC of the lesion's motor tissue, node strength averaged over the touched
                         nodes, each counted as much as it is motor, sum(touched * motorness * strength) /
                         sum(touched * motorness). Undefined if no touched node is motor at all.
    lesion_motor_match   how much of the lesion is motor tissue: the average motorness of the touched nodes,
                         sum(touched * motorness) / sum(touched). lesion_motor_FC is an average, so it does not
                         carry how motor the lesion is; put "lesion_motor_match" in COVARIATES to account for it.
    Check: with MOTOR = "SPF_binary", lesion_motor_FC is exactly the old feature in the motor-hit subcohort
    (printed in STEP 1).

THE PLOTS (raw values; each legend gives the Pearson r and the Spearman rho with their p)
    Top row: the features from the FC matrices (MEASURE). Bottom row: exactly the same features computed from
    the SC node strengths of the lesioned connectomes (input_data/sc_ns.npz; minus healthy too if MINUS_HEALTHY),
    i.e. how much structural connectivity the lesion's motor tissue keeps: the structural counterpart.
    Points are coloured by whether the patient's lesion touches the zone in MOTOR (SPF for "SPF" or
    "SPF_binary"; with "neurosynth", which has no zone, by whether it touches SPF).
    Left: hit patients, whose lesion touches SPF (the group of the original result; with MOTOR = "SPF_binary"
          lesion_motor_FC is exactly the old feature here).
    Middle: non-hit patients, whose lesion does not touch SPF (does the feature say anything where the original
          one did not exist?). Empty with "SPF_binary": none of them has motor tissue in the lesion.
    Right: whole cohort.
    Patients whose lesion has no motor tissue at all have no lesion_motor_FC and are left out; N is in each title.
    Pearson r uses the raw values; Spearman rho does the same on ranks (the feature, the outcome and the
    covariates each replaced by their ranks), so a few extreme values cannot drag it. Both are always reported.
    With COVARIATES, both are partial correlations: the feature and the outcome are adjusted for the covariates
    (linear regression, within the sample of that panel), and p uses the degrees of freedom left after the
    covariates. The points are the raw values (adjusted for the covariates if any), in their own units.
    Figure 1 is effectiveness. Figure 2 is the analogous test without the denominator: the same features and
    patients, correlated with the discharge score ALT, with the admission score ING added to the covariates
    (the same partial r as for the change ALT - ING adjusted for ING).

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
SCALE = "NIHSS"           # "NIHSS" or "BARTHEL"
COVARIATES = ["SEX","AGE","LESION_VOLUME"]           # e.g. ["SEX", "AGE", "LESION_VOLUME", "ING", "lesion_motor_match"], or [] for none
MOTOR = "SPF_distance"      # how motor each node is: "neurosynth", a zone name such as "SPF" (graded by wiring),
                          # "SPF_distance" (graded by distance to SPF, from DELAY_PATH),
                          # or "SPF_binary" (1 in SPF, 0 elsewhere: lesion_motor_FC is then the old feature)
MEASURE = "env"           # which FC matrices: "env", "plv" or "cos"
MINUS_HEALTHY = False     # True: each node's strength minus its strength in the healthy simulation (the change)

# files
folder = "../input_data/"
MATRICES_PATH = f"{folder}fc_matrices_{MEASURE}.npz"   # from save_fc_matrices.py
NEUROSYNTH_PATH = f"{folder}m_neurosynth_motor.npy"     # from neurosynth_motor_map.py
SC_STRENGTH_PATH = f"{folder}sc_ns.npz"             # SC node strength of every lesioned connectome + "healthy"
HEALTHY_SC_PATH = f"{folder}ANTONIO_20regiones_DET_PROB.mat"
DELAY_PATH = HEALTHY_SC_PATH   # your 246 x 246 delay or tract-length matrix (.npy, or .mat with DELAY_KEY)
DELAY_KEY = "Dprob"                   # variable name inside the .mat (ignored for .npy)

#%% STEP 1. The features
names, zones = load_atlas()
spf = zones == "SPF"
if MOTOR == "neurosynth":
    motorness = np.load(NEUROSYNTH_PATH).astype(float)
elif MOTOR.endswith("_distance"):
    zone = zones == MOTOR.removesuffix("_distance")
    assert zone.any(), f"no nodes in zone {MOTOR.removesuffix('_distance')}"
    D = loadmat(DELAY_PATH)[DELAY_KEY] if DELAY_PATH.endswith(".mat") else np.load(DELAY_PATH)
    D = np.asarray(D, float)
    assert D.shape == (246, 246), f"the distance matrix must be 246 x 246, not {D.shape}"
    D = np.where(D > 0, D, np.inf)                                 # 0 = no tract found: infinitely far
    np.fill_diagonal(D, 0)
    distance = D[:, zone].min(axis=1)        # shortest direct tract to a zone node; 0 inside the zone, inf if none
    with_tract = ~zone & np.isfinite(distance)
    motorness = np.exp(-distance / 0.00411)    # decay length fitted on the healthy SC: log weight vs tract length (r = -0.63)
elif MOTOR.endswith("_binary"):
    zone = zones == MOTOR[:-len("_binary")]
    assert zone.any(), f"no nodes in zone {MOTOR[:-len('_binary')]}"
    motorness = zone.astype(float)
else:
    zone = zones == MOTOR
    C = loadmat(HEALTHY_SC_PATH)["Cprob"].astype(float)
    np.fill_diagonal(C, 0)
    total = C.sum(axis=1)
    motorness = np.divide(C[:, zone].sum(axis=1), total, out=np.zeros(len(C)), where=total > 0)
    motorness[zone] = 1


def new_feature(strength, overlap, motorness):
    """
    The new features for a group of patients.

    strength  : dict, patient -> 246 node strengths (each node's mean FC with the other 245 nodes)
    overlap   : dict, patient -> 246 overlaps (percent of the lesion that falls in each node)
    motorness : 246 values, how motor each node is (0 = not at all, 1 = the most motor)
    Returns a table, one row per patient, with lesion_motor_match and lesion_motor_FC.
    """
    rows = {}
    for patient, s in strength.items():
        # 1. touched: which nodes the lesion touches, 1 if any of the lesion falls in the node, else 0.
        touched = (np.nan_to_num(overlap[patient]) > 0).astype(float)

        # 2. How much each node counts as lesioned motor tissue: touched * motorness. Zero for nodes the lesion
        #    misses; for touched nodes, as much as they are motor.
        motor_tissue = touched * motorness

        # 3. lesion_motor_match, how much of the lesion is motor tissue: the average motorness of the touched
        #    nodes, sum(touched * motorness) / sum(touched). 0 if no touched node is motor at all, 1 if all of
        #    them are the most motor.
        lesion_motor_match = motor_tissue.sum() / touched.sum()

        # 4. lesion_motor_FC, the FC of the lesion's motor tissue: the average node strength of the touched
        #    nodes, each counted as much as it is motor, sum(touched * motorness * strength) /
        #    sum(touched * motorness). With motorness = 1 in SPF and 0 elsewhere this is exactly the old feature.
        #    Undefined if the lesion touches nothing motor.
        lesion_motor_FC = (motor_tissue * s).sum() / motor_tissue.sum() if motor_tissue.sum() > 0 else np.nan

        rows[patient] = {"lesion_motor_match": lesion_motor_match, "lesion_motor_FC": lesion_motor_FC}
    return pd.DataFrame.from_dict(rows, orient="index")


clin = load_clinical(SCALE)
overlap = load_overlap()
matrices = np.load(MATRICES_PATH)
sc_ns = dict(np.load(SC_STRENGTH_PATH))

# patients: an effectiveness, a lesion that touches at least one node, FC and SC, and the clinical covariates
clinical_covariates = [c for c in COVARIATES if c != "lesion_motor_match"]
patients = [p for p in overlap if p in clin.index and p in matrices.files and p in sc_ns
            and np.isfinite(clin.loc[p, "EFF"]) and np.nan_to_num(overlap[p]).sum() > 0]
df = clin.loc[patients, ["EFF", f"ING {SCALE}", f"ALT {SCALE}", "SEX", "AGE", "LESION_VOLUME"]]
df = df.rename(columns={f"ING {SCALE}": "ING", f"ALT {SCALE}": "ALT"})
assert all(c in df.columns for c in clinical_covariates), \
    f"covariates must be among {list(df.columns) + ['lesion_motor_match']}"
df = df.dropna(subset=["EFF", "ING", "ALT"] + clinical_covariates)

# node strength of every patient, from FC and from SC (minus healthy if MINUS_HEALTHY)
iu = np.triu_indices(246, 1)


def node_strength(v):
    """Each node's mean FC with the other 245 nodes, from a matrix saved as its upper triangle."""
    M = np.zeros((246, 246))
    M[iu] = v
    return (M + M.T).sum(axis=1) / 245


fc_healthy = node_strength(matrices["healthy"]) if MINUS_HEALTHY else 0
sc_healthy = sc_ns["healthy"].astype(float) if MINUS_HEALTHY else 0
strengths = {"FC": {p: node_strength(matrices[p]) - fc_healthy for p in df.index},
             "SC": {p: sc_ns[p].astype(float) - sc_healthy for p in df.index}}

# which patients' lesions touch SPF (the subcohort), and the zone in MOTOR (the colours; "neurosynth": SPF)
hit_nodes = {p: (np.nan_to_num(overlap[p]) > 0) & spf for p in df.index}
df["hit"] = [hit_nodes[p].any() for p in df.index]
colour_zone = "SPF" if MOTOR == "neurosynth" else MOTOR.removesuffix("_binary").removesuffix("_distance")
df["touches_zone"] = [((np.nan_to_num(overlap[p]) > 0) & (zones == colour_zone)).any() for p in df.index]


def features(strength):
    """The old feature (mean strength over the lesioned SPF nodes) and the new features, from one set of node
    strengths."""
    old = pd.DataFrame({"old": [strength[p][hit_nodes[p]].mean() if hit_nodes[p].any() else np.nan
                                for p in df.index]}, index=df.index)
    return old.join(new_feature(strength, overlap, motorness))


tables = {source: df.join(features(strength)) for source, strength in strengths.items()}

print(f"STEP 1: {SCALE}, {len(df)} patients, {df['hit'].sum()} with SPF nodes hit | motor {MOTOR} | measure {MEASURE}"
      + (" minus healthy" if MINUS_HEALTHY else ""))
for source, table in tables.items():
    both = table["hit"] & table["lesion_motor_FC"].notna()
    print(f"        {source}: lesion_motor_FC vs old feature in the subcohort: "
          f"r = {np.corrcoef(table.loc[both, 'lesion_motor_FC'], table.loc[both, 'old'])[0, 1]:.3f}, "
          f"largest difference = {np.abs(table.loc[both, 'lesion_motor_FC'] - table.loc[both, 'old']).max():.2g}")


#%% STEP 2. Correlations with the outcome
def adjusted(column, data, covariates, ranked=False):
    """The column after a linear regression on the covariates, plus its mean (stays in its own units).
    With ranked=True, the column and the covariates are replaced by their ranks first (for Spearman)."""
    y = data[column].to_numpy(float)
    covs = [data[c].to_numpy(float) for c in covariates]
    if ranked:
        y = stats.rankdata(y)
        covs = [stats.rankdata(c) for c in covs]
    if not covariates:
        return y
    X = np.column_stack([np.ones(len(data))] + covs)
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0] + y.mean()


def correlation(x, y, n_covariates):
    """Pearson correlation (Spearman when x and y are ranks), and its p with the degrees of freedom left after
    the covariates."""
    r = np.corrcoef(x, y)[0, 1]
    dof = len(x) - 2 - n_covariates
    p = 2 * stats.t.sf(abs(r) * np.sqrt(dof / (1 - r**2)), dof)
    return r, p


panels = ["hit patients", "non-hit patients", "whole cohort"]            # left, middle, right
column = "lesion_motor_FC"
figures = [(1, "EFF", COVARIATES),                                              # effectiveness
           (2, "ALT", COVARIATES + ([] if "ING" in COVARIATES else ["ING"]))]   # discharge, adjusted for ING

for number, outcome, covariates in figures:
    adjusted_for = f", adjusted for {', '.join(covariates)}" if covariates else ""
    plt.figure(number, figsize=(15, 8))
    plt.clf()
    for row, (source, table) in enumerate(tables.items()):          # top row FC, bottom row SC
        for k, sample in enumerate(panels):
            data = {"hit patients": table[table["hit"]], "non-hit patients": table[~table["hit"]],
                    "whole cohort": table}[sample]
            data = data.dropna(subset=[column])                    # lesion_motor_FC: undefined if no motor tissue
            label = f"{column} ({MOTOR}), {source}"
            ax = plt.subplot(2, 3, 3 * row + k + 1)
            if len(data) < 3:                                      # e.g. non-hit patients with "SPF_binary"
                ax.set_title(f"{source}: {column} ({MOTOR}), {sample}: no values", fontsize=9)
                ax.axis("off")
                continue
            x, y = adjusted(column, data, covariates), adjusted(outcome, data, covariates)
            r, p = correlation(x, y, len(covariates))
            rho, p_rho = correlation(adjusted(column, data, covariates, ranked=True),
                                     adjusted(outcome, data, covariates, ranked=True), len(covariates))
            print(f"STEP 2: {outcome}{adjusted_for} | {label}, {sample}: r = {r:+.2f} (p = {p:.4f}), "
                  f"rho = {rho:+.2f} (p = {p_rho:.4f}), N = {len(data)}")
            scatter_with_fit(ax, x, y,
                             line_label=f"Pearson r = {r:+.2f}, p = {p:.4f}\n"
                                        f"Spearman rho = {rho:+.2f}, p = {p_rho:.4f}",
                             highlight=data["touches_zone"], highlight_label=f"touches {colour_zone}",
                             other_label=f"does not touch {colour_zone}",
                             title=f"{source}: {column} ({MOTOR}), {sample}, N = {len(data)}",
                             xlabel=label + adjusted_for, ylabel=f"{outcome} {SCALE}" + adjusted_for)
    plt.tight_layout()
    plt.show()