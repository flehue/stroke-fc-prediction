"""
entropy_by_side.py: the scatter behind the SIDE x entropy interactions of ridge_interactions.py and
lasso_interactions.py. Each feature in PLOT against the outcome, left and right lesions in different colours, one
line each. If the interaction is real, the two lines have clearly different slopes.

Patients, outcome, SIDE and features exactly as in ridge_interactions.py (all six features are loaded, so the
patients are the same).
Each side separately: the feature and the outcome adjusted for BASELINE (CLINICAL, + the admission score ING when
OUTCOME = "ALT") by linear regression within that side (a partial correlation); the points stay in their own units.
Pearson r on the values, Spearman rho on the ranks (feature, outcome and covariates replaced by their ranks), p with
the degrees of freedom left after the covariates. In-sample correlations within each side: a picture of the
interaction, not a new test.
"""
from sys import path; path.append("../")
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy import stats

from data_utils import load_atlas, load_clinical, load_df_several, load_overlap

#SETTINGS
SCALE = "NIHSS"               # "NIHSS" or "BARTHEL"
OUTCOME = "ALT"               # "EFF", or "ALT" (discharge score, adjusted for the admission score ING)
CLINICAL = ["SEX", "AGE", "LESION_VOLUME"]   # covariates, as in ridge_interactions.py
PLOT = ["entropy_lesion", "entropy_mirror"]  # the features to plot, one panel each

FEATURES = [                # as in ridge_interactions.py: (column name, file in input_data/, region, subtract healthy)
    # ("FC_lesion", "fc_ns_band5-15", "lesion", False),
    # ("FC_mirror", "fc_ns_band5-15", "mirror", False),
    ("entropy_lesion", "entropy_allsubs", "lesion", True),
    ("entropy_mirror", "entropy_allsubs", "mirror", True)]#,
    # ("wasserstein_lesion", "wasserstein_allsubs", "lesion", False),
    # ("wasserstein_mirror", "wasserstein_allsubs", "mirror", False)]

#%% STEP 1. The data, as in ridge_interactions.py
df = load_df_several(SCALE, FEATURES, clinical=CLINICAL)
clin = load_clinical(SCALE)
df["ALT"] = clin.loc[df.index, f"ALT {SCALE}"]                 # discharge score
df["ING"] = clin.loc[df.index, f"ING {SCALE}"]                 # admission score
BASELINE = list(CLINICAL) + (["ING"] if OUTCOME == "ALT" else [])
df = df.dropna(subset=[OUTCOME] + BASELINE)

names, zones = load_atlas()
right = np.array([str(name).endswith("_R") for name in names])
overlap = load_overlap()
share_right = np.array([np.nan_to_num(overlap[p])[right].sum() / np.nan_to_num(overlap[p]).sum() for p in df.index])
df["SIDE"] = np.where(share_right > 0.5, "right", "left")       # the hemisphere holding most of the lesion


#%% STEP 2. Partial correlations within each side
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


adjusted_for = f", adjusted for {', '.join(BASELINE)}"
rows = {}
plt.figure(1, figsize=(6 * len(PLOT), 5.5))
plt.clf()
for k, feature in enumerate(PLOT):
    ax = plt.subplot(1, len(PLOT), k + 1)
    for side, colour in [("left", "tab:orange"), ("right", "tab:blue")]:
        data = df[df["SIDE"] == side]
        x, y = adjusted(feature, data, BASELINE), adjusted(OUTCOME, data, BASELINE)
        r, p = correlation(x, y, len(BASELINE))
        rho, p_rho = correlation(adjusted(feature, data, BASELINE, ranked=True),
                                 adjusted(OUTCOME, data, BASELINE, ranked=True), len(BASELINE))
        rows[(feature, side)] = {"N": len(data), "r": r, "p": p, "rho": rho, "p (rho)": p_rho}
        slope, intercept = np.polyfit(x, y, 1)
        line_x = np.array([x.min(), x.max()])
        ax.scatter(x, y, s=18, color=colour, alpha=0.6, edgecolor="none")
        ax.plot(line_x, intercept + slope * line_x, color=colour, lw=2,
                label=f"{side} lesions, N = {len(data)}: r = {r:+.2f}, p = {p:.4f}\n"
                      f"    Spearman rho = {rho:+.2f}, p = {p_rho:.4f}")
    ax.set_xlabel(feature + adjusted_for, fontsize=9)
    ax.set_ylabel(f"{OUTCOME} {SCALE}" + adjusted_for, fontsize=9)
    ax.set_title(f"{feature} vs {OUTCOME} {SCALE}, by lesion side", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()

print(f"{SCALE} {OUTCOME}, partial correlations within each side{adjusted_for}")
table = pd.DataFrame(rows).T
table["N"] = table["N"].astype(int)
print(table.round(4).to_string())
