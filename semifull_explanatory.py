"""
semifull_explanatory.py: do FC node strength, spectral entropy and Wasserstein distance, averaged over the lesion
and over its mirror, go with recovery (effectiveness)? And does any of them on its own, beyond all the others?

THE MODEL (ordinary linear regression, fitted once on all patients)
    baseline model:  EFF = b0 [+ b * SEX + b * AGE + b * LESION_VOLUME, if CLINICAL is not empty]
    full model:      EFF = [baseline] + one b per feature * feature
    features (FEATURES below), each the mean over the patient's nodes in that region:
        FC_lesion, FC_mirror                     FC node strength (5-15 Hz)
        entropy_lesion, entropy_mirror           spectral entropy, patient minus healthy
        wasserstein_lesion, wasserstein_mirror   Wasserstein distance from the healthy spectrum
    mirror = the homologous nodes of the lesioned ones, in the hemisphere opposite the lesion.
    How the table is built: data_utils.load_df_several.

THE TESTS
    A. All features together: in-sample R2 of the full model - R2 of the baseline, with its F-test p and a
       permutation p (each patient gets another patient's whole set of features, N_SHUFFLES times).
    B. Each feature beyond all the others: its b, partial r (from its t) and a permutation p (shuffle only that
       feature, refit, compare |t| with the real one). Corrected p: Holm over the features.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib import pyplot as plt
from statsmodels.stats.multitest import multipletests

from data_utils import load_df_several

#SETTINGS
SCALE = "NIHSS"             # "NIHSS" or "BARTHEL"
CLINICAL = []               # e.g. ["SEX", "AGE", "LESION_VOLUME"] for the adjusted version
# FEATURES = [                # (column name, file in input_data/, region, subtract healthy)
#     ("FC_lesion", "fc_ns_band5-15", "lesion", False),
#     ("FC_mirror", "fc_ns_band5-15", "mirror", False),
#     ("entropy_lesion", "entropy_allsubs", "lesion", True),
#     ("entropy_mirror", "entropy_allsubs", "mirror", True),
#     ("wasserstein_lesion", "wasserstein_allsubs", "lesion", False),
#     ("wasserstein_mirror", "wasserstein_allsubs", "mirror", False)]

FEATURES = [("env_lesion",     "fc_ns_band5-15",     "lesion", True),
            ("plv_lesion",     "phasecheck_plv",     "lesion", True),
            ("in_band_lesion", "phasecheck_in_band", "lesion", True),
            ("env_mirror",     "fc_ns_band5-15",     "mirror", True),
            ("plv_mirror",     "phasecheck_plv",     "mirror", True),
            ("in_band_mirror", "phasecheck_in_band", "mirror", True)]
N_SHUFFLES = 2000           # how many shuffles for each permutation p-value

#%% STEP 1. The data: one row per patient (EFF, clinical, one column per feature)
df = load_df_several(SCALE, FEATURES, clinical=CLINICAL)
FEATURE_NAMES = [name for name, _, _, _ in FEATURES]
print(f"STEP 1: {SCALE}, {len(df)} patients with every feature")


def formula(terms):
    return "EFF ~ " + " + ".join(terms) if terms else "EFF ~ 1"


#%% STEP 2. Fit on all patients
baseline = smf.ols(formula(CLINICAL), data=df).fit()
full = smf.ols(formula(CLINICAL + FEATURE_NAMES), data=df).fit()
table = pd.DataFrame({"b": full.params, "CI low": full.conf_int()[0], "CI high": full.conf_int()[1],
                      "p": full.pvalues}).round(4)
print(f"\nSTEP 2: {formula(CLINICAL + FEATURE_NAMES)}")
print(table)
r2_gain = full.rsquared - baseline.rsquared
f_value, p_f, _ = full.compare_f_test(baseline)

#%% STEP 3. Permutations
rng = np.random.default_rng(0)

# A. all features together: patients swap their whole set of features
null_gain = []
for k in range(N_SHUFFLES):
    shuffled = df.copy()
    shuffled[FEATURE_NAMES] = df[FEATURE_NAMES].to_numpy()[rng.permutation(len(df))]
    null_gain.append(smf.ols(formula(CLINICAL + FEATURE_NAMES), data=shuffled).fit().rsquared - baseline.rsquared)
null_gain = np.array(null_gain)
p_all = (1 + np.sum(null_gain >= r2_gain)) / (1 + N_SHUFFLES)
print(f"\nSTEP 3A: all features together: in-sample R2 gain = {r2_gain:+.3f}, F-test p = {p_f:.4f}, "
      f"permutation p = {p_all:.4f}")

# B. each feature beyond all the others: only that feature is swapped between patients
partial_r, p_perm = {}, {}
for name in FEATURE_NAMES:
    t_real = full.tvalues[name]
    partial_r[name] = t_real / np.sqrt(t_real**2 + full.df_resid)
    null = []
    for k in range(N_SHUFFLES):
        shuffled = df.copy()
        shuffled[name] = rng.permutation(df[name].to_numpy())
        null.append(smf.ols(formula(CLINICAL + FEATURE_NAMES), data=shuffled).fit().tvalues[name])
    p_perm[name] = (1 + np.sum(np.abs(null) >= abs(t_real))) / (1 + N_SHUFFLES)
p_corrected = dict(zip(FEATURE_NAMES, multipletests([p_perm[name] for name in FEATURE_NAMES], method="holm")[1]))
print("STEP 3B: each feature beyond all the others")
for name in FEATURE_NAMES:
    print(f"        {name:20s} partial r = {partial_r[name]:+.2f}   permutation p = {p_perm[name]:.4f}   "
          f"corrected p = {p_corrected[name]:.4f}")

#%% STEP 4. Coefficients per 2 SD (Gelman 2008), so a low-to-high change compares with a 0 -> 1 switch (SEX)
names = CLINICAL + FEATURE_NAMES
factor = np.array([1 if name == "SEX" else 2 * df[name].std() for name in names])
b = full.params[names].to_numpy() * factor
ci = full.conf_int().loc[names].to_numpy() * factor[:, None]

plt.figure(1, figsize=(7, 4))
plt.clf()
ax = plt.subplot(1, 1, 1)
ax.errorbar(b, range(len(names)), xerr=[b - ci[:, 0], ci[:, 1] - b], fmt="o", color="k", capsize=3)
ax.axvline(0, color="0.6", lw=0.8)
for i, name in enumerate(names):
    if name in p_corrected:
        ax.text(ci[i, 1], i, f"  corrected p = {p_corrected[name]:.3f}", va="center", fontsize=8)
ax.set_yticks(range(len(names)), names)
ax.invert_yaxis()
ax.set_xlabel(f"change in EFF {SCALE} per 2 SD")
ax.set_title(f"all features together: R2 gain = {r2_gain:+.3f}, permutation p = {p_all:.4f}", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()
