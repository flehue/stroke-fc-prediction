"""
do FC node strength, spectral entropy and Wasserstein distance, averaged over the lesion
and over its mirror, help predict effectiveness beyond the baseline? And does any of them add something on its own?

THE MODEL (ridge regression: every column standardized and penalized, the penalty chosen on the training patients)
    baseline model:  EFF = b0 + b1 * SEX + b2 * AGE + b3 * LESION_VOLUME
    full model:      EFF = [baseline] + one b per feature * feature
    With OUTCOME = "ALT" the outcome is the discharge score ALT and the admission score ING joins the baseline,
    so it is in both models: ALT = b0 + b1 * SEX + b2 * AGE + b3 * LESION_VOLUME + b4 * ING (+ features).
    ING is penalized like the other baseline variables.
    features (FEATURES below), each the mean over the patient's nodes in that region:
        FC_lesion, FC_mirror                     FC node strength (5-15 Hz)
        entropy_lesion, entropy_mirror           spectral entropy, patient minus healthy
        wasserstein_lesion, wasserstein_mirror   Wasserstein distance from the healthy spectrum
    mirror = the homologous nodes of the lesioned ones, in the hemisphere opposite the lesion.
    How the table is built: data_utils.load_df_several.

STEP 1b, before any model: the collinearity check, every pair of variables of the full model (figure 2:
    scatters below the diagonal, Pearson r and Spearman rho above, red when |r| or |rho| >= 0.7).

THE TESTS
    Out-of-sample R2: predict every patient with a model fitted on all the OTHER patients (leave one out).
    A. All features together: gain = R2 of the full model - R2 of the baseline model.
       p: give each patient another patient's whole set of features (shuffle), recompute, N_SHUFFLES times.
    B. Each feature beyond all the others: unique gain = R2 of the full model - R2 of the full model without it.
       p: shuffle only that feature, recompute, N_SHUFFLES times. Corrected p: Holm over the features.
    A gain of 0 or less is not shuffled (it is not a finding): its p is set to 1.
"""
import numpy as np
from matplotlib import pyplot as plt
from scipy import stats
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

from data_utils import load_clinical, load_df_several

#SETTINGS
SCALE = "BARTHEL"             # "NIHSS" or "BARTHEL"
OUTCOME = "EFF"               # "EFF" (effectiveness), or "ALT" (discharge score; the admission score ING joins the
                              # baseline, so it enters both models)
CLINICAL = ["SEX", "AGE", "LESION_VOLUME"]   # baseline variables in BOTH models ([] = none)
# CLINICAL = []

FEATURES = [                # (column name, file in input_data/, region, subtract healthy)
    ("FC_lesion", "fc_ns_band5-15", "lesion", False),
    ("FC_mirror", "fc_ns_band5-15", "mirror", False),
    ("entropy_lesion", "entropy_allsubs", "lesion", True),
    ("entropy_mirror", "entropy_allsubs", "mirror", True),
    ("wasserstein_lesion", "wasserstein_allsubs", "lesion", False),
    ("wasserstein_mirror", "wasserstein_allsubs", "mirror", False)]
ALPHAS = np.logspace(-2, 4, 40)   # penalties ridge chooses from (small = almost ordinary regression)
N_SHUFFLES = 200            # how many shuffles for each permutation p-value

#%% STEP 1. The data: one row per patient (EFF, clinical, one column per feature)
df = load_df_several(SCALE, FEATURES, clinical=CLINICAL)
clin = load_clinical(SCALE)
df["ALT"] = clin.loc[df.index, f"ALT {SCALE}"]                 # discharge score
df["ING"] = clin.loc[df.index, f"ING {SCALE}"]                 # admission score
BASELINE_EXTRA = ["ING"] if OUTCOME == "ALT" else []
df = df.dropna(subset=[OUTCOME] + BASELINE_EXTRA)
FEATURE_NAMES = [name for name, _, _, _ in FEATURES]
print(f"STEP 1: {SCALE} {OUTCOME}, {len(df)} patients with every feature")
# print(df.head())


#%% STEP 2. Fit once on everyone, just to see the equation (this is NOT the test)
def make_model(n_columns):
    """Standardize every column (so the penalty treats them the same), then ridge regression with the penalty
    chosen among ALPHAS by leave-one-out on the patients it is fitted on.
    With no columns at all (CLINICAL = []), the baseline just predicts the average of the training patients."""
    if n_columns == 0:
        return DummyRegressor(strategy="mean")
    return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))


COLUMNS_BASELINE = list(CLINICAL) + BASELINE_EXTRA
COLUMNS_FULL = COLUMNS_BASELINE + FEATURE_NAMES
ridge = make_model(len(COLUMNS_FULL)).fit(df[COLUMNS_FULL], df[OUTCOME])[-1]
terms = " ".join(f"{'+' if b >= 0 else '-'} {abs(b):.4f} * {name}" for b, name in zip(ridge.coef_, COLUMNS_FULL))
print(f"\nSTEP 2: {OUTCOME} = {ridge.intercept_:.3f} {terms}")
print(f"        (b per SD; penalty alpha = {ridge.alpha_:.3g}, at the top of the grid ridge predicts almost the average)")


#%% STEP 3. Out-of-sample R2: predict each patient from a model fitted on the others
def out_of_sample_r2(X, y):
    """Predict each patient with a model fitted on all the others (leave one out), then score all the
    predictions together with R2."""
    predictions = np.zeros(len(y))
    for train, test in LeaveOneOut().split(X):
        model = make_model(X.shape[1]).fit(X[train], y[train])    # learn from every other patient
        predictions[test] = model.predict(X[test])                # predict the one left out
    return r2_score(y, predictions)


y = df[OUTCOME].to_numpy()
X_baseline = df[COLUMNS_BASELINE].to_numpy(float)
X_full = df[COLUMNS_FULL].to_numpy(float)
r2_baseline = out_of_sample_r2(X_baseline, y)
r2_full = out_of_sample_r2(X_full, y)
gain = r2_full - r2_baseline
print(f"\nSTEP 3A: all features together   baseline {r2_baseline:+.3f},   full {r2_full:+.3f},   gain {gain:+.3f}")
r2_without, unique_gain = {}, {}
for name in FEATURE_NAMES:
    keep = [column for column in COLUMNS_FULL if column != name]
    r2_without[name] = out_of_sample_r2(df[keep].to_numpy(float), y)
    unique_gain[name] = r2_full - r2_without[name]
    print(f"STEP 3B: {name:20s} unique gain {unique_gain[name]:+.3f}   (full without it {r2_without[name]:+.3f})")

halt
#%% STEP 4. Shuffle the data to see if the features carry the signal or it's pure chance

rng = np.random.default_rng(0)
feature_columns = [COLUMNS_FULL.index(name) for name in FEATURE_NAMES]

# A. all features together: patients swap their whole set of features
shuffled_gains = []
if gain > 0:
    for k in range(N_SHUFFLES):
        X_shuffled = X_full.copy()
        X_shuffled[:, feature_columns] = X_full[rng.permutation(len(y))][:, feature_columns]
        shuffled_gains.append(out_of_sample_r2(X_shuffled, y) - r2_baseline)
        if (k + 1) % 50 == 0:
            print(f"        all features: {k + 1} of {N_SHUFFLES} shuffles done")
shuffled_gains = np.array(shuffled_gains)
p_all = (1 + np.sum(shuffled_gains >= gain)) / (1 + N_SHUFFLES) if gain > 0 else 1.0
print(f"STEP 4A: all features together   gain {gain:+.3f}   permutation p = {p_all:.3f}")
print("cuidado que se demora harto")


# B. each feature beyond all the others: only that feature is swapped between patients
p_each = {}
for name in FEATURE_NAMES:
    if unique_gain[name] <= 0:
        p_each[name] = 1.0
        continue
    j = COLUMNS_FULL.index(name)
    null = []
    for k in range(N_SHUFFLES):
        X_shuffled = X_full.copy()
        X_shuffled[:, j] = rng.permutation(X_full[:, j])
        null.append(out_of_sample_r2(X_shuffled, y) - r2_without[name])
    p_each[name] = (1 + np.sum(np.array(null) >= unique_gain[name])) / (1 + N_SHUFFLES)
    print(f"        {name}: {N_SHUFFLES} shuffles done")


p_corrected = dict(zip(FEATURE_NAMES, multipletests([p_each[name] for name in FEATURE_NAMES], method="holm")[1]))
print("STEP 4B: each feature beyond all the others")
for name in FEATURE_NAMES:
    print(f"        {name:20s} unique gain {unique_gain[name]:+.3f}   p = {p_each[name]:.3f}   "
          f"corrected p = {p_corrected[name]:.3f}")

#plot the real gains against the gains that luck produces
plt.figure(1, figsize=(11, 4))
plt.clf()
ax = plt.subplot(1, 2, 1)
if len(shuffled_gains):
    ax.hist(shuffled_gains, bins=30, color="0.75", label="gain with features shuffled (luck)")
else:
    ax.text(0.5, 0.5, "no gain: not shuffled", transform=ax.transAxes, ha="center", color="0.4")
ax.axvline(gain, color="tab:red", lw=2, label=f"real gain {gain:+.3f} (p = {p_all:.3f})")
ax.set_xlabel("gain in out-of-sample R2, all features together")
ax.set_ylabel("number of shuffles")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
ax = plt.subplot(1, 2, 2)
heights = [unique_gain[name] for name in FEATURE_NAMES]
ax.barh(range(len(FEATURE_NAMES)), heights, color="0.55", height=0.6)
ax.axvline(0, color="black", lw=0.8)
for i, name in enumerate(FEATURE_NAMES):
    ax.text(max(heights[i], 0) + 0.002, i, f"corrected p = {p_corrected[name]:.3f}", va="center", fontsize=8)
ax.set_yticks(range(len(FEATURE_NAMES)))
ax.set_yticklabels(FEATURE_NAMES)
ax.invert_yaxis()
ax.set_xlabel("unique gain in out-of-sample R2 (beyond all the others)")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()
