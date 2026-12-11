"""
predicting effectivenes from a given feature (FC NS in lesioend nodes in motor zone)

THE MODEL (ordinary linear regression)
    baseline model:  EFF = b0 + b1 * SEX + b2 * AGE + b3 * LESION_VOLUME + b4 * indicator
    full model:        EFF = [baseline] + b5 * feature
    indicator     = 1 if the lesion touches at least one motor-zone node, else 0

Important:
feature = mean FC node strength (5-15 Hz) over those lesioned motor-zone nodes (for a subcohort, nothing for the rest)
this can be changed using a whole zone the lesion or the mirror nodes with data_utils.load_df.

THE TEST
    1. Predict every patient with a model fitted on all the OTHER patients (leave one out).
    2. Score the predictions with R2 
    3. gain = R2 of the full model - R2 of the baseline model.
    4. Shuffle the feature among the patients who have it, recompute the gain, repeat many times.
       p = fraction of shuffles whose gain is at least as large as the real one.

"""
import numpy as np
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import LeaveOneOut

from data_utils import load_df

#SETTINGS
SCALE = "BARTHEL"             # "NIHSS" or "BARTHEL" or "DEAMB" or "C TRONC" or "PFEIFFER" or "FOIS"
FEATURE = "fc_ns_band5-15"  # file in input_data/ 
REGION = "intersection"     # "lesion", "intersection" (lesion AND zone), "zone", "mirror" or "contralesion"
ZONE = "SPF"                # the motor zone in the atlas (SPF = precentral gyrus + paracentral lobule)
# CLINICAL = ["AGE","SEX","LESION_VOLUME"]   # baseline variables in BOTH models 
CLINICAL = []
N_SHUFFLES = 200            # how many shuffles for the permutation p-value
minus_healthy = False ##take the difference with healthy? (makes no sense for wasserstein, jensen shannon and peak-diff

#%%STEP 1. The data: one row per patient (EFF, indicator, feature, clinical)
df = load_df(SCALE, FEATURE, REGION, ZONE, CLINICAL,minus_healthy=minus_healthy)
print(f"STEP 1: {SCALE}, {len(df)} patients, feature is {FEATURE} in region {REGION}:, {df['indicator'].sum()} of them have it")
# print(df.head())


#%%STEP 2. Fit once on everyone, just to see the equation (this is NOT the test)
COLUMNS_baseline = CLINICAL + ["indicator"]
COLUMNS_FULL = COLUMNS_baseline + ["feature"]                    # the feature is always the LAST column
regression = LinearRegression().fit(df[COLUMNS_FULL], df["EFF"])
terms = " ".join(f"{'+' if b >= 0 else '-'} {abs(b):.4f} * {name}" for b, name in zip(regression.coef_, COLUMNS_FULL))
print(f"\nSTEP 2: EFF = {regression.intercept_:.3f} {terms}")



#%% STEP 3. Out-of-sample R2: predict each patient from a model fitted on the others
#using leave one out!
def out_of_sample_r2(X, y, group=None):
    """Predict each patient with a model fitted on all the others (leave one out), then score all the
    predictions together with R2. If group (True/False per patient) is given, also return the R2 of that group."""
    predictions = np.zeros(len(y))
    for train, test in LeaveOneOut().split(X):
        model = LinearRegression().fit(X[train], y[train])          # learn from every other patient
        predictions[test] = model.predict(X[test])            # predict the one left out
    if group is None:
        return r2_score(y, predictions)
    return r2_score(y, predictions), r2_score(y[group], predictions[group])


y = df["EFF"].to_numpy()
X_baseline = df[COLUMNS_baseline].to_numpy()
X_full = df[COLUMNS_FULL].to_numpy()
group = df["indicator"].to_numpy() == 1                              # the patients who have the feature
r2_baseline, r2_baseline_group = out_of_sample_r2(X_baseline, y, group)
r2_full, r2_full_group = out_of_sample_r2(X_full, y, group)
gain = r2_full - r2_baseline
print(f"\nSTEP 3: out-of-sample R2   baseline {r2_baseline:+.3f},   full {r2_full:+.3f},   gain {gain:+.3f}")
print(f"        only the {group.sum()} who have it:   baseline {r2_baseline_group:+.3f},   "
      f"full {r2_full_group:+.3f},   gain {r2_full_group - r2_baseline_group:+.3f}")

#%% STEP 4. Shuffle the data to see if the feature carries the signal or it's pure chance


rng = np.random.default_rng(0)
indicator = df["indicator"].to_numpy() == 1
shuffled_gains = []
for k in range(N_SHUFFLES):
    X_shuffled = X_full.copy()
    X_shuffled[indicator, -1] = rng.permutation(X_full[indicator, -1])        # give each patient another patient's value
    shuffled_gains.append(out_of_sample_r2(X_shuffled, y) - r2_baseline)   # (only among those who have one)
    if (k + 1) % 50 == 0:
        print(f"        {k + 1} of {N_SHUFFLES} shuffles done")
shuffled_gains = np.array(shuffled_gains)
p = (1 + np.sum(shuffled_gains >= gain)) / (1 + N_SHUFFLES)
print(f"STEP 4: permutation p = {p:.3f}")


#plot the real gain against the gains that luck produces

plt.figure(1, figsize=(6, 4))
plt.clf()
ax = plt.subplot(1, 1, 1)
ax.hist(shuffled_gains, bins=30, color="0.75", label="gain with the feature shuffled (luck)")
ax.axvline(gain, color="tab:red", lw=2, label=f"real gain {gain:+.3f} (p = {p:.3f})")
ax.set_xlabel("gain in out-of-sample R2")
ax.set_ylabel("number of shuffles")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()


