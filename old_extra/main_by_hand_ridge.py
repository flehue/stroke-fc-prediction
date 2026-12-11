"""
main_by_hand_ridge.py: the same as main_by_hand.py, but with ridge regression instead of ordinary regression.
The ONLY differences are make_model() and the printout of step 6. Everything else is identical.

THE QUESTION
    Does knowing a patient's FC node strength at their lesioned motor-zone nodes help predict how much they
    recover (effectiveness), for patients the model has never seen?

THE MODEL (ridge regression: every column standardized and penalized, the penalty chosen on the training
patients only)
    full model:        EFF = b0 + b1 * has + b2 * SEX + b3 * AGE + b4 * LESION_VOLUME + b5 * FC
    comparison model:  EFF = b0 + b1 * has + b2 * SEX + b3 * AGE + b4 * LESION_VOLUME
    has = 1 if the lesion touches at least one motor-zone node, else 0
    FC               = mean FC node strength over those lesioned motor-zone nodes (0 if there are none)
    A missing SEX, AGE or LESION_VOLUME is filled with the median of the patients the model is fitted on
    (inside cross-validation: the training patients only).

THE TEST
    1. Predict every patient with a model fitted on the OTHER patients (10-fold cross-validation).
    2. Score the predictions with R2 (1 = perfect, 0 = no better than guessing the average, < 0 = worse).
    3. Do it 20 times with different random splits and average.
    4. gain = R2 of the full model - R2 of the comparison model.
    5. Shuffle FC among the patients who have it, recompute the gain, repeat 200 times.
       p = fraction of shuffles whose gain is at least as large as the real one.

Run it with Spyder (F5). Every step prints what it did.
"""
import os
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

# ════════════════════════════════════════════════════════════════════════════
# SETTINGS: the only things you should need to change
# ════════════════════════════════════════════════════════════════════════════
BASE_DIR = os.environ.get("STROKE_BASE_DIR",
                          r"C:\Users\flehu\OneDrive\Escritorio\postdocs\wael_post\fernando_stroke\data")
SCALE = "NIHSS"             # "NIHSS" or "BARTHEL"
MOTOR_ZONE = "SPF"          # the motor zone in the atlas (precentral gyrus + paracentral lobule)
REGION = "intersection"     # nodes for FC: "lesion", "contralesion" or "intersection" (lesion AND motor zone)
CLINICAL = ["SEX", "AGE", "LESION_VOLUME"]   # baseline variables in BOTH models ([] = none)
FC_BAND = 1                 # in the FC file: 0 = 0.5-45 Hz, 1 = 5-15 Hz, 2 = 15-45 Hz
N_REPEATS = 20              # how many times the 10-fold split is repeated
N_SHUFFLES = 200            # how many shuffles for the p-value
ALPHAS = np.logspace(-2, 4, 40)   # penalties ridge chooses from (small = almost ordinary regression)
SEED = 3                    # makes the random splits the same every time you run it

# ════════════════════════════════════════════════════════════════════════════
# STEP 1. Clinical data: one row per patient
# ════════════════════════════════════════════════════════════════════════════
clin = pd.read_csv(os.path.join(BASE_DIR, "processed/normalized_scales_antonio_rehab.csv")).set_index("BIDS")
twice = clin.index[clin.index.duplicated()].unique()
if len(twice):                               # a patient with two rows: we can't tell which one is right
    print(f"STEP 1: {', '.join(twice)} appear twice in the clinical file and are left out")
    clin = clin[~clin.index.isin(twice)]
if "SEX" in clin and not pd.api.types.is_numeric_dtype(clin["SEX"]):
    clin["SEX"] = clin["SEX"].map({"M": 0, "F": 1})             # men 0, women 1 (anything else becomes missing)
admission = clin[f"ING {SCALE}"]             # score at admission (0 to 1, higher = better)
discharge = clin[f"ALT {SCALE}"]             # score at discharge
# effectiveness = how much of what could be recovered was recovered
clin["EFF"] = (discharge - admission) / (1 - admission)
clin.loc[admission >= 1, "EFF"] = np.nan     # a patient already at the top has nothing left to recover
if SCALE == "NIHSS":
    clin.loc[clin.index == "sub-074", "EFF"] = np.nan   # implausible discharge NIHSS
print(f"STEP 1: {len(clin)} rows in the clinical file, {clin['EFF'].notna().sum()} with effectiveness")

# ════════════════════════════════════════════════════════════════════════════
# STEP 2. Atlas: the name of each of the 246 nodes and which nodes are motor
# ════════════════════════════════════════════════════════════════════════════
lut = pd.read_csv(os.path.join(BASE_DIR, "atlas/BN_Atlas_246_LUT.txt"), sep=r"\s+", header=None)
node_names = lut[1].to_numpy()[1:].astype(str)                    # first row is a header line
zones = pd.read_csv(os.path.join(BASE_DIR, "atlas/BN_Atlas_246_LUT_with_size.csv"))["Region_alter"].to_numpy()
is_motor = zones == MOTOR_ZONE                                    # True for the motor-zone nodes
is_left = np.array([name.endswith("_L") for name in node_names])  # True for the left-hemisphere nodes
assert is_left.sum() == len(node_names) // 2, "node names don't end in _L / _R: check how the atlas marks the side"
print(f"STEP 2: {len(node_names)} nodes, {is_motor.sum()} of them in the motor zone")

# ════════════════════════════════════════════════════════════════════════════
# STEP 3. Lesions: which nodes of each patient are lesioned
# ════════════════════════════════════════════════════════════════════════════
overlap = pd.read_csv(os.path.join(BASE_DIR, "raw/lesion_overlaps_rois.csv")).set_index("Lesion")
overlap = overlap[node_names].fillna(0)                           # fraction of each node inside the lesion
lesioned = overlap > 0                                            # True if any part of the node is lesioned
print(f"STEP 3: lesion maps for {len(lesioned)} patients")

# ════════════════════════════════════════════════════════════════════════════
# STEP 4. FC node strength of every node, for every patient (old simulations)
# ════════════════════════════════════════════════════════════════════════════
fc_file = np.load(os.path.join(BASE_DIR, "processed/features/functional_features/lesioned_FCs_twobands_and_broad.npz"))
fc_strength = {}
for key in fc_file.files:
    if key.startswith("sub-"):
        fc_matrix = fc_file[key][FC_BAND]                         # 246 x 246 FC matrix of this patient
        fc_strength[key] = fc_matrix.sum(axis=1) - 1              # row sum, minus the diagonal (which is 1)
print(f"STEP 4: FC node strength for {len(fc_strength)} patients")

# ════════════════════════════════════════════════════════════════════════════
# STEP 5. The feature: one number per patient
# ════════════════════════════════════════════════════════════════════════════
def fc_feature(region="intersection"):
    """One row per patient with an outcome: EFF, has (1 if the patient has nodes in the region, else 0) and FC
    (mean FC node strength over those nodes; 0 when has = 0). The region:
        "lesion"        every lesioned node
        "intersection"  the lesioned nodes inside the motor zone (the main feature)
        "contralesion"  the hemisphere opposite the lesion, minus any lesioned node there
    FC is centred on the average of the patients who have it: this changes NO prediction (the has term absorbs
    any shift); it only makes b1 in step 6 readable."""
    rows = []
    for patient in fc_strength:
        if patient not in lesioned.index or patient not in clin.index:
            continue
        lesion_nodes = lesioned.loc[patient].to_numpy()
        if region == "lesion":
            nodes = lesion_nodes
        elif region == "intersection":
            nodes = lesion_nodes & is_motor
        elif region == "contralesion":
            amount = overlap.loc[patient].to_numpy()
            right_lesion = amount[~is_left].sum() > amount[is_left].sum()   # side = hemisphere with more lesion
            other_side = is_left if right_lesion else ~is_left
            nodes = other_side & ~lesion_nodes
        else:
            raise ValueError(f"region must be lesion, contralesion or intersection, not {region}")
        has = nodes.any()
        fc = fc_strength[patient][nodes].mean() if has else 0.0
        rows.append({"patient": patient, "EFF": clin.loc[patient, "EFF"], "has": int(has), "FC": fc})
    table = pd.DataFrame(rows).set_index("patient")
    table = table.dropna(subset=["EFF"])                          # can't use a patient without an outcome
    table.loc[table["has"] == 1, "FC"] -= table.loc[table["has"] == 1, "FC"].mean()
    return table


df = fc_feature(REGION)
df = df.join(clin[CLINICAL])                                      # baseline variables (they may have missing values)
print(f"STEP 5: region {REGION}: {len(df)} patients, {df['has'].sum()} of them have it")
if CLINICAL:
    missing = ", ".join(f"{name} {n}" for name, n in df[CLINICAL].isna().sum().items())
    print(f"        missing baseline values: {missing} (filled inside each fold, see make_model)")
print(df.head())

# ════════════════════════════════════════════════════════════════════════════
# STEP 6. Fit once on everyone, just to see the equation (this is NOT the test)
# ════════════════════════════════════════════════════════════════════════════
def make_model():
    """Three steps, all fitted on the patients the model is fitted on (inside cross-validation: the training
    patients only, so nothing leaks from the test patients):
        1. fill each missing value with the median (has and FC have none, they pass through unchanged);
        2. standardize every column (mean 0, SD 1), so the penalty treats all columns the same way;
        3. ridge regression, with the penalty chosen among ALPHAS by leave-one-out on those same patients."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=ALPHAS))


COLUMNS_COMPARISON = ["has"] + CLINICAL
COLUMNS_FULL = COLUMNS_COMPARISON + ["FC"]                         # FC is always the LAST column
fit = make_model().fit(df[COLUMNS_FULL], df["EFF"])
regression = fit[-1]                                              # the RidgeCV inside the pipeline
terms = " + ".join(f"{b:.4f} * {name}" for b, name in zip(regression.coef_, COLUMNS_FULL))
print(f"\nSTEP 6: EFF = {regression.intercept_:.3f} + {terms}")
print(f"        every coefficient is the change in EFF per SD of its column (columns are standardized),")
print(f"        with all the others held fixed, and shrunk toward 0 by the penalty")
print(f"        penalty chosen: alpha = {regression.alpha_:.3g} (grid {ALPHAS[0]:g} to {ALPHAS[-1]:g}; "
      f"at the top of the grid ridge predicts almost the average)")
print("        (fitted on everyone: describes the data, says nothing about predicting new patients)")


# ════════════════════════════════════════════════════════════════════════════
# STEP 7. Out-of-sample R2: predict each patient from a model fitted on the others
# ════════════════════════════════════════════════════════════════════════════
def out_of_sample_r2(X, y, group=None):
    """For each of N_REPEATS random 10-fold splits: fit on 9 folds, predict the 10th, for every fold.
    Then score all those predictions with R2. Return the average R2 over the repeats.
    If group (True/False per patient) is given, also return the average R2 of the predictions of that group alone."""
    r2_per_repeat = []
    r2_group_per_repeat = []
    for repeat in range(N_REPEATS):
        predictions = np.zeros(len(y))
        folds = KFold(n_splits=10, shuffle=True, random_state=SEED + repeat)
        for train, test in folds.split(X):
            model = make_model().fit(X[train], y[train])          # learn from the training patients only
            predictions[test] = model.predict(X[test])            # predict the patients it never saw
        r2_per_repeat.append(r2_score(y, predictions))
        if group is not None:
            r2_group_per_repeat.append(r2_score(y[group], predictions[group]))
    if group is None:
        return np.mean(r2_per_repeat)
    return np.mean(r2_per_repeat), np.mean(r2_group_per_repeat)


y = df["EFF"].to_numpy()
X_comparison = df[COLUMNS_COMPARISON].to_numpy()
X_full = df[COLUMNS_FULL].to_numpy()
group = df["has"].to_numpy() == 1                              # the patients who have the feature
r2_comparison, r2_comparison_group = out_of_sample_r2(X_comparison, y, group)
r2_full, r2_full_group = out_of_sample_r2(X_full, y, group)
gain = r2_full - r2_comparison
print(f"\nSTEP 7: out-of-sample R2   comparison {r2_comparison:+.3f}   full {r2_full:+.3f}   gain {gain:+.3f}")
print(f"        only the {group.sum()} who have it:   comparison {r2_comparison_group:+.3f}   "
      f"full {r2_full_group:+.3f}   gain {r2_full_group - r2_comparison_group:+.3f}")

# ════════════════════════════════════════════════════════════════════════════
# STEP 8. Could the gain be luck? Shuffle FC and see how often luck does as well
# ════════════════════════════════════════════════════════════════════════════
rng = np.random.default_rng(0)
has = df["has"].to_numpy() == 1
shuffled_gains = []
for k in range(N_SHUFFLES):
    X_shuffled = X_full.copy()
    X_shuffled[has, -1] = rng.permutation(X_full[has, -1])        # give each patient another patient's FC
    shuffled_gains.append(out_of_sample_r2(X_shuffled, y) - r2_comparison)   # (only among those who have one)
    if (k + 1) % 50 == 0:
        print(f"        {k + 1} of {N_SHUFFLES} shuffles done")
shuffled_gains = np.array(shuffled_gains)
p = (1 + np.sum(shuffled_gains >= gain)) / (1 + N_SHUFFLES)
print(f"STEP 8: p = {p:.3f}   ({np.sum(shuffled_gains >= gain)} of {N_SHUFFLES} shuffles did as well or better)")

# ════════════════════════════════════════════════════════════════════════════
# STEP 9. Picture: the real gain against the gains that luck produces
# ════════════════════════════════════════════════════════════════════════════
plt.figure(1, figsize=(6, 4))
plt.clf()
ax = plt.subplot(1, 1, 1)
ax.hist(shuffled_gains, bins=30, color="0.75", label="gain with FC shuffled (luck)")
ax.axvline(gain, color="tab:red", lw=2, label=f"real gain {gain:+.3f} (p = {p:.3f})")
ax.set_xlabel("gain in out-of-sample R2")
ax.set_ylabel("number of shuffles")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()
