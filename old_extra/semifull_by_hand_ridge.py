"""
semifull_by_hand_ridge.py: the same as semifull_by_hand.py, but with ridge regression instead of ordinary regression.
The ONLY differences are make_model() and the printout of step 6. Everything else is identical.

THE QUESTION
    Do FC node strength, spectral entropy and Wasserstein distance, averaged over the lesion and over its mirror
    (the same regions in the other hemisphere), help predict how much patients recover (effectiveness) beyond
    sex, age and lesion volume, for patients the model has never seen? And does any of them add something
    on its own, beyond all the others?

THE MODEL (ridge regression: every column standardized and penalized, the penalty chosen on the training
patients only)
    full model:        EFF = b0 + b1 * SEX + b2 * AGE + b3 * LESION_VOLUME + one b per feature * feature
    comparison model:  EFF = b0 + b1 * SEX + b2 * AGE + b3 * LESION_VOLUME
    the features (FEATURES below), each the mean over the patient's nodes in that region:
        FC_lesion, FC_mirror                     FC node strength (5-15 Hz), the patient's value
        entropy_lesion, entropy_mirror           spectral entropy, patient minus healthy
        wasserstein_lesion, wasserstein_mirror   Wasserstein distance between the patient's and the healthy spectrum
    A missing value is filled with the median of the patients the model is fitted on, and a 0/1 column marks
    that it was missing (inside cross-validation: the training patients only, so nothing leaks).

THE TESTS
    A. All the features together: gain = out-of-sample R2 of the full model - R2 of the comparison model.
       p: give each patient another patient's whole set of features (shuffle), recompute, N_SHUFFLES times.
    B. Each feature beyond all the others: unique gain = R2 of the full model - R2 of the full model without it.
       p: shuffle only that feature, recompute, N_SHUFFLES times. Corrected p: Holm over the features.
    A gain of 0 or less is not shuffled: that feature (or block) does not improve prediction, so it is not a
    finding whatever the shuffles say. Its p is set to 1 (conservative: it can only make corrected p larger).
    Out-of-sample R2 exactly as in main_by_hand.py: 10-fold cross-validation, repeated N_REPEATS times, averaged.

Run it with Spyder (F5). Every step prints what it did. With 200 shuffles it takes several minutes;
set N_SHUFFLES = 50 for a quick look.
"""
import os
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ════════════════════════════════════════════════════════════════════════════
# SETTINGS: the only things you should need to change
# ════════════════════════════════════════════════════════════════════════════
BASE_DIR = os.environ.get("STROKE_BASE_DIR",
                          r"C:\Users\flehu\OneDrive\Escritorio\postdocs\wael_post\fernando_stroke\data")
SCALE = "NIHSS"             # "NIHSS" or "BARTHEL"
CLINICAL = ["SEX", "AGE", "LESION_VOLUME"]   # baseline variables in BOTH models ([] = none)
FEATURES = [("FC", "lesion"), ("FC", "mirror"),
            ("entropy", "lesion"), ("entropy", "mirror"),
            ("wasserstein", "lesion"), ("wasserstein", "mirror")]
# sources: "FC", "entropy", "wasserstein"; regions: "lesion", "mirror", "intersection" (lesion AND motor zone)
MOTOR_ZONE = "SPF"          # the motor zone in the atlas (precentral gyrus + paracentral lobule)
FC_BAND = 1                 # in the FC file: 0 = 0.5-45 Hz, 1 = 5-15 Hz, 2 = 15-45 Hz
N_REPEATS = 20              # how many times the 10-fold split is repeated
N_SHUFFLES = 200            # how many shuffles for each p-value
ALPHAS = np.logspace(-2, 4, 40)   # penalties ridge chooses from (small = almost ordinary regression)
SEED = 3                    # makes the random splits the same every time you run it
FEATURES_DIR = os.path.join(BASE_DIR, "processed/features/functional_features")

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
# STEP 2. Atlas: node names, motor nodes, left/right, and the mirror of every node
# ════════════════════════════════════════════════════════════════════════════
lut = pd.read_csv(os.path.join(BASE_DIR, "atlas/BN_Atlas_246_LUT.txt"), sep=r"\s+", header=None)
node_names = lut[1].to_numpy()[1:].astype(str)                    # first row is a header line
zones = pd.read_csv(os.path.join(BASE_DIR, "atlas/BN_Atlas_246_LUT_with_size.csv"))["Region_alter"].to_numpy()
is_motor = zones == MOTOR_ZONE                                    # True for the motor-zone nodes
is_left = np.array([name.endswith("_L") for name in node_names])  # True for the left-hemisphere nodes
assert is_left.sum() == len(node_names) // 2, "node names don't end in _L / _R: check how the atlas marks the side"
position = {name: i for i, name in enumerate(node_names)}
mirror = np.array([position[name[:-2] + ("_R" if name.endswith("_L") else "_L")] for name in node_names])
print(f"STEP 2: {len(node_names)} nodes, {is_motor.sum()} of them in the motor zone")

# ════════════════════════════════════════════════════════════════════════════
# STEP 3. Lesions: which nodes of each patient are lesioned
# ════════════════════════════════════════════════════════════════════════════
overlap = pd.read_csv(os.path.join(BASE_DIR, "raw/lesion_overlaps_rois.csv")).set_index("Lesion")
overlap = overlap[node_names].fillna(0)                           # fraction of each node inside the lesion
lesioned = overlap > 0                                            # True if any part of the node is lesioned
print(f"STEP 3: lesion maps for {len(lesioned)} patients")


def region_nodes(patient, region):
    """The patient's nodes (True/False, 246) in a region:
        "lesion"        every lesioned node
        "intersection"  the lesioned nodes inside the motor zone
        "mirror"        the same regions as the lesioned nodes, in the other hemisphere (never lesioned nodes)"""
    lesion_nodes = lesioned.loc[patient].to_numpy()
    if region == "lesion":
        return lesion_nodes
    if region == "intersection":
        return lesion_nodes & is_motor
    if region == "mirror":
        amount = overlap.loc[patient].to_numpy()
        lesion_side = ~is_left if amount[~is_left].sum() > amount[is_left].sum() else is_left  # more lesion
        nodes = np.zeros(len(node_names), bool)
        nodes[mirror[lesion_nodes]] = True                        # the same regions, other hemisphere
        return nodes & ~lesion_side & ~lesion_nodes
    raise ValueError(f"region must be lesion, intersection or mirror, not {region}")


# ════════════════════════════════════════════════════════════════════════════
# STEP 4. Node values (one table per source: patients x 246 nodes), old single-seed simulations
# ════════════════════════════════════════════════════════════════════════════
values = {}
fc_file = np.load(os.path.join(FEATURES_DIR, "lesioned_FCs_twobands_and_broad.npz"))
values["FC"] = pd.DataFrame({key.split("_")[0]: fc_file[key][FC_BAND].sum(axis=1) - 1     # row sum minus diagonal
                             for key in fc_file.files if key.startswith("sub-")}, index=node_names).T
entropy_file = np.load(os.path.join(FEATURES_DIR, "entropy_allsubs.npz"))
healthy_key = [key for key in entropy_file.files if "healthy" in key.lower()][0]
healthy_entropy = np.ravel(entropy_file[healthy_key])
values["entropy"] = pd.DataFrame({key.split("_")[0]: np.ravel(entropy_file[key]) - healthy_entropy   # patient - healthy
                                  for key in entropy_file.files if key.startswith("sub-")}, index=node_names).T
wasserstein = pd.read_csv(os.path.join(FEATURES_DIR, "wasserstein_allsubs.csv"), index_col=0)
wasserstein = wasserstein[~wasserstein.index.astype(str).str.lower().str.contains("healthy")]
wasserstein.index = [str(name).split("_")[0] for name in wasserstein.index]
values["wasserstein"] = wasserstein[list(node_names)].astype(float)   # already a distance from healthy
for source, table in values.items():
    print(f"STEP 4: {source}: node values for {len(table)} patients")

# ════════════════════════════════════════════════════════════════════════════
# STEP 5. The features: one row per patient, one column per (source, region)
# ════════════════════════════════════════════════════════════════════════════
FEATURE_NAMES = [f"{source}_{region}" for source, region in FEATURES]
rows = []
for patient in values["FC"].index:
    if patient not in lesioned.index or patient not in clin.index:
        continue
    row = {"patient": patient, "EFF": clin.loc[patient, "EFF"]}
    for source, region in FEATURES:
        nodes = region_nodes(patient, region)
        known = patient in values[source].index and nodes.any()
        row[f"{source}_{region}"] = values[source].loc[patient].to_numpy()[nodes].mean() if known else np.nan
    rows.append(row)
df = pd.DataFrame(rows).set_index("patient")
df = df.dropna(subset=["EFF"])                                    # can't use a patient without an outcome
df = df.join(clin[CLINICAL])                                      # baseline variables (they may have missing values)
print(f"STEP 5: {len(df)} patients")
missing = ", ".join(f"{name} {n}" for name, n in df[CLINICAL + FEATURE_NAMES].isna().sum().items())
print(f"        missing values: {missing} (filled inside each fold, see make_model)")


# ════════════════════════════════════════════════════════════════════════════
# STEP 6. Fit once on everyone, just to see the equation (this is NOT the test)
# ════════════════════════════════════════════════════════════════════════════
def make_model(n_columns):
    """Three steps, all fitted on the patients the model is fitted on (inside cross-validation: the training
    patients only, so nothing leaks from the test patients):
        1. fill each missing value with the median and add a 0/1 column marking it;
        2. standardize every column (mean 0, SD 1), so the penalty treats all columns the same way;
        3. ridge regression, with the penalty chosen among ALPHAS by leave-one-out on those same patients.
    With no columns at all (CLINICAL = []), the comparison model just predicts the training average."""
    if n_columns == 0:
        return DummyRegressor(strategy="mean")
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         RidgeCV(alphas=ALPHAS))


COLUMNS_COMPARISON = list(CLINICAL)
COLUMNS_FULL = CLINICAL + FEATURE_NAMES
fit = make_model(len(COLUMNS_FULL)).fit(df[COLUMNS_FULL], df["EFF"])
per_sd = fit[-1].coef_[:len(COLUMNS_FULL)]                        # the 0/1 "was missing" columns come after
raw = per_sd / fit[1].scale_[:len(COLUMNS_FULL)]                  # back to the columns' own units
filled = df[COLUMNS_FULL].fillna(df[COLUMNS_FULL].median())
print(f"\nSTEP 6: full model fitted on everyone (describes the data, says nothing about predicting new patients)")
print(f"        {'column':22s} {'b, raw units':>13s} {'b per SD':>9s} {'VIF':>6s}")
for name, b_raw, b_sd in zip(COLUMNS_FULL, raw, per_sd):
    others = filled.drop(columns=name)
    overlap_r2 = LinearRegression().fit(others, filled[name]).score(others, filled[name]) if len(others.columns) else 0
    print(f"        {name:22s} {b_raw:13.4g} {b_sd:9.4f} {1 / max(1 - overlap_r2, 1e-12):6.2f}")
print("        b per SD: change in EFF when that column goes up one SD, all the others fixed, shrunk toward 0")
print("        VIF: how much the column can be predicted from the others (below 5 is fine, above 10 is a problem)")
print(f"        penalty chosen: alpha = {fit[-1].alpha_:.3g} (grid {ALPHAS[0]:g} to {ALPHAS[-1]:g}; "
      f"at the top of the grid ridge predicts almost the average)")


# ════════════════════════════════════════════════════════════════════════════
# STEP 7. Out-of-sample R2: predict each patient from a model fitted on the others
# ════════════════════════════════════════════════════════════════════════════
def out_of_sample_r2(X, y):
    """For each of N_REPEATS random 10-fold splits: fit on 9 folds, predict the 10th, for every fold.
    Then score all those predictions with R2. Return the average R2 over the repeats."""
    r2_per_repeat = []
    for repeat in range(N_REPEATS):
        predictions = np.zeros(len(y))
        folds = KFold(n_splits=10, shuffle=True, random_state=SEED + repeat)
        for train, test in folds.split(X):
            model = make_model(X.shape[1]).fit(X[train], y[train])  # learn from the training patients only
            predictions[test] = model.predict(X[test])              # predict the patients it never saw
        r2_per_repeat.append(r2_score(y, predictions))
    return np.mean(r2_per_repeat)


y = df["EFF"].to_numpy()
X_comparison = df[COLUMNS_COMPARISON].to_numpy(float)
X_full = df[COLUMNS_FULL].to_numpy(float)
r2_comparison = out_of_sample_r2(X_comparison, y)
r2_full = out_of_sample_r2(X_full, y)
gain = r2_full - r2_comparison
print(f"\nSTEP 7A: all features together   comparison {r2_comparison:+.3f}   full {r2_full:+.3f}   gain {gain:+.3f}")
r2_without, unique_gain = {}, {}
for name in FEATURE_NAMES:
    keep = [column for column in COLUMNS_FULL if column != name]
    r2_without[name] = out_of_sample_r2(df[keep].to_numpy(float), y)
    unique_gain[name] = r2_full - r2_without[name]
    print(f"STEP 7B: {name:22s} unique gain {unique_gain[name]:+.3f}   (full without it {r2_without[name]:+.3f})")

# ════════════════════════════════════════════════════════════════════════════
# STEP 8. Could the gains be luck? Shuffle and see how often luck does as well
# ════════════════════════════════════════════════════════════════════════════
rng = np.random.default_rng(0)
feature_columns = [COLUMNS_FULL.index(name) for name in FEATURE_NAMES]

# A. all features together: patients swap their whole set of features (only patients with every feature known)
complete = np.flatnonzero(df[FEATURE_NAMES].notna().all(axis=1).to_numpy())
shuffled_gains = []
if gain > 0:                                                      # no gain: nothing to test
    for k in range(N_SHUFFLES):
        X_shuffled = X_full.copy()
        X_shuffled[np.ix_(complete, feature_columns)] = X_full[np.ix_(rng.permutation(complete), feature_columns)]
        shuffled_gains.append(out_of_sample_r2(X_shuffled, y) - r2_comparison)
        if (k + 1) % 50 == 0:
            print(f"        all features: {k + 1} of {N_SHUFFLES} shuffles done")
shuffled_gains = np.array(shuffled_gains)
p_all = (1 + np.sum(shuffled_gains >= gain)) / (1 + N_SHUFFLES) if gain > 0 else 1.0
print(f"STEP 8A: all features together   gain {gain:+.3f}   p = {p_all:.3f}"
      + ("" if gain > 0 else "   (no gain: not shuffled)"))

# B. each feature alone: only that feature is swapped between patients (only patients who have it)
p_each = {}
for name in FEATURE_NAMES:
    if unique_gain[name] <= 0:                                    # no gain: nothing to test
        p_each[name] = 1.0
        print(f"        {name}: no gain, not shuffled")
        continue
    j = COLUMNS_FULL.index(name)
    known = np.flatnonzero(df[name].notna().to_numpy())
    null = []
    for k in range(N_SHUFFLES):
        X_shuffled = X_full.copy()
        X_shuffled[known, j] = rng.permutation(X_full[known, j])
        null.append(out_of_sample_r2(X_shuffled, y) - r2_without[name])
    p_each[name] = (1 + np.sum(np.array(null) >= unique_gain[name])) / (1 + N_SHUFFLES)
    print(f"        {name}: {N_SHUFFLES} shuffles done")


def holm(p_values):
    """Holm correction: sort the p-values from small to large, multiply the k-th smallest by (number of tests - k + 1),
    never let a corrected p be smaller than the one before it, and cap at 1."""
    p_values = np.asarray(p_values, float)
    corrected = np.empty(len(p_values))
    running = 0.0
    for k, i in enumerate(np.argsort(p_values)):
        running = max(running, (len(p_values) - k) * p_values[i])
        corrected[i] = min(1.0, running)
    return corrected


p_corrected = dict(zip(FEATURE_NAMES, holm([p_each[name] for name in FEATURE_NAMES])))
print(f"STEP 8B: each feature beyond all the others")
for name in FEATURE_NAMES:
    print(f"        {name:22s} unique gain {unique_gain[name]:+.3f}   p = {p_each[name]:.3f}   "
          f"corrected p = {p_corrected[name]:.3f}")

# ════════════════════════════════════════════════════════════════════════════
# STEP 9. Pictures: the real gains against the gains that luck produces
# ════════════════════════════════════════════════════════════════════════════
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
