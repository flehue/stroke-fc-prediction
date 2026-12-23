"""
ridge_interactions.py: three nested models, each adding one block of variables, compared out of sample.
Do the six features add anything beyond the clinical variables? And does the side of the lesion change how they
relate to recovery?

THE MODELS (ridge regression: every column standardized and penalized, the penalty chosen on the training patients)
    model 1, clinical:      CLINICAL (+ the admission score ING when OUTCOME = "ALT") + SIDE
    model 2, + features:    model 1 + the six features
    model 3, + interactions: model 2 + one SIDE x feature term per feature
    SIDE is in model 1, with the other lesion variables, so that model 3 adds ONLY the interactions.
    features: the same six as ridge_simpler.py (FC, entropy and Wasserstein, over the lesion and its mirror)
    SIDE: the hemisphere holding most of the lesion (from the lesion overlaps), coded -0.5 left, +0.5 right.
    Each SIDE x feature term is SIDE times the feature standardized over all patients (this uses no outcome
    information). So a feature's beta is its average effect over both hemispheres, and an interaction beta is
    negative when the feature goes with LESS recovery in right lesions than in left ones (it does NOT mean that
    right lesions recover less: that is SIDE's own beta).

THE TESTS
    Out-of-sample R2 of each model: predict every patient with a model fitted on all the OTHER patients (leave one
    out). Models 2 and 3 are each compared with the clinical model: gain = their R2 - the R2 of model 1.
    p: patients swap their whole set of features (shuffle) and, in model 3, the SIDE x feature terms are rebuilt
    from the swapped features with each patient's own side; recompute the gain, N_SHUFFLES times. So the question
    is whether the features (model 2), or the features used differently by side (model 3), add anything to the
    clinical variables.
    A gain of 0 or less is not shuffled (it is not a finding): its p is set to 1. With N_SHUFFLES = 0 no p is
    computed.

THE BETAS (fitted on everyone, NOT the test): one table, a row per variable and a column per model, per SD of each
    column. For model 3, a bootstrap 95% interval (patients resampled with replacement N_BOOT times, the model
    refitted each time) and each feature's slope in left and in right lesions.

THE FIGURE (2 x 2): (A) out-of-sample R2 of the three models, with the gains over the clinical model; (B) each
    real gain against the shuffled gains; (C, D) the model 3 betas with their bootstrap, on the same scale, one row
    per feature: its own beta (C, its average effect over both hemispheres) and its SIDE x feature beta (D, right vs
    left). The top row of C is SIDE's own beta (do right lesions recover more or less, overall).
"""
import sys


def quiet():
    """Hide the harmless "ChildProcessError" that Python 3.13 prints when a joblib worker process closes (only
    that error). Called here and at the start of every function the workers run: each process needs its own."""
    if not getattr(sys.unraisablehook, "quiet", False):
        hook = sys.unraisablehook
        sys.unraisablehook = lambda u: None if isinstance(u.exc_value, ChildProcessError) else hook(u)
        sys.unraisablehook.quiet = True


quiet()
import os
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib import pyplot as plt
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sys import path;path.append("../")
import data_utils
from data_utils import load_atlas, load_clinical, load_df_several, load_overlap

#SETTINGS
INPUT_FOLDER = "input_data_rerun_22dec"     # the data folder next to data_utils.py: "input_data" or "input_data_rerun_22dec"
SCALE = "NIHSS"             # "NIHSS" or "BARTHEL"
OUTCOME = "ALT"         # "EFF", or "ALT" (discharge score; the admission score ING joins the clinical block)
CLINICAL = ["SEX", "AGE", "LESION_VOLUME"]   # clinical variables, in every model

FEATURES = [                # (column name, file in INPUT_FOLDER, region, subtract healthy)
    # ("FC_lesion", "fc_ns_band5-15", "lesion", False),
    # ("FC_mirror", "fc_ns_band5-15", "mirror", False),
    # ("FC_lesion", "fc_ns_band15-20", "lesion", True),
    # ("FC_mirror", "fc_ns_band15-20", "mirror", True),
    ("entropy_lesion", "entropy_allsubs", "lesion", True),
    ("entropy_mirror", "entropy_allsubs", "mirror", True),
    ("wasserstein_lesion", "wasserstein_allsubs", "lesion", False),
    ("wasserstein_mirror", "wasserstein_allsubs", "mirror", False)]
ALPHAS = np.logspace(-2, 4, 40)   # penalties ridge chooses from (small = almost ordinary regression)
N_SHUFFLES = 200            # shuffles for each permutation p (0 skips them)
N_BOOT = 200               # bootstrap resamples for the betas of model 3
N_JOBS = 10                 # cores: the shuffles, the bootstrap and the three models run in parallel
data_utils.INPUT_DIR = os.path.join(os.path.dirname(data_utils.INPUT_DIR), INPUT_FOLDER)   # every file is read from there

#%% STEP 1. The data: one row per patient
df = load_df_several(SCALE, FEATURES, clinical=CLINICAL)
clin = load_clinical(SCALE)
df["ALT"] = clin.loc[df.index, f"ALT {SCALE}"]                 # discharge score
df["ING"] = clin.loc[df.index, f"ING {SCALE}"]                 # admission score
BASELINE = list(CLINICAL) + (["ING"] if OUTCOME == "ALT" else [])
df = df.dropna(subset=[OUTCOME] + BASELINE)

names, zones = load_atlas()
right = np.array([str(name).endswith("_R") for name in names])
assert right.any() and (~right).any(), "node names must end in _L or _R"
overlap = load_overlap()
share_right = np.array([np.nan_to_num(overlap[p])[right].sum() / np.nan_to_num(overlap[p]).sum() for p in df.index])
df["SIDE"] = np.where(share_right > 0.5, 0.5, -0.5)              # most of the lesion: right +0.5, left -0.5

FEATURE_NAMES = [name for name, _, _, _ in FEATURES]
PRODUCTS = [f"SIDE_x_{name}" for name in FEATURE_NAMES]
standardized = (df[FEATURE_NAMES] - df[FEATURE_NAMES].mean()) / df[FEATURE_NAMES].std()


def interactions(side):
    """SIDE x each standardized feature, for a given vector of side labels."""
    return standardized.to_numpy() * np.asarray(side)[:, None]


df[PRODUCTS] = interactions(df["SIDE"])
MODELS = {"model 1, clinical": BASELINE + ["SIDE"]}
MODELS["model 2, + features"] = MODELS["model 1, clinical"] + FEATURE_NAMES
MODELS["model 3, + interactions"] = MODELS["model 2, + features"] + PRODUCTS
print(f"STEP 1: {SCALE} {OUTCOME}, {len(df)} patients ({np.sum(df['SIDE'] < 0)} left, {np.sum(df['SIDE'] > 0)} right)")


#%% STEP 2. Out-of-sample R2 of the three models, and the gain of models 2 and 3 over the clinical model
def make_model():
    """Standardize every column (so the penalty treats them the same), then ridge regression with the penalty
    chosen among ALPHAS by leave-one-out on the patients it is fitted on."""
    return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))


def out_of_sample_r2(X, y):
    """Predict each patient with a model fitted on all the others (leave one out), then score all the
    predictions together with R2."""
    quiet()
    predictions = np.zeros(len(y))
    for train, test in LeaveOneOut().split(X):
        predictions[test] = make_model().fit(X[train], y[train]).predict(X[test])
    return r2_score(y, predictions)


y = df[OUTCOME].to_numpy()
X = {name: df[columns].to_numpy(float) for name, columns in MODELS.items()}
r2 = dict(zip(MODELS, Parallel(n_jobs=min(N_JOBS, 3))(delayed(out_of_sample_r2)(X[name], y) for name in MODELS)))
names_models = list(MODELS)
clinical, with_features, with_interactions = names_models
gain = {name: r2[name] - r2[clinical] for name in (with_features, with_interactions)}

rng = np.random.default_rng(0)
features_raw, side = df[FEATURE_NAMES].to_numpy(float), df["SIDE"].to_numpy()
null = {name: [] for name in gain}
to_shuffle = [name for name in gain if gain[name] > 0]


def shuffled_gains(swap):
    """The gain over the clinical model of each model in to_shuffle when patient i gets patient swap[i]'s
    features (and, in model 3, the SIDE x feature terms rebuilt from them with each patient's own side)."""
    quiet()
    shuffled = {with_features: np.column_stack([X[clinical], features_raw[swap]]),
                with_interactions: np.column_stack([X[clinical], features_raw[swap],
                                                    standardized.to_numpy()[swap] * side[:, None]])}
    return [out_of_sample_r2(shuffled[name], y) - r2[clinical] for name in to_shuffle]


if N_SHUFFLES > 0 and to_shuffle:
    swaps = [rng.permutation(len(y)) for _ in range(N_SHUFFLES)]  # drawn here, so the result is reproducible
    results = np.array(Parallel(n_jobs=N_JOBS)(delayed(shuffled_gains)(swap) for swap in swaps))
    for j, name in enumerate(to_shuffle):
        null[name] = list(results[:, j])
p = {}
for name in gain:
    null[name] = np.array(null[name])
    if gain[name] <= 0:
        p[name] = 1.0                                             # not a finding: not shuffled
    elif len(null[name]):
        p[name] = (1 + np.sum(null[name] >= gain[name])) / (1 + len(null[name]))
    else:
        p[name] = np.nan                                          # N_SHUFFLES = 0: not computed

table_r2 = pd.DataFrame({"R2 (leave one out)": r2,
                         "gain over clinical": {name: gain.get(name, np.nan) for name in MODELS},
                         "p": {name: p.get(name, np.nan) for name in MODELS}})
print("\nSTEP 2: out-of-sample R2 (p: permutation, 1 when the gain is 0 or less, blank when N_SHUFFLES = 0)")
print(table_r2.round(4).to_string(na_rep=""))

#%% STEP 3. The betas, fitted on everyone (a description, NOT the test)
fits = {name: make_model().fit(df[columns], y) for name, columns in MODELS.items()}
table_b = pd.DataFrame({name: pd.Series(fit[-1].coef_, index=MODELS[name]) for name, fit in fits.items()})
table_b = table_b.loc[MODELS["model 3, + interactions"]]           # the variables in the order they enter

full = MODELS["model 3, + interactions"]
X_full, n = X["model 3, + interactions"], len(y)
boot_rng = np.random.default_rng(1)
def resample_betas(rows):
    """The model 3 betas refitted on one bootstrap sample of patients."""
    quiet()
    return make_model().fit(X_full[rows], y[rows])[-1].coef_


samples = [boot_rng.integers(0, n, n) for _ in range(N_BOOT)]     # drawn here, so the result is reproducible
boot = np.array(Parallel(n_jobs=N_JOBS)(delayed(resample_betas)(rows) for rows in samples))
low, high = np.percentile(boot, [2.5, 97.5], axis=0)
table_b["model 3, bootstrap 95%"] = [f"{a:+.4f} to {b:+.4f}" for a, b in zip(low, high)]
print("\nSTEP 3: betas per SD of each column, fitted on everyone")
print(table_b.to_string(float_format=lambda v: f"{v:+.4f}", na_rep=""))

# each feature's slope in left and in right lesions (model 3), per SD of the feature
fit3 = fits["model 3, + interactions"]
raw = pd.Series(fit3[-1].coef_ / fit3[0].scale_, index=full)       # the betas back in each column's units
average = np.array([raw[name] * df[name].std() for name in FEATURE_NAMES])
difference = raw[PRODUCTS].to_numpy()                             # SIDE goes from -0.5 to +0.5
slopes = pd.DataFrame({"left lesions": average - difference / 2, "right lesions": average + difference / 2},
                      index=FEATURE_NAMES)
print(f"\n        slope of {OUTCOME} per SD of each feature, by side (model 3)")
print(slopes.to_string(float_format=lambda v: f"{v:+.4f}"))

#%% Figure
plt.figure(1, figsize=(14, 10))
plt.clf()
ax = plt.subplot(2, 2, 1)                                         # A. the three R2 and the gains
x = np.arange(3)
values = [r2[name] for name in MODELS]
ax.bar(x, values, color=["0.6", "0.4", "tab:blue"], width=0.6)
for k, value in enumerate(values):
    p_text = f"p = {p[names_models[k]]:.3f}" if k and np.isfinite(p[names_models[k]]) else "p not computed"
    label = f"{value:+.3f}" + (f"\ngain {gain[names_models[k]]:+.3f}, {p_text}" if k else "")
    ax.text(k, max(value, 0), label, ha="center", va="bottom", fontsize=9)   # always above the bar or the 0 line
ax.axhline(0, color="black", lw=0.8)
bottom, top = min(min(values), 0), max(max(values), 0)
ax.set_ylim(bottom - 0.05 * (top - bottom), top + 0.3 * (top - bottom))   # room for the labels
ax.set_xticks(x, ["clinical(+side)", "+ features", "+ interactions"])
ax.set_ylabel("out-of-sample R2")
ax.set_title(f"A. {OUTCOME} {SCALE}, N = {n}", fontsize=10, loc="left")
ax.spines[["top", "right"]].set_visible(False)

ax = plt.subplot(2, 2, 2)                                         # B. each real gain against luck
for name, colour, label in [(with_features, "0.5", "+ features"), (with_interactions, "tab:blue", "+ interactions")]:
    if len(null[name]):
        ax.hist(null[name], bins=30, color=colour, alpha=0.4, label=f"{label}, shuffled")
    p_text = f"p = {p[name]:.3f}" if np.isfinite(p[name]) else "p not computed"
    ax.axvline(gain[name], color=colour, lw=2, label=f"{label}, real gain {gain[name]:+.3f} ({p_text})")
ax.set_xlabel("gain in out-of-sample R2 over the clinical model")
ax.set_ylabel("number of shuffles")
ax.set_title("B. Permutation tests", fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)

labels = ["SIDE (all lesions)"] + FEATURE_NAMES                  # C and D: one row each, same scale
rows = np.arange(1, len(labels) + 1)
ax_c = plt.subplot(2, 2, 3)
ax_d = plt.subplot(2, 2, 4, sharex=ax_c, sharey=ax_c)
for ax, columns, positions, colours, title in [
        (ax_c, ["SIDE"] + FEATURE_NAMES, rows, ["wheat"] + ["0.85"] * len(FEATURE_NAMES),
         "C. SIDE and feature betas (average over both sides)"),
        (ax_d, PRODUCTS, rows[1:], ["lightsteelblue"] * len(PRODUCTS), "D. SIDE x feature betas (right vs left)")]:
    index = [full.index(c) for c in columns]
    boxes = ax.boxplot([boot[:, i] for i in index], positions=positions, vert=False, widths=0.6, showfliers=False,
                       patch_artist=True)
    for box, colour in zip(boxes["boxes"], colours):
        box.set_facecolor(colour)
    ax.plot([fit3[-1].coef_[i] for i in index], positions, "o", color="tab:red", ms=5)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel(f"beta (change in {OUTCOME} per SD of the column)\n"
                  f"red dot: fitted on everyone; box: bootstrap, {N_BOOT} resamples", fontsize=9)
    ax.set_title(title, fontsize=10, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
ax_c.set_yticks(rows, labels)
ax_c.set_ylim(len(labels) + 0.6, 0.4)                             # top to bottom
ax_d.tick_params(labelleft=False)
plt.tight_layout()
plt.savefig(f"ridge_interaction_{SCALE}_{OUTCOME}")
plt.show()