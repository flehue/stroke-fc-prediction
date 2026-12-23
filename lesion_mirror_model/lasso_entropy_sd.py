"""
lasso_entropy_sd.py: the nested models of lasso_interactions.py with spectral entropy only, summarized over the
lesion and over its mirror by its MEAN and by its STANDARD DEVIATION across nodes. Does the spread of entropy
over the nodes add anything beyond the clinical variables? And does the side of the lesion change how it relates
to recovery?

THE FEATURES (computed here, from data_utils.load_nodal and data_utils.region_nodes)
    each node's entropy minus the same node in the healthy simulation (as in lasso_interactions.py), then over the
    patient's nodes in each region ("lesion": the lesioned nodes; "mirror": their homologues opposite the lesion):
        entropy_lesion, entropy_mirror         the mean over the nodes
        entropy_sd_lesion, entropy_sd_mirror   the standard deviation over the nodes (np.std; 0 for one node)

THE MODELS (LASSO: every column standardized and penalized, the penalty chosen by 5-fold cross-validation on the
training patients; clinical variables, ING and SIDE are penalized like the rest, so LASSO can drop them too)
    model 1, clinical:      CLINICAL (+ the admission score ING when OUTCOME = "ALT") + SIDE
    model 2, + features:    model 1 + the four features
    model 3, + interactions: model 2 + one SIDE x feature term per feature
    The patients, and their order, are those of lasso_interactions.py (LassoCV's folds depend on the order), so
    model 1 gives exactly the same R2 as there.
    SIDE: the hemisphere holding most of the lesion (from the lesion overlaps), coded -0.5 left, +0.5 right.
    Each SIDE x feature term is SIDE times the feature standardized over all patients. A feature's beta is its
    average effect over both hemispheres; an interaction beta is negative when the feature goes with LESS recovery
    in right lesions than in left ones.

THE TESTS (as in lasso_interactions.py)
    Out-of-sample R2 of each model (leave one out); gain = its R2 - the R2 of model 1.
    p: patients swap their whole set of features (shuffle) and, in model 3, the SIDE x feature terms are rebuilt
    from the swapped features with each patient's own side; recompute the gain, N_SHUFFLES times.
    A gain of 0 or less is not shuffled (it is not a finding): its p is set to 1. N_SHUFFLES = 0: no p.

THE BETAS (fitted on everyone, NOT the test): per SD of each column, plus for model 3 a bootstrap 95% interval
    (N_BOOT resamples) and in how many of the leave-one-out fits LASSO kept each variable.

FIGURE 1 (2 x 2): (A) out-of-sample R2 of the three models, with the gains; (B) each real gain against the
    shuffled gains; (C, D) the model 3 betas with their bootstrap: each feature's own beta (C, top row SIDE) and its
    SIDE x feature beta (D); the percentages are how often LASSO kept each one.
FIGURE 2, the LASSO path of model 3 (fitted on everyone): each beta as the penalty gets stronger; a feature (solid)
    and its SIDE x feature term (dash-dot) share a colour; clinical variables and SIDE grey and dashed; ING not drawn.
"""
from sys import path; path.append("../")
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
from sklearn.linear_model import LassoCV, lasso_path
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, LeaveOneOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import data_utils
from data_utils import load_atlas, load_clinical, load_df_several, load_nodal, load_overlap, region_nodes

#SETTINGS
INPUT_FOLDER = "input_data"     # the data folder next to data_utils.py: "input_data" or "input_data_rerun_22dec"
SCALE = "NIHSS"             # "NIHSS" or "BARTHEL"
OUTCOME = "ALT"             # "EFF", or "ALT" (discharge score; the admission score ING joins the clinical block)
CLINICAL = ["SEX", "AGE", "LESION_VOLUME"]   # clinical variables, in every model

ENTROPY_FILE = "entropy_allsubs"   # node entropies (with a "healthy" entry)
N_SHUFFLES = 200            # shuffles for each permutation p (0 skips them; slow: LASSO picks its penalty each fit)
N_BOOT = 200            # bootstrap resamples for the betas of model 3
N_JOBS = 26                 # cores: the shuffles, the bootstrap and the three models run in parallel
data_utils.INPUT_DIR = os.path.join(os.path.dirname(data_utils.INPUT_DIR), INPUT_FOLDER)   # every file is read from there

#%% STEP 1. The data: one row per patient, the same patients (and order) as lasso_interactions.py
MAIN_FEATURES = [("FC_lesion", "fc_ns_band5-15", "lesion", False), ("FC_mirror", "fc_ns_band5-15", "mirror", False),
                 ("entropy_lesion", "entropy_allsubs", "lesion", True),
                 ("entropy_mirror", "entropy_allsubs", "mirror", True),
                 ("wasserstein_lesion", "wasserstein_allsubs", "lesion", False),
                 ("wasserstein_mirror", "wasserstein_allsubs", "mirror", False)]   # only to pick the same patients
df = load_df_several(SCALE, MAIN_FEATURES, clinical=CLINICAL)[["EFF"] + list(CLINICAL)]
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

entropy = load_nodal(ENTROPY_FILE, minus_healthy=True)            # each node minus the same node in healthy
for region in ("lesion", "mirror"):
    nodes = {p: region_nodes(region, overlap[p], names, zones) for p in df.index}
    df[f"entropy_{region}"] = [entropy[p][nodes[p]].mean() for p in df.index]
    df[f"entropy_sd_{region}"] = [entropy[p][nodes[p]].std() for p in df.index]
FEATURE_NAMES = ["entropy_lesion", "entropy_mirror", "entropy_sd_lesion", "entropy_sd_mirror"]
PRODUCTS = [f"SIDE_x_{name}" for name in FEATURE_NAMES]
standardized = (df[FEATURE_NAMES] - df[FEATURE_NAMES].mean()) / df[FEATURE_NAMES].std()
df[PRODUCTS] = standardized.to_numpy() * df[["SIDE"]].to_numpy()  # SIDE x each standardized feature
MODELS = {"model 1, clinical": BASELINE + ["SIDE"]}
MODELS["model 2, + features"] = MODELS["model 1, clinical"] + FEATURE_NAMES
MODELS["model 3, + interactions"] = MODELS["model 2, + features"] + PRODUCTS
print(f"STEP 1: {SCALE} {OUTCOME}, {len(df)} patients ({np.sum(df['SIDE'] < 0)} left, {np.sum(df['SIDE'] > 0)} right)")


#%% STEP 2. Out-of-sample R2 of the three models, and the gain of models 2 and 3 over the clinical model
def make_model():
    """Standardize every column (so the penalty treats them the same), then LASSO with the penalty chosen by
    5-fold cross-validation on the patients it is fitted on."""
    return make_pipeline(StandardScaler(), LassoCV(cv=KFold(5, shuffle=True, random_state=0), max_iter=10000))


def out_of_sample(X, y):
    """Predict each patient with a model fitted on all the others (leave one out). Returns the R2 of all the
    predictions together, and in what share of the fits each column was kept (beta not 0)."""
    quiet()
    predictions, kept = np.zeros(len(y)), np.zeros(X.shape[1])
    for train, test in LeaveOneOut().split(X):
        model = make_model().fit(X[train], y[train])
        predictions[test] = model.predict(X[test])
        kept += model[-1].coef_ != 0
    return r2_score(y, predictions), kept / len(y)


y = df[OUTCOME].to_numpy()
X = {name: df[columns].to_numpy(float) for name, columns in MODELS.items()}
runs = Parallel(n_jobs=min(N_JOBS, 3))(delayed(out_of_sample)(X[name], y) for name in MODELS)
r2 = {name: run[0] for name, run in zip(MODELS, runs)}
kept = {name: pd.Series(run[1], index=MODELS[name]) for name, run in zip(MODELS, runs)}
clinical, with_features, with_interactions = list(MODELS)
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
    return [out_of_sample(shuffled[name], y)[0] - r2[clinical] for name in to_shuffle]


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
full = MODELS[with_interactions]
table_b = table_b.loc[full]                                       # the variables in the order they enter

X_full, n = X[with_interactions], len(y)
boot_rng = np.random.default_rng(1)


def resample_betas(rows):
    """The model 3 betas refitted on one bootstrap sample of patients."""
    quiet()
    return make_model().fit(X_full[rows], y[rows])[-1].coef_


samples = [boot_rng.integers(0, n, n) for _ in range(N_BOOT)]     # drawn here, so the result is reproducible
boot = np.array(Parallel(n_jobs=N_JOBS)(delayed(resample_betas)(rows) for rows in samples))
low, high = np.percentile(boot, [2.5, 97.5], axis=0)
table_b["model 3, bootstrap 95%"] = [f"{a:+.4f} to {b:+.4f}" for a, b in zip(low, high)]
table_b["model 3, kept in LOO fits"] = [f"{k:.0%}" for k in kept[with_interactions]]
print("\nSTEP 3: betas per SD of each column, fitted on everyone (0 = dropped by LASSO)")
print(table_b.to_string(float_format=lambda v: f"{v:+.4f}", na_rep=""))

# each feature's slope in left and in right lesions (model 3), per SD of the feature
fit3 = fits[with_interactions]
raw = pd.Series(fit3[-1].coef_ / fit3[0].scale_, index=full)       # the betas back in each column's units
average = np.array([raw[name] * df[name].std() for name in FEATURE_NAMES])
difference = raw[PRODUCTS].to_numpy()                             # SIDE goes from -0.5 to +0.5
slopes = pd.DataFrame({"left lesions": average - difference / 2, "right lesions": average + difference / 2},
                      index=FEATURE_NAMES)
print(f"\n        slope of {OUTCOME} per SD of each feature, by side (model 3)")
print(slopes.to_string(float_format=lambda v: f"{v:+.4f}"))
#%%






#%% Figure 1
plt.figure(1, figsize=(14, 10))
plt.clf()
ax = plt.subplot(2, 2, 1)                                         # A. the three R2 and the gains
names_models = list(MODELS)
values = [r2[name] for name in MODELS]
for k, value in enumerate(values):
    p_text = f"p = {p[names_models[k]]:.3f}" if k and np.isfinite(p[names_models[k]]) else "p not computed"
    label = f"{value:+.3f}" + (f"\ngain {gain[names_models[k]]:+.3f}, {p_text}" if k else "")
    ax.bar(k, value, color=["0.6", "0.4", "tab:blue"][k], width=0.6)
    ax.text(k, max(value, 0), label, ha="center", va="bottom", fontsize=9)   # always above the bar or the 0 line
ax.axhline(0, color="black", lw=0.8)
bottom, top = min(min(values), 0), max(max(values), 0)
ax.set_ylim(bottom - 0.05 * (top - bottom), top + 0.3 * (top - bottom))   # room for the labels
ax.set_xticks(range(3), ["clinical", "+ features", "+ interactions"])
ax.set_ylabel("out-of-sample R2")
ax.set_title(f"A. {OUTCOME} {SCALE}, N = {n}, LASSO", fontsize=10, loc="left")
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
    for column, position in zip(columns, positions):            # how often LASSO kept it, at the right edge
        ax.text(1.01, position, f"{kept[with_interactions][column]:.0%}", transform=ax.get_yaxis_transform(),
                va="center", fontsize=8, color="0.3")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel(f"beta (change in {OUTCOME} per SD of the column)\n"
                  f"red dot: fitted on everyone; box: bootstrap ({N_BOOT}); %: kept in leave-one-out fits", fontsize=9)
    ax.set_title(title, fontsize=10, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
ax_c.set_yticks(rows, labels)
ax_c.set_ylim(len(labels) + 0.6, 0.4)                             # top to bottom
ax_d.tick_params(labelleft=False)
plt.tight_layout()
plt.show()

#%% Figure 2. The LASSO path of model 3, on everyone
X_standardized = StandardScaler().fit_transform(df[full].to_numpy(float))
path_alphas, path_b, _ = lasso_path(X_standardized, y - y.mean())
colour_of = {name: plt.cm.tab10(k) for k, name in enumerate(FEATURE_NAMES)}
colour_of.update({product: colour_of[name] for name, product in zip(FEATURE_NAMES, PRODUCTS)})
plt.figure(2, figsize=(10, 6))
plt.clf()
ax = plt.subplot(1, 1, 1)
shown = [name for name in full if name != "ING"]                  # ING (ALT only) is in the model, not drawn
entry = {}                                                        # the penalty at which each variable enters
for name in shown:
    k = full.index(name)
    nonzero = np.flatnonzero(path_b[k] != 0)
    entry[name] = path_alphas[nonzero[0]] if len(nonzero) else 0
    enters = f"enters at {entry[name]:.3g}" if len(nonzero) else "never enters"
    style = "--" if name in MODELS[clinical] else ("-." if name in PRODUCTS else "-")
    ax.plot(path_alphas, path_b[k], color=colour_of.get(name, "0.5"), ls=style, lw=2, label=f"{name} ({enters})")
alpha_chosen = fit3[-1].alpha_
ax.axvline(alpha_chosen, color="0.3", ls=":", lw=1.5, label=f"penalty chosen by cross-validation ({alpha_chosen:.3g})")
handles, legend_labels = ax.get_legend_handles_labels()           # legend in order of entry, first to enter on top
order = sorted(range(len(shown)), key=lambda k: -entry[shown[k]]) + [len(shown)]
ax.axhline(0, color="black", lw=0.8)
ax.set_xscale("log")
ax.set_xlabel("penalty alpha (weaker to the left)")
ax.set_ylabel("b (per SD of the variable)")
ax.set_title(f"LASSO path, model 3, {OUTCOME} {SCALE}, N = {n}\n"
             f"feature solid, its SIDE x feature dash-dot (same colour); clinical and SIDE grey dashed"
             + ("; ING in the model, not shown" if "ING" in full else ""), fontsize=9, loc="left")
ax.legend([handles[k] for k in order], [legend_labels[k] for k in order], fontsize=8, frameon=False,
          loc="upper left", bbox_to_anchor=(1.01, 1))
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()