"""
motor_interactions.py: does the simulated FC in the motor zone add anything beyond knowing where the lesion is?
The whole cohort, the same patients as ridge_interactions.py: no subset of patients is fitted or tested.

THE FEATURE (data_utils.load_df, region "intersection")
    MOTOR_HIT   1 if the lesion touches the zone (ZONE; "SPF" = motor/premotor), 0 if it does not
    FC_motor    FC node strength averaged over the lesioned nodes of the zone, for the patients who have them,
                centred among them; 0 for the others. So every patient is in the model, and only the patients
                with a lesion in the zone carry information about FC.

THE MODELS (ridge regression, as in ridge_interactions.py: every column standardized and penalized, the penalty
chosen on the training patients)
    model 1, clinical + location:  CLINICAL (+ the admission score ING when OUTCOME = "ALT") + SIDE + MOTOR_HIT
                                   + SIDE x MOTOR_HIT
    model 2, + FC:                 model 1 + FC_motor
    model 3, + interaction:        model 2 + SIDE x FC_motor
    Everything about WHERE the lesion is (its side, whether it touches the zone, and both together) is in model 1,
    so the gains measure only the simulated FC values.
    SIDE: the hemisphere holding most of the lesion, -0.5 left, +0.5 right (as in ridge_interactions.py).
    SIDE x FC_motor: SIDE times FC_motor in SDs among the patients with a lesion in the zone (0 for the others).

THE TESTS
    Out-of-sample R2 of each model (leave one out); models 2 and 3 are each compared with model 1:
    gain = their R2 - the R2 of model 1.
    p: FC_motor is shuffled ONLY AMONG THE PATIENTS WITH A LESION IN THE ZONE (who has one stays fixed), SIDE x
    FC_motor is rebuilt with each patient's own side, and the gain is recomputed, N_SHUFFLES times.
    A gain of 0 or less is not shuffled (it is not a finding): its p is set to 1. N_SHUFFLES = 0: no p.

THE BETAS (fitted on everyone, NOT the test): per SD of each column, with a bootstrap 95% interval for model 3
    (patients resampled N_BOOT times), and the slope of FC_motor in left and in right lesions.

THE FIGURE (1 x 3): (A) out-of-sample R2 of the three models, with the gains over model 1; (B) each real gain
    against the shuffled gains; (C) the model 3 betas of the location and FC terms, with their bootstrap.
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
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import data_utils
from data_utils import load_atlas, load_clinical, load_df, load_df_several, load_overlap

#SETTINGS
INPUT_FOLDER = "input_data_rerun_22dec"     # the data folder next to data_utils.py: "input_data" or "input_data_rerun_22dec"
SCALE = "NIHSS"             # "NIHSS" or "BARTHEL"
OUTCOME = "ALT"             # "EFF", or "ALT" (discharge score; the admission score ING joins the clinical block)
CLINICAL = ["SEX", "AGE", "LESION_VOLUME"]   # clinical variables, in every model
FC_FILE = "fc_ns_band15-20"  # FC node strength: "fc_ns_band5-15" (envelope) or, in the new simulations, "fc_ns_plv"
ZONE = "SPF"                # the zone (Region_alter in the atlas): SPF = motor/premotor
ALPHAS = np.logspace(-2, 4, 40)   # penalties ridge chooses from (small = almost ordinary regression)
N_SHUFFLES = 200            # shuffles for each permutation p (0 skips them)
N_BOOT = 200                # bootstrap resamples for the betas of model 3
N_JOBS = 10                 # cores: the shuffles, the bootstrap and the three models run in parallel
data_utils.INPUT_DIR = os.path.join(os.path.dirname(data_utils.INPUT_DIR), INPUT_FOLDER)   # every file is read from there

#%% STEP 1. The data: one row per patient, the same patients (and order) as ridge_interactions.py
MAIN_FEATURES = [("FC_lesion", FC_FILE, "lesion", False), ("FC_mirror", FC_FILE, "mirror", False),
                 ("entropy_lesion", "entropy_allsubs", "lesion", True),
                 ("entropy_mirror", "entropy_allsubs", "mirror", True),
                 ("wasserstein_lesion", "wasserstein_allsubs", "lesion", False),
                 ("wasserstein_mirror", "wasserstein_allsubs", "mirror", False)]   # only to pick the same patients
cohort = load_df_several(SCALE, MAIN_FEATURES, clinical=CLINICAL).index
df = load_df(SCALE, FC_FILE, region="intersection", zone=ZONE, clinical=CLINICAL).loc[cohort]
df = df.rename(columns={"indicator": "MOTOR_HIT", "feature": "FC_motor"})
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

hit = df["MOTOR_HIT"].to_numpy() == 1
fc = df["FC_motor"].to_numpy(float)
fc = np.where(hit, fc - fc[hit].mean(), 0.0)                      # centred among the patients with a lesion in the zone
fc_sd = fc[hit].std(ddof=1)
df["FC_motor"] = fc
df["SIDE_x_MOTOR_HIT"] = df["SIDE"] * df["MOTOR_HIT"]
df["SIDE_x_FC_motor"] = df["SIDE"] * fc / fc_sd
MODELS = {"model 1, clinical + location": BASELINE + ["SIDE", "MOTOR_HIT", "SIDE_x_MOTOR_HIT"]}
MODELS["model 2, + FC"] = MODELS["model 1, clinical + location"] + ["FC_motor"]
MODELS["model 3, + interaction"] = MODELS["model 2, + FC"] + ["SIDE_x_FC_motor"]
side = df["SIDE"].to_numpy()
print(f"STEP 1: {SCALE} {OUTCOME}, {INPUT_FOLDER}, FC = {FC_FILE}, {len(df)} patients ({np.sum(side < 0)} left, {np.sum(side > 0)} right); "
      f"lesion in {ZONE}: {hit.sum()} ({np.sum(hit & (side < 0))} left, {np.sum(hit & (side > 0))} right)")


#%% STEP 2. Out-of-sample R2 of the three models, and the gain of models 2 and 3 over model 1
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
location, with_fc, with_interaction = names_models
gain = {name: r2[name] - r2[location] for name in (with_fc, with_interaction)}

rng = np.random.default_rng(0)
hit_rows = np.flatnonzero(hit)
null = {name: [] for name in gain}
to_shuffle = [name for name in gain if gain[name] > 0]


def shuffled_gains(swap):
    """The gain over model 1 of each model in to_shuffle when patient i gets patient swap[i]'s FC_motor (swap only
    moves values among the patients with a lesion in the zone), with SIDE x FC_motor rebuilt with i's own side."""
    quiet()
    fc_swapped = fc[swap]
    shuffled = {with_fc: np.column_stack([X[location], fc_swapped]),
                with_interaction: np.column_stack([X[location], fc_swapped, side * fc_swapped / fc_sd])}
    return [out_of_sample_r2(shuffled[name], y) - r2[location] for name in to_shuffle]


if N_SHUFFLES > 0 and to_shuffle:
    swaps = []
    for _ in range(N_SHUFFLES):                                   # drawn here, so the result is reproducible
        swap = np.arange(len(y))
        swap[hit_rows] = rng.permutation(hit_rows)                # only among the patients with a lesion in the zone
        swaps.append(swap)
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
                         "gain over model 1": {name: gain.get(name, np.nan) for name in MODELS},
                         "p": {name: p.get(name, np.nan) for name in MODELS}})
print("\nSTEP 2: out-of-sample R2 (p: permutation, 1 when the gain is 0 or less, blank when N_SHUFFLES = 0)")
print(table_r2.round(4).to_string(na_rep=""))

#%% STEP 3. The betas, fitted on everyone (a description, NOT the test)
fits = {name: make_model().fit(df[columns], y) for name, columns in MODELS.items()}
full = MODELS[with_interaction]
table_b = pd.DataFrame({name: pd.Series(fit[-1].coef_, index=MODELS[name]) for name, fit in fits.items()}).loc[full]

X_full, n = X[with_interaction], len(y)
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

# the slope of FC_motor in left and in right lesions (model 3), per SD of FC_motor among the patients who have it
fit3 = fits[with_interaction]
raw = pd.Series(fit3[-1].coef_ / fit3[0].scale_, index=full)       # the betas back in each column's units
average = raw["FC_motor"] * fc_sd
difference = raw["SIDE_x_FC_motor"]                               # SIDE goes from -0.5 to +0.5
print(f"\n        slope of {OUTCOME} per SD of FC_motor (model 3): left lesions {average - difference / 2:+.4f}, "
      f"right lesions {average + difference / 2:+.4f}")

#%% Figure
plt.figure(1, figsize=(17, 5))
plt.clf()
ax = plt.subplot(1, 3, 1)                                         # A. the three R2 and the gains
values = [r2[name] for name in MODELS]
ax.bar(range(3), values, color=["0.6", "0.4", "tab:blue"], width=0.6)
for k, value in enumerate(values):
    p_text = f"p = {p[names_models[k]]:.3f}" if k and np.isfinite(p[names_models[k]]) else "p not computed"
    label = f"{value:+.3f}" + (f"\ngain {gain[names_models[k]]:+.3f}, {p_text}" if k else "")
    ax.text(k, max(value, 0), label, ha="center", va="bottom", fontsize=9)   # always above the bar or the 0 line
ax.axhline(0, color="black", lw=0.8)
bottom, top = min(min(values), 0), max(max(values), 0)
ax.set_ylim(bottom - 0.05 * (top - bottom), top + 0.3 * (top - bottom))   # room for the labels
ax.set_xticks(range(3), ["clinical + location", f"+ FC in {ZONE}", "+ SIDE x FC"])
ax.set_ylabel("out-of-sample R2")
ax.set_title(f"A. {OUTCOME} {SCALE}, N = {n} ({hit.sum()} with a lesion in {ZONE})\n{INPUT_FOLDER}, FC = {FC_FILE}",
             fontsize=10, loc="left")
ax.spines[["top", "right"]].set_visible(False)

ax = plt.subplot(1, 3, 2)                                         # B. each real gain against luck
for name, colour, label in [(with_fc, "0.5", f"+ FC in {ZONE}"), (with_interaction, "tab:blue", "+ SIDE x FC")]:
    if len(null[name]):
        ax.hist(null[name], bins=30, color=colour, alpha=0.4, label=f"{label}, shuffled")
    p_text = f"p = {p[name]:.3f}" if np.isfinite(p[name]) else "p not computed"
    ax.axvline(gain[name], color=colour, lw=2, label=f"{label}, real gain {gain[name]:+.3f} ({p_text})")
ax.set_xlabel("gain in out-of-sample R2 over model 1")
ax.set_ylabel("number of shuffles")
ax.set_title(f"B. Permutation tests (FC shuffled among the {hit.sum()} with a lesion in {ZONE})", fontsize=10,
             loc="left")
ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)

ax = plt.subplot(1, 3, 3)                                         # C. the location and FC betas of model 3
shown = ["SIDE", "MOTOR_HIT", "SIDE_x_MOTOR_HIT", "FC_motor", "SIDE_x_FC_motor"]
index = [full.index(c) for c in shown]
positions = np.arange(1, len(shown) + 1)
boxes = ax.boxplot([boot[:, i] for i in index], positions=positions, vert=False, widths=0.6, showfliers=False,
                   patch_artist=True)
for box, colour in zip(boxes["boxes"], ["wheat"] * 3 + ["lightsteelblue"] * 2):
    box.set_facecolor(colour)
ax.plot([fit3[-1].coef_[i] for i in index], positions, "o", color="tab:red", ms=5)
ax.axvline(0, color="black", lw=0.8)
ax.set_yticks(positions, shown)
ax.set_ylim(len(shown) + 0.6, 0.4)                                # top to bottom
ax.set_xlabel(f"beta (change in {OUTCOME} per SD of the column)\n"
              f"red dot: fitted on everyone; box: bootstrap, {N_BOOT} resamples", fontsize=9)
ax.set_title("C. Model 3: location (beige) and FC (blue) betas", fontsize=10, loc="left")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"motor_interaction_{SCALE}_{OUTCOME}_{INPUT_FOLDER}")
plt.show()