"""
rivier_reproduction.py: what can be reproduced of Rivier et al. 2023 (Brain Communications) with this cohort,
using the features already saved.

WHAT IS REPRODUCED
    recovery score   100 x effectiveness, the same formula as Rivier's (on NIHSS or Barthel, not Fugl-Meyer)
    fitters          recovery score >= 30% (FITTER_THRESHOLD). Rivier's clustering gave exactly the same labels
                     as this threshold, which they take from Guggisberg et al. 2017
    STEP 2  figure   increase in points predicted by the 70% rule, 0.7 x initial impairment, against the
                     increase observed, fitters vs non-fitters, with the identity line
    STEP 3  Spearman correlation of each feature with the recovery score, Bonferroni-corrected over all of them;
             bar figure saved to output/rivier_spearman_<SCALE>_<COHORT>.png
    STEP 4  nested sets, ridge regression with leave-one-out (standardization, VIF selection and the ridge
                     penalty all fitted inside each training fold):
                 Set 1   AGE + initial score
                 Set 2   Set 1 + LESION_VOLUME
                 Set 5   Set 2 + Rivier's graph measures (VIF-selected in each fold), of the lesioned SC or of
                         the simulated FC (GRAPH_SOURCE, from rivier_graph_measures.py)
                 Set 6   Set 2 + the original feature (indicator + FC node strength over lesion ∩ SPF; its
                         information comes only from the SPF-hit patients)
                 Set 7   Set 2 + the general feature (lesion_motor_match + lesion_motor_FC_rel, defined for
                         every patient; computed exactly as in feature_correlations.py, with MOTOR, MEASURE and
                         MINUS_HEALTHY below)
             Rivier's Sets 3 and 4 need corticospinal tract asymmetry (each patient's diffusion imaging): not here.
    STEP 5  classification: the left-out predicted score thresholded at 30%, against the observed class.
             Non-fitters are the positive class: sensitivity = non-fitters caught, specificity = fitters kept.
    STEP 6  summary figure for slides: (A) leave-one-out R2 of each set, (B) its change from Set 2, both with
             95% bootstrap intervals (patients resampled N_BOOT times; paired for the changes). Saved to
             output/rivier_summary_<SCALE>_<COHORT>.png.

COHORT (applies to everything: the figure, the correlations, every set, the classification)
    "all"       every patient
    "SPF_hit"   patients whose lesion touches SPF (precentral gyrus + paracentral lobule)
    "MCA_like"  patients whose lesion touches the lateral precentral gyrus (SPF without the paracentral leg area,
                A4ll and A1/2/3ll): the part supplied by the middle cerebral artery, i.e. cortical middle
                cerebral artery strokes reaching motor cortex. Rivier included all middle cerebral artery strokes,
                deep ones too, so this is the cortical part of a Rivier-like cohort.
    In a restricted cohort every patient has SPF hit, so Set 6 drops the indicator (it would be constant).

CHOICES FIXED HERE (not scanned)
    VIF_MAX = 10 (Rivier scanned 5 to 200 and reported the best, 23, which makes their result optimistic).
    MIN_DEFICIT_POINTS: Rivier only included patients with real initial impairment (upper-limb Fugl-Meyer <= 55);
    set e.g. 4 for NIHSS to keep only patients with at least a clinically meaningful deficit.

INPUTS: the clinical table and lesion overlaps (data_utils), input_data/fc_ns_band5-15.npz (the original
feature), output/rivier_graph_measures.csv (from rivier_graph_measures.py), and for the general feature the FC
matrices (save_fc_matrices.py) plus the healthy SC or the Neurosynth map. Run from the repo folder.
"""
import warnings
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy import stats
from scipy.io import loadmat
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

from data_utils import load_atlas, load_clinical, load_df, load_overlap

#SETTINGS
SCALE = "BARTHEL"                 # "NIHSS" or "BARTHEL"
MIN_DEFICIT_POINTS = 0          # keep patients with at least this many points of initial deficit (0 = all)
COHORT = "all"                  # "all", "SPF_hit" or "MCA_like" (lesion touches the lateral precentral gyrus)
FITTER_THRESHOLD = 0.30         # recovery score that separates fitters from non-fitters
VIF_MAX = 10                    # fixed in advance
ALPHAS = np.logspace(-2, 4, 40)  # ridge penalties tried inside each training fold
N_BOOT = 2000                   # bootstrap resamples for the intervals of the summary figure
MOTOR = "SPF"                   # general feature: "neurosynth", a zone such as "SPF", or "SPF_binary"
MEASURE = "env"                 # general feature: which FC matrices, "env", "plv" or "cos"
MINUS_HEALTHY = False           # general feature: node strength minus the healthy simulation's
GRAPH_SOURCE = "env"             # Set 5's graph measures: "SC" (as Rivier), or simulated FC "plv", "env", "cos"
GRAPH_PATH = "output/rivier_graph_measures.csv" if GRAPH_SOURCE == "SC" else \
    f"output/rivier_graph_measures_FC_{GRAPH_SOURCE}.csv"
MATRICES_PATH = f"output/fc_matrices_{MEASURE}.npz"
NEUROSYNTH_PATH = "output/m_neurosynth_motor.npy"
HEALTHY_SC_PATH = "input_data/ANTONIO_20regiones_DET_PROB.mat"
MAX_POINTS = {"NIHSS": 42, "BARTHEL": 100}   # points of each scale (normalized scores: 1 = no deficit)

#%% The general feature (the same computation as feature_correlations.py)
def motorness_of(motor, names, zones):
    """How motor each node is: the Neurosynth map, 1 in a zone and 0 elsewhere ("_binary"), or 1 in a zone and,
    elsewhere, the fraction of the node's healthy-SC wiring that goes to the zone."""
    if motor == "neurosynth":
        return np.load(NEUROSYNTH_PATH).astype(float)
    if motor.endswith("_binary"):
        return (zones == motor.removesuffix("_binary")).astype(float)
    zone = zones == motor
    C = loadmat(HEALTHY_SC_PATH)["Cprob"].astype(float)
    np.fill_diagonal(C, 0)
    total = C.sum(axis=1)
    m = np.divide(C[:, zone].sum(axis=1), total, out=np.zeros(len(C)), where=total > 0)
    m[zone] = 1
    return m


def node_strength(v):
    """Each node's mean FC with the other 245 nodes, from a matrix saved as its upper triangle."""
    M = np.zeros((246, 246))
    M[np.triu_indices(246, 1)] = v
    return (M + M.T).sum(axis=1) / 245


def new_feature(strength, overlap, motorness):
    """lesion_motor_match, lesion_motor_FC and lesion_motor_FC_rel for a group of patients (see
    feature_correlations.py for the step-by-step explanation)."""
    rows = {}
    for patient, s in strength.items():
        touched = (np.nan_to_num(overlap[patient]) > 0).astype(float)
        motor_tissue = touched * motorness
        rows[patient] = {"lesion_motor_match": motor_tissue.sum() / touched.sum(),
                         "lesion_motor_FC": (motor_tissue * s).sum() / motor_tissue.sum()
                         if motor_tissue.sum() > 0 else np.nan}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out["lesion_motor_FC_rel"] = (out["lesion_motor_match"]
                                  * (out["lesion_motor_FC"] - out["lesion_motor_FC"].mean())).fillna(0)
    return out


#%% STEP 1. Data
clin = load_clinical(SCALE)
df = load_df(SCALE, clinical=("AGE", "LESION_VOLUME"))           # EFF, indicator, feature (your feature)
df["ING"] = clin.loc[df.index, f"ING {SCALE}"]
df["ALT"] = clin.loc[df.index, f"ALT {SCALE}"]
graph = pd.read_csv(GRAPH_PATH, index_col="subject").drop(index="healthy", errors="ignore")
GRAPH = list(graph.columns)
df = df.join(graph, how="inner").dropna(subset=["EFF", "ING", "ALT", "AGE", "LESION_VOLUME"] + GRAPH)
constant = [g for g in GRAPH if df[g].std() == 0]                 # the same in every patient: no information
GRAPH = [g for g in GRAPH if g not in constant]

points = MAX_POINTS[SCALE]
df = df[(1 - df["ING"]) * points >= MIN_DEFICIT_POINTS]

names, zones = load_atlas()
overlap = load_overlap()
spf = zones == "SPF"
paracentral = spf & np.array([str(n).startswith(("A4ll", "A1/2/3ll")) for n in names])   # leg area
cohort_nodes = {"SPF_hit": spf, "MCA_like": spf & ~paracentral}
if COHORT != "all":                                               # restrict everything to this cohort
    nodes = cohort_nodes[COHORT]
    df = df[[np.any((np.nan_to_num(overlap[p]) > 0) & nodes) for p in df.index]]

matrices = np.load(MATRICES_PATH)                                 # the general feature, on these patients
df = df[df.index.isin(matrices.files)]
healthy = node_strength(matrices["healthy"]) if MINUS_HEALTHY else 0
strength = {p: node_strength(matrices[p]) - healthy for p in df.index}
df = df.join(new_feature(strength, overlap, motorness_of(MOTOR, names, zones)))
df["score"] = 100 * df["EFF"]                                     # recovery score, %
df["fitter"] = df["EFF"] >= FITTER_THRESHOLD
print(f"STEP 1: {SCALE}, cohort {COHORT}, {len(df)} patients (initial deficit >= {MIN_DEFICIT_POINTS} points): "
      f"{df['fitter'].sum()} fitters, {(~df['fitter']).sum()} non-fitters")
print(f"        general feature: motor {MOTOR}, measure {MEASURE}" + (" minus healthy" if MINUS_HEALTHY else ""))
if constant:
    print(f"        graph measures left out because they are the same in every patient: {', '.join(constant)}")
print(f"        initial deficit, median points: fitters {((1 - df.loc[df['fitter'], 'ING']) * points).median():.1f}, "
      f"non-fitters {((1 - df.loc[~df['fitter'], 'ING']) * points).median():.1f}")

#%% STEP 2. The 70% rule: predicted vs observed increase in points
observed = (df["ALT"] - df["ING"]) * points
predicted = 0.7 * (1 - df["ING"]) * points

plt.figure(1, figsize=(6, 4.5))
plt.clf()
ax = plt.subplot(1, 1, 1)
fit = df["fitter"].to_numpy()
ax.scatter(observed[fit], predicted[fit], marker="+", s=60, color="tab:blue", label="Fitter patients")
ax.scatter(observed[~fit], predicted[~fit], marker="D", s=30, color="tab:red", label="Non-fitter patients")
top = max(observed.max(), predicted.max())
ax.plot([0, top], [0, top], color="deepskyblue", lw=2)
ax.text(0.97 * top, 0.03 * top, "70% recovery rule", color="deepskyblue", ha="right", fontsize=12)
ax.set_xlabel(f"Increase in {SCALE} points observed at discharge")
ax.set_ylabel(f"Increase in {SCALE} points predicted")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()

#%% STEP 3. Spearman correlations with the recovery score, Bonferroni-corrected
tests = {"initial score": df["ING"], "AGE": df["AGE"], "LESION_VOLUME": df["LESION_VOLUME"],
         **{g: df[g] for g in GRAPH}}
rows = {name: stats.spearmanr(values, df["score"]) for name, values in tests.items()}
hit = df["indicator"] == 1                                         # your feature exists only in the subcohort
rows["original feature (SPF-hit subcohort)"] = stats.spearmanr(df.loc[hit, "feature"], df.loc[hit, "score"])


def partial_spearman(x, y, z):
    """Spearman of x and y given z: ranks of all three, z regressed out of x and y, then Pearson (p with n - 3)."""
    rx, ry, rz = stats.rankdata(x), stats.rankdata(y), stats.rankdata(z)
    Z = np.column_stack([np.ones(len(rz)), rz])
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    rho = np.corrcoef(ex, ey)[0, 1]
    dof = len(x) - 3
    return rho, 2 * stats.t.sf(abs(rho) * np.sqrt(dof / (1 - rho**2)), dof)


general = partial_spearman(df["lesion_motor_FC_rel"], df["score"], df["lesion_motor_match"])
rows["general feature (whole cohort, given lesion_motor_match)"] = general
table = pd.DataFrame({"rho": [r[0] for r in rows.values()], "p": [r[1] for r in rows.values()]},
                     index=list(rows))
table["corrected p"] = multipletests(table["p"], method="bonferroni")[1]
print(f"\nSTEP 3: Spearman with the recovery score (Bonferroni over {len(table)} features)")
print(table.round(4).to_string())

label = {"original feature (SPF-hit subcohort)": f"original feature (SPF-hit, n = {hit.sum()})",
         "general feature (whole cohort, given lesion_motor_match)": "general feature (given motor match)"}
colour = ["0.8" if name in GRAPH else "tab:blue" if name.startswith("original")
          else "tab:orange" if name.startswith("general") else "0.5" for name in table.index]
rho = table["rho"].to_numpy()
low, high = min(rho.min(), 0), max(rho.max(), 0)
pad = 0.04 * (high - low)

plt.figure(4, figsize=(11, 5))
plt.clf()
ax = plt.subplot(1, 1, 1)
x = np.arange(len(table))
ax.bar(x, rho, color=colour, width=0.7)
for xi, r, p, cp in zip(x, rho, table["p"], table["corrected p"]):
    mark = "**" if cp < 0.05 else "*" if p < 0.05 else ""
    ax.text(xi, r + pad if r >= 0 else r - pad, mark, ha="center", va="center", fontsize=13)
ax.axhline(0, color="k", lw=0.8)
ax.set_ylim(low - 3 * pad, high + 3 * pad)
ax.set_xticks(x, [label.get(name, name) for name in table.index], rotation=60, ha="right",
              rotation_mode="anchor", fontsize=9)
ax.set_ylabel("Spearman \u03c1 with the recovery score", fontsize=11)
ax.set_title(f"{SCALE}, cohort {COHORT} (N = {len(df)})", fontsize=12, loc="left")
ax.set_title(f"* p < 0.05     ** corrected p < 0.05 (Bonferroni over {len(table)})", fontsize=9, loc="right")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"output/rivier_spearman_{SCALE}_{COHORT}.png", dpi=200)
plt.show()


#%% STEP 4. Nested sets: ridge regression, leave-one-out
def vif_select(X, columns, selectable):
    """Drop the most collinear selectable column until every VIF is <= VIF_MAX (benchmark columns stay)."""
    keep = list(range(X.shape[1]))
    while True:
        exog = np.column_stack([np.ones(len(X)), X[:, keep]])
        with warnings.catch_warnings():                            # near-collinear columns: VIF -> inf
            warnings.simplefilter("ignore")
            vif = np.array([variance_inflation_factor(exog, i + 1) for i in range(len(keep))])
        vif = np.nan_to_num(vif, nan=np.inf)
        candidates = [i for i, k in enumerate(keep) if columns[k] in selectable]
        if not candidates or vif[candidates].max() <= VIF_MAX:
            return keep
        keep.pop(candidates[int(np.argmax(vif[candidates]))])


def loo_ridge(columns, selectable=()):
    X, y = df[columns].to_numpy(float), df["score"].to_numpy(float)
    predictions, kept = np.empty(len(y)), np.zeros(len(columns))
    for i in range(len(y)):
        train = np.arange(len(y)) != i
        scaler = StandardScaler().fit(X[train])
        Xs, xi = scaler.transform(X[train]), scaler.transform(X[[i]])
        keep = vif_select(Xs, columns, selectable) if selectable else list(range(len(columns)))
        kept[keep] += 1
        model = RidgeCV(alphas=ALPHAS).fit(Xs[:, keep], y[train])
        predictions[i] = model.predict(xi[:, keep])[0]
    return predictions, kept / len(y)


SETS = {"Set 1: age + initial score": (["AGE", "ING"], ()),
        "Set 2: + lesion volume": (["AGE", "ING", "LESION_VOLUME"], ()),
        f"Set 5: Set 2 + graph measures ({GRAPH_SOURCE})": (["AGE", "ING", "LESION_VOLUME"] + GRAPH, tuple(GRAPH)),
        "Set 6: Set 2 + original feature": (["AGE", "ING", "LESION_VOLUME", "feature"]
                                            + (["indicator"] if COHORT == "all" else []), ()),
        "Set 7: Set 2 + general feature": (["AGE", "ING", "LESION_VOLUME", "lesion_motor_match",
                                            "lesion_motor_FC_rel"], ())}

y = df["score"].to_numpy(float)
results = {}
print("\nSTEP 4: leave-one-out, ridge (standardization, VIF and penalty inside each fold)")
for name, (columns, selectable) in SETS.items():
    pred, kept = loo_ridge(columns, selectable)
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    r = np.corrcoef(pred, y)[0, 1]
    results[name] = pred
    print(f"        {name}: leave-one-out R2 = {r2:+.3f}, r(predicted, observed) = {r:+.2f}")
    if selectable:
        often = [f"{c} {k:.0%}" for c, k in zip(columns, kept) if c in selectable and k > 0]
        print(f"            graph measures kept by VIF (share of folds): {', '.join(often)}")

plt.figure(2, figsize=(15, 3.5))
plt.clf()
for k, (name, pred) in enumerate(results.items()):
    ax = plt.subplot(1, len(results), k + 1)
    ax.scatter(y[fit], pred[fit], marker="+", s=40, color="tab:blue")
    ax.scatter(y[~fit], pred[~fit], marker="D", s=15, color="tab:red")
    lims = [min(y.min(), pred.min()), max(y.max(), pred.max())]
    ax.plot(lims, lims, "k-", lw=0.8)
    ax.axvline(100 * FITTER_THRESHOLD, color="0.6", ls="--", lw=0.8)
    ax.axhline(100 * FITTER_THRESHOLD, color="0.6", ls="--", lw=0.8)
    ax.set_title(name, fontsize=9)
    ax.set_xlabel("observed recovery score (%)", fontsize=8)
    ax.set_ylabel("predicted, left out (%)", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()

#%% STEP 5. Fitters vs non-fitters from the left-out predictions
print(f"\nSTEP 5: predicted score < {100 * FITTER_THRESHOLD:.0f}% = predicted non-fitter (positive class)")
truth = ~df["fitter"].to_numpy()
for name, pred in results.items():
    call = pred < 100 * FITTER_THRESHOLD
    tp, tn = np.sum(call & truth), np.sum(~call & ~truth)
    fp, fn = np.sum(call & ~truth), np.sum(~call & truth)
    ratio = lambda a, b: a / (a + b) if a + b else np.nan
    print(f"        {name}: sensitivity {ratio(tp, fn):.2f}, specificity {ratio(tn, fp):.2f}, "
          f"PPV {ratio(tp, fp):.2f}, NPV {ratio(tn, fn):.2f}")

#%% STEP 6. Summary figure (for slides)
short = {"Set 1": "age +\ninitial score", "Set 2": "+ lesion\nvolume", "Set 5": f"+ graph\nmeasures ({GRAPH_SOURCE})",
         "Set 6": "+ original\nfeature", "Set 7": "+ general\nfeature"}
colours = {"Set 1": "0.6", "Set 2": "0.6", "Set 5": "0.8", "Set 6": "tab:blue", "Set 7": "tab:orange"}
keys = [name.split(":")[0] for name in results]
preds = dict(zip(keys, results.values()))


def r2(observed, predicted):
    return 1 - np.sum((observed - predicted) ** 2) / np.sum((observed - observed.mean()) ** 2)


rng = np.random.default_rng(0)
resamples = [rng.integers(0, len(y), len(y)) for _ in range(N_BOOT)]
est = {k: r2(y, preds[k]) for k in keys}
boot = {k: np.array([r2(y[b], preds[k][b]) for b in resamples]) for k in keys}
gain_keys = [k for k in keys if k not in ("Set 1", "Set 2")]
gain = {k: est[k] - est["Set 2"] for k in gain_keys}
gain_boot = {k: boot[k] - boot["Set 2"] for k in gain_keys}

print("\nSTEP 6: leave-one-out R2 with 95% bootstrap intervals")
for k in keys:
    lo, hi = np.percentile(boot[k], [2.5, 97.5])
    extra = ""
    if k in gain:
        glo, ghi = np.percentile(gain_boot[k], [2.5, 97.5])
        extra = f";  change from Set 2 = {gain[k]:+.3f} [{glo:+.3f}, {ghi:+.3f}]"
    print(f"        {k}: R2 = {est[k]:+.3f} [{lo:+.3f}, {hi:+.3f}]{extra}")

plt.figure(3, figsize=(12, 4.8))
plt.clf()
for panel, (title, ks, values, samples) in enumerate([
        (f"A. Leave-one-out R\u00b2, {SCALE}, cohort {COHORT} (N = {len(y)})", keys, est, boot),
        ("B. Change from Set 2 (age + initial score + lesion volume)", gain_keys, gain, gain_boot)]):
    ax = plt.subplot(1, 2, panel + 1)
    x = np.arange(len(ks))
    v = np.array([values[k] for k in ks])
    lo, hi = np.array([np.percentile(samples[k], [2.5, 97.5]) for k in ks]).T
    ax.bar(x, v, color=[colours[k] for k in ks], width=0.65)
    # the interval is drawn as it is (lo to hi): the estimate can sit outside it (a model that predicts
    # the mean is the best case of its own bootstrap), so error bars measured from the estimate would go negative
    ax.errorbar(x, (lo + hi) / 2, yerr=(hi - lo) / 2, fmt="none", ecolor="k", capsize=4, lw=1)
    bottom, top = min(lo.min(), 0), max(hi.max(), 0)
    span = top - bottom
    for xi, vi, hi_i, lo_i in zip(x, v, hi, lo):
        ax.text(xi, hi_i + 0.03 * span if vi >= 0 else lo_i - 0.03 * span, f"{vi:+.3f}",
                ha="center", va="bottom" if vi >= 0 else "top", fontsize=11)
    ax.set_ylim(bottom - (0.18 * span if bottom < 0 else 0), top + 0.15 * span)
    ax.set_ylabel("R\u00b2" if panel == 0 else "change in R\u00b2", fontsize=11)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x, [short[k] for k in ks], fontsize=11)
    ax.set_title(title, fontsize=12, loc="left")
    ax.tick_params(axis="y", labelsize=11)
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"output/rivier_summary_{SCALE}_{COHORT}.png", dpi=200)
plt.show()