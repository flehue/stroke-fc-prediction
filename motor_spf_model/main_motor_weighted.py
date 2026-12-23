"""
main_motor_weighted.py: one feature that every patient has. The FC of the lesioned tissue, each lesioned node
counted by how motor it is.

THE MODEL (ordinary linear regression, fitted once on all patients)
    main model:      OUT = b0 + b1 * mu + b2 * G
    adjusted model:  OUT = b0 + b1 * mu + b2 * G + b3 * SEX + b4 * AGE + b5 * LESION_VOLUME   (supplement)
    with, for each patient, sums over the 246 nodes:
        mu  = sum(a * m) / sum(a)               how motor the lesion is
        F_w = sum(a * m * S) / sum(a * m)       FC of the lesion's motor-relevant tissue
        G   = mu * (F_w - mean of F_w)          motor-weighted FC of the lesion, centred
    A lesion far from motor tissue gets G near 0; one partly in it gets part of its FC; one inside it gets all.
    This is the continuous version of the old model, EFF = b0 + b1 * indicator + b2 * indicator * (F - mean F):
    mu replaces the indicator and F_w replaces the intersection mean. (Uncentred, G = mu * F_w is almost a copy
    of mu; centring gives exactly the same b, t and p for G and only makes b1 readable.)

THE PIECES (each chosen in SETTINGS)
    a_i  how much node i belongs to the lesion (LESION):
           "binary"  1 if lesioned (overlap > 0), else 0
           "overlap" the share of the lesion that falls in node i
    m_i  how motor node i is (MOTOR):
           "neurosynth"      the Neurosynth "motor" association map, mean per node, negatives at 0, max 1
                             (neurosynth_motor_map.py), used as is. Note: the map is left-lateralized (most motor
                             studies use the right hand), so right-hemisphere nodes get somewhat lower values
           a zone name       e.g. "SPF": 1 in the zone; elsewhere the fraction of the node's healthy-SC
                             connections that go to the zone
    S_i  the FC of node i in the patient's simulation (STRENGTH), from the MEASURE matrices:
           "all"     its FC with the whole brain (the good old node strength): sum_{j != i} FC_ij / 245
           "motor"   its FC with motor tissue: sum_{j != i} m_j * FC_ij / sum_{j != i} m_j
    OUT  the outcome (OUTCOME):
           "EFF"     effectiveness, (ALT - ING) / (1 - ING)
           "ALT"     the discharge score, with the admission score ING added to every model (b of G is then the
                     same as for the change ALT - ING adjusted for ING; in normalized units, x42 for NIHSS points)
           Both use the same patients (those with an effectiveness).
    E    (SECOND, optional) another node measure H built exactly like G, E = mu * (H_w - mean H_w), added to
         every model. Read as a decomposition: does b of G survive with E in? (printed with and without E)

WHAT IS REPORTED
    b of G with its 95% CI and p; the partial r of G; the in-sample R2 with and without G; and a permutation p
    (Freedman-Lane, because G and mu are correlated): shuffle what the model without G leaves unexplained, add it
    back, refit, N_SHUFFLES times, and count how often |t| of G is at least as large as the real one.
    Also: how close F_w is to the old intersection feature (mean node strength over lesioned SPF nodes).
    DROP_WORSENED = True leaves out the patients whose score got worse. That selects on the outcome, so it is only
    a robustness check, reported next to the result on all patients.

Choose the settings before running and report the result whatever it is.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib import pyplot as plt
from scipy.io import loadmat
from sys import path;path.append("../")
from data_utils import load_atlas, load_clinical, load_nodal, load_overlap

pd.set_option("display.width", 200)

#SETTINGS: what to test
SCALE = "NIHSS"        # "NIHSS" or "BARTHEL"
OUTCOME = "ALT"        # "EFF" effectiveness, or "ALT" discharge score adjusted for the admission score
MEASURE = "env"        # which FC matrices: "env", "plv" or "cos"
MOTOR = "neurosynth"   # how motor each node is: "neurosynth" (the meta-analytic map) or a zone name such as "SPF"
LESION = "overlap"      # each lesioned node counts 1 ("binary") or by its share of the lesion ("overlap")
STRENGTH = "all"       # each node's FC with the whole brain ("all") or with motor tissue ("motor")
SECOND = None#"wasserstein_allsubs"          # e.g. "entropy_allsubs": another node measure built like G; None to skip
CLINICAL = ["SEX", "AGE", "LESION_VOLUME"]   # covariates of the adjusted model; [] to fit the main model only
DROP_WORSENED = True  # robustness check: drop patients whose score got worse (ALT < ING, i.e. EFF < 0)
N_SHUFFLES = 500

# files
MATRICES_PATH = f"../input_data/fc_matrices_{MEASURE}.npz"   # from save_fc_matrices.py
NEUROSYNTH_PATH = "../input_data/m_neurosynth_motor.npy"     # from neurosynth_motor_map.py
HEALTHY_SC_PATH = "../input_data/ANTONIO_20regiones_DET_PROB.mat"

#%% STEP 1. How motor each node is (m)
names, zones = load_atlas()
spf = zones == "SPF"                              # only for the comparison with the old intersection feature
if MOTOR == "neurosynth":
    m = np.load(NEUROSYNTH_PATH).astype(float)
else:
    zone = zones == MOTOR
    assert zone.any(), f"no nodes in zone {MOTOR}"
    C = loadmat(HEALTHY_SC_PATH)["Cprob"].astype(float)
    np.fill_diagonal(C, 0)
    total = C.sum(axis=1)
    m = np.divide(C[:, zone].sum(axis=1), total, out=np.zeros(len(C)), where=total > 0)
    m[zone] = 1

top = np.argsort(m)[::-1][:15]
print(f"STEP 1: m = {MOTOR}, top nodes:")
print("        " + ", ".join(f"{names[i]} ({zones[i]}) {m[i]:.2f}" for i in top))

plt.figure(1, figsize=(10, 3))
plt.clf()
ax = plt.subplot(1, 1, 1)
order = np.argsort(m)[::-1]
ax.bar(range(len(m)), m[order], color=np.where(spf[order], "k", "0.6"), width=1)
ax.set_xlabel("nodes, sorted (black = SPF)")
ax.set_ylabel(f"m ({MOTOR})")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()

#%% STEP 2. mu and G for every patient
clin = load_clinical(SCALE)
overlap = load_overlap()
second = load_nodal(SECOND) if SECOND else None


def unpack(v, n=246):
    """Full symmetric matrix from its upper triangle, diagonal 0 (as saved by save_fc_matrices.py)."""
    M = np.zeros((n, n))
    M[np.triu_indices(n, 1)] = v
    return M + M.T


matrices = np.load(MATRICES_PATH)
node_strength, S = {}, {}
for p in matrices.files:
    if p == "healthy":
        continue
    M = unpack(matrices[p].astype(float))                      # diagonal is 0, so j = i drops out of the sums
    node_strength[p] = M.sum(axis=1) / (len(M) - 1)            # FC with the whole brain
    S[p] = node_strength[p] if STRENGTH == "all" else M @ m / (m.sum() - m)   # or with motor tissue

rows = {}
for patient in overlap:
    if patient not in clin.index or patient not in S or not np.isfinite(clin.loc[patient, "EFF"]):
        continue
    if SECOND and patient not in second:
        continue
    lesioned = np.nan_to_num(overlap[patient]) > 0
    a = lesioned.astype(float) if LESION == "binary" else np.nan_to_num(overlap[patient])
    if a.sum() == 0:
        continue
    am = (a * m).sum()
    old_nodes = lesioned & spf
    rows[patient] = {"EFF": clin.loc[patient, "EFF"],
                     "ING": clin.loc[patient, f"ING {SCALE}"], "ALT": clin.loc[patient, f"ALT {SCALE}"],
                     "mu": am / a.sum(),
                     "F_w": (a * m * S[patient]).sum() / am if am > 0 else np.nan,
                     "old_feature": node_strength[patient][old_nodes].mean() if old_nodes.any() else np.nan,
                     "H_w": (a * m * second[patient]).sum() / am if SECOND and am > 0 else np.nan,
                     **{c: clin.loc[patient, c] for c in CLINICAL}}
df = pd.DataFrame.from_dict(rows, orient="index").dropna(subset=["EFF", "ING", "ALT", "mu"] + CLINICAL)
if DROP_WORSENED:                                 # selects on the outcome: report next to the full-cohort result
    worse = df["ALT"] < df["ING"]
    print(f"DROP_WORSENED: {worse.sum()} patients got worse and are left out: {', '.join(df.index[worse])}")
    df = df[~worse]
df["G"] = (df["mu"] * (df["F_w"] - df["F_w"].mean())).fillna(0)   # no motor tissue hit: G = 0
if SECOND:
    df["E"] = (df["mu"] * (df["H_w"] - df["H_w"].mean())).fillna(0)

old = df["old_feature"].notna()
print(f"STEP 2: {SCALE}, {len(df)} patients | outcome {OUTCOME} | measure {MEASURE} | motor {MOTOR} | "
      f"lesion {LESION} | strength {STRENGTH}")
print(f"        r(mu, G) = {np.corrcoef(df['mu'], df['G'])[0, 1]:.2f};  "
      f"r(F_w, old intersection feature) in the {old.sum()} with SPF nodes hit = "
      f"{np.corrcoef(df.loc[old, 'F_w'], df.loc[old, 'old_feature'])[0, 1]:.2f}")
if SECOND:
    print(f"        second measure {SECOND}: r(G, E) = {np.corrcoef(df['G'], df['E'])[0, 1]:.2f}")

BASE = ["ING"] if OUTCOME == "ALT" else []
FEATURES = ["mu", "G"] + (["E"] if SECOND else [])
MODELS = {"main": BASE + FEATURES}
if CLINICAL:
    MODELS["adjusted"] = BASE + FEATURES + CLINICAL


#%% STEP 3. Fit the models
def formula(terms):
    return f"{OUTCOME} ~ " + " + ".join(terms)


def freedman_lane_p(terms):
    """Two-sided permutation p for G, with mu (and covariates) kept in the model."""
    reduced = smf.ols(formula([t for t in terms if t != "G"]), data=df).fit()
    t_real = smf.ols(formula(terms), data=df).fit().tvalues["G"]
    rng = np.random.default_rng(0)
    null = np.empty(N_SHUFFLES)
    for k in range(N_SHUFFLES):
        shuffled = df.assign(**{OUTCOME: reduced.fittedvalues + rng.permutation(reduced.resid.to_numpy())})
        null[k] = smf.ols(formula(terms), data=shuffled).fit().tvalues["G"]
    return (1 + np.sum(np.abs(null) >= abs(t_real))) / (1 + N_SHUFFLES), null


fits, results = {}, {}
for name, terms in MODELS.items():
    full = smf.ols(formula(terms), data=df).fit()
    baseline = smf.ols(formula([t for t in terms if t != "G"]), data=df).fit()
    t = full.tvalues["G"]
    p_perm, null = freedman_lane_p(terms)
    fits[name] = full
    results[name] = {"partial_r": t / np.sqrt(t**2 + full.df_resid), "p": full.pvalues["G"], "p_perm": p_perm,
                     "null": null, "t": t, "r2": full.rsquared, "r2_base": baseline.rsquared,
                     "r2_gain": full.rsquared - baseline.rsquared}
    table = pd.DataFrame({"b": full.params, "CI low": full.conf_int()[0], "CI high": full.conf_int()[1],
                          "p": full.pvalues}).round(4)
    print(f"\nSTEP 3: {name} model   {formula(terms)}")
    print(table)
    r = results[name]
    print(f"        G: partial r = {r['partial_r']:+.2f}, p = {r['p']:.4f}, permutation p = {r['p_perm']:.4f}, "
          f"in-sample R2 gain = {r['r2_gain']:+.3f}")
    print(f"        in-sample R2 = {r['r2']:.3f} (without G: {r['r2_base']:.3f})")
    if SECOND:
        no_e = smf.ols(formula([t for t in terms if t != "E"]), data=df).fit()
        t_e = full.tvalues["E"]
        print(f"        decomposition: b of G without E = {no_e.params['G']:.4f} (p = {no_e.pvalues['G']:.4f}), "
              f"with E = {full.params['G']:.4f} (p = {full.pvalues['G']:.4f})")
        print(f"        E: b = {full.params['E']:.4f}, partial r = {t_e / np.sqrt(t_e**2 + full.df_resid):+.2f}, "
              f"p = {full.pvalues['E']:.4f}")


#%% STEP 4. Pictures
def leftover(column, others):
    """What is left of a column after a linear regression on the other terms."""
    return smf.ols(f"{column} ~ " + " + ".join(others), data=df).fit().resid


# 1. the outcome against G, both adjusted for the other terms, plus their means so they stay in their own units
plt.figure(2, figsize=(9, 4))
plt.clf()
for i, (name, terms) in enumerate(MODELS.items()):
    others = [t for t in terms if t != "G"]
    x = leftover("G", others) + df["G"].mean()
    y = leftover(OUTCOME, others) + df[OUTCOME].mean()
    ax = plt.subplot(1, 2, i + 1)
    ax.scatter(x, y, s=12, alpha=0.7)
    line = np.linspace(x.min(), x.max(), 2)
    ax.plot(line, y.mean() + fits[name].params["G"] * (line - x.mean()), "k-")
    r = results[name]
    ax.set_title(f"{name}: partial r = {r['partial_r']:+.2f}, permutation p = {r['p_perm']:.4f}", fontsize=9)
    ax.set_xlabel("G, adjusted for " + ", ".join(others))
    ax.set_ylabel(f"{OUTCOME} {SCALE}, adjusted")
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()

# 2. the real t of G against the t that shuffling produces (main model)
plt.figure(3, figsize=(5, 3.5))
plt.clf()
ax = plt.subplot(1, 1, 1)
ax.hist(results["main"]["null"], 40, color="0.7")
ax.axvline(results["main"]["t"], color="k")
ax.set_xlabel("t of G (grey: shuffled, black: real)")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()