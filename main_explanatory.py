"""
main_explanatory.py: does FC node strength at the lesioned motor-zone nodes go with recovery (effectiveness)?

THE MODEL (ordinary linear regression, fitted once on all patients)
    main model:      EFF = b0 + b1 * indicator + b2 * feature
    adjusted model:  EFF = b0 + b1 * indicator + b2 * feature + b3 * SEX + b4 * AGE + b5 * LESION_VOLUME   (supplement)
    indicator = 1 if the lesion touches at least one motor-zone node, else 0
    feature   = mean FC node strength (5-15 Hz) over those lesioned motor-zone nodes (0 if there are none)
    For regions other than the intersection every patient has the feature, so the indicator is dropped.
    How the table is built: data_utils.load_df.

WHAT IS REPORTED
    Effect size: the (partial) correlation of the feature with EFF among the patients who have the feature
    (the same model fitted on them alone, without the indicator).
    Test, on the full cohort: b of the feature with its 95% CI and p, the in-sample R2 it adds over the baseline
    (the same model without the feature), and a permutation p: shuffle the feature among the patients who have
    it, refit, N_SHUFFLES times, and count how often |t| is at least as large as the real one.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib import pyplot as plt

from data_utils import load_df

#SETTINGS
SCALE = "NIHSS"             # "NIHSS" or "BARTHEL"
FEATURE = "phasecheck_env"  # file in input_data/ (here: FC node strength, 5-15 Hz)
REGION = "lesion"     # "lesion", "intersection" (lesion AND zone), "zone", "mirror" or "contralesion"
ZONE = "SPF"                # the motor zone in the atlas (precentral gyrus + paracentral lobule)
CLINICAL = ["SEX", "AGE", "LESION_VOLUME"]   # only in the adjusted model
# CLINICAL = []
N_SHUFFLES = 2000           # how many shuffles for the permutation p-value

#%% STEP 1. The data: one row per patient (EFF, indicator, feature, clinical)
df = load_df(SCALE, FEATURE, REGION, ZONE, CLINICAL)
if REGION == "intersection":
    TERMS = ["indicator", "feature"]
else:
    df = df[df["indicator"] == 1]                  # without nodes in the region there is no feature value
    TERMS = ["feature"]
with_feature = df["indicator"] == 1
print(f"STEP 1: {SCALE}, {len(df)} patients, feature is {FEATURE} in region {REGION}, {with_feature.sum()} of them have it")

MODELS = {"main": TERMS, "adjusted": TERMS + CLINICAL}


#%% STEP 2. Fit the models on all patients
def formula(terms):
    return "EFF ~ " + " + ".join(terms) if terms else "EFF ~ 1"


def permutation_p(terms):
    """Two-sided: shuffle the feature among the patients who have it, refit, compare |t| with the real one."""
    rng = np.random.default_rng(0)
    t_real = smf.ols(formula(terms), data=df).fit().tvalues["feature"]
    null = []
    for k in range(N_SHUFFLES):
        shuffled = df.copy()
        shuffled.loc[with_feature, "feature"] = rng.permutation(df.loc[with_feature, "feature"].to_numpy())
        null.append(smf.ols(formula(terms), data=shuffled).fit().tvalues["feature"])
    null = np.array(null)
    return (1 + np.sum(np.abs(null) >= abs(t_real))) / (1 + N_SHUFFLES), null


fits, results = {}, {}
for name, terms in MODELS.items():
    full = smf.ols(formula(terms), data=df).fit()
    baseline = smf.ols(formula([term for term in terms if term != "feature"]), data=df).fit()
    t = full.tvalues["feature"]
    p_perm, null = permutation_p(terms)
    # effect size where the feature exists: the same model on those patients alone (no indicator needed)
    within = smf.ols(formula([term for term in terms if term != "indicator"]), data=df[with_feature]).fit()
    t_within = within.tvalues["feature"]
    fits[name] = full
    results[name] = {"r_within": t_within / np.sqrt(t_within**2 + within.df_resid),
                     "partial_r": t / np.sqrt(t**2 + full.df_resid), "p": full.pvalues["feature"],
                     "p_perm": p_perm, "null": null, "t": t, "r2_gain": full.rsquared - baseline.rsquared}
    table = pd.DataFrame({"b": full.params, "CI low": full.conf_int()[0], "CI high": full.conf_int()[1],
                          "p": full.pvalues}).round(4)
    print(f"\nSTEP 2: {name} model   {formula(terms)}")
    print(table)
    r = results[name]
    print(f"        feature, in the {with_feature.sum()} who have it: r = {r['r_within']:+.2f}")
    print(f"        feature, full cohort: partial r = {r['partial_r']:+.2f}, p = {r['p']:.4f}, "
          f"permutation p = {r['p_perm']:.4f}, in-sample R2 gain = {r['r2_gain']:+.3f}")


#%% STEP 3. Pictures

# 1. the partial correlation, in the patients who have the feature: what is left of EFF and of the feature after
#    the other terms, plus their average, so both stay in their original units (with only the indicator as the
#    other term, this is exactly the raw EFF; with covariates, a few points can fall slightly outside 0-1)
def leftover(column, others):
    """What is left of a column after a linear regression on the other terms (fitted on all patients)."""
    return smf.ols(f"{column} ~ " + (" + ".join(others) if others else "1"), data=df).fit().resid


plt.figure(1, figsize=(9, 4))
plt.clf()
for i, (name, terms) in enumerate(MODELS.items()):
    others = [term for term in terms if term != "feature"]
    x = leftover("feature", others)[with_feature] + df.loc[with_feature, "feature"].mean()
    y = leftover("EFF", others)[with_feature] + df.loc[with_feature, "EFF"].mean()
    ax = plt.subplot(1, 2, i + 1)
    ax.scatter(x, y, s=12, alpha=0.7)
    line = np.linspace(x.min(), x.max(), 2)
    ax.plot(line, y.mean() + fits[name].params["feature"] * (line - x.mean()), "k-")
    r = results[name]
    ax.set_title(f"{name}: r = {r['r_within']:+.2f} (N = {with_feature.sum()}), permutation p = {r['p_perm']:.4f}",
                 fontsize=9)
    adjusted_for = [term for term in others if term != "indicator"]
    ax.set_xlabel("feature" + (" (adjusted)" if adjusted_for else ""))
    ax.set_ylabel(f"EFF {SCALE}" + (", adjusted for " + ", ".join(adjusted_for) if adjusted_for else ""))
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()

# 2. coefficients of the adjusted model, continuous variables per 2 SD (Gelman 2008), so a low-to-high change
#    compares with a 0 -> 1 switch; the feature's SD is taken among the patients who have it
model = fits["adjusted"]
two_sd = {"AGE": 2 * df["AGE"].std(), "LESION_VOLUME": 2 * df["LESION_VOLUME"].std(),
          "feature": 2 * df.loc[with_feature, "feature"].std()}
names = MODELS["adjusted"]
factor = np.array([two_sd.get(name, 1) for name in names])
b = model.params[names].to_numpy() * factor
ci = model.conf_int().loc[names].to_numpy() * factor[:, None]

plt.figure(2, figsize=(5, 3.5))
plt.clf()
ax = plt.subplot(1, 1, 1)
ax.errorbar(b, range(len(names)), xerr=[b - ci[:, 0], ci[:, 1] - b], fmt="o", color="k", capsize=3)
ax.axvline(0, color="0.6", lw=0.8)
ax.set_yticks(range(len(names)), names)
ax.invert_yaxis()
ax.set_xlabel(f"change in EFF {SCALE} (continuous variables per 2 SD)")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()

# 3. the real t against the t that shuffling produces (main model)
plt.figure(3, figsize=(6, 4))
plt.clf()
ax = plt.subplot(1, 1, 1)
ax.hist(results["main"]["null"], bins=40, color="0.75", label="t with the feature shuffled (luck)")
ax.axvline(results["main"]["t"], color="tab:red", lw=2,
           label=f"real t = {results['main']['t']:.2f} (permutation p = {results['main']['p_perm']:.4f})")
ax.set_xlabel("t of the feature")
ax.set_ylabel("number of shuffles")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()