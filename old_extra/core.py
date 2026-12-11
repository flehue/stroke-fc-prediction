"""
core.py: the shared plumbing of the stroke scripts. No question is answered here; every numbered script asks one.

    import core

    clin  = core.load_clinical()                                   # one row per patient: scales, age, sex, volume
    les   = core.load_lesions()                                    # overlap of every node, lesion side
    fc, fc_healthy = core.load_fc_ns()                             # FC node strength (old simulations, 5-15 Hz)
    feat  = core.region_feature(fc, fc_healthy, les, region="lesion", zone="SPF", kind="raw", name="fc")
    table = clin.join(feat, how="inner")
    res   = core.test_feature(table, outcome="EFF NIHSS", baseline=[], indicators=["has_fc"], features=["fc"])

RAW VALUES ONLY: nothing is ranked or transformed, neither the outcome nor the predictors. The only operation on
the predictors is the standardization inside PartialRidge (needed because the ridge penalty depends on scale).

SECTIONS
    1. Settings
    2. Atlas            labels, zone of each node, hemisphere, mirror node
    3. Clinical         admission (ING), discharge (ALT) and effectiveness (EFF) of every scale; age, sex, volume
    4. Lesions          overlap of every node, lesioned nodes, lesion side
    5. Node values      FC node strength, SC node strength, any other per-node feature (spectral ones)
    6. Regions          which nodes of a patient to average over (lesion, mirror, contra, ...; optionally in a zone)
    7. Model            PartialRidge: baseline unpenalized, tested features ridge-penalized
    8. Evaluation       repeated 10-fold predictions, out-of-sample R2 and error, permutation p, partial Pearson
    9. test_feature     everything in 8, for one feature set, in one call
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, cross_val_predict

# ═════════════════════════════════════════════════════════════════════════════════
# 1. Settings
# ═════════════════════════════════════════════════════════════════════════════════
BASE_DIR = os.environ.get("STROKE_BASE_DIR",
                          r"C:\Users\flehu\OneDrive\Escritorio\postdocs\wael_post\fernando_stroke\data")
ATLAS_DIR = os.path.join(BASE_DIR, "atlas")
FEATURES_DIR = os.path.join(BASE_DIR, "processed/features/functional_features")
CLINICAL_FILE = os.path.join(BASE_DIR, "processed/normalized_scales_antonio_rehab.csv")
OVERLAP_FILE = os.path.join(BASE_DIR, "raw/lesion_overlaps_rois.csv")
FC_FILE = os.path.join(FEATURES_DIR, "lesioned_FCs_twobands_and_broad.npz")   # old single-seed simulations
FC_BAND = 1                                   # index in FC_FILE: 0 = 0.5-45 Hz, 1 = 5-15 Hz, 2 = 15-45 Hz
SC_FILE = os.path.join(BASE_DIR, "processed/aligned_lesioned_SCs.npz")
HEALTHY_SC_MAT, HEALTHY_SC_VAR = os.path.join(BASE_DIR, "raw/ANTONIO_20regiones_DET_PROB.mat"), "Cprob"

EXCLUDE = ["sub-074"]                         # left out of everything
SCALES = ("NIHSS", "BARTHEL", "DEAMB", "C TRONC", "PFEIFFER", "FOIS")
AFF_TH = 0.0                                  # a node is lesioned if its overlap is > AFF_TH

ALPHAS = np.logspace(-2, 4, 40)               # ridge penalties tried
N_SPLITS, N_REPEATS, SEED = 10, 20, 3         # repeated 10-fold cross-validation (as in the previous pipeline)
N_PERM = 200                                  # shuffles for the permutation p (use 1000 for final numbers)
N_JOBS = -1                                   # cores for the shuffles

# ═════════════════════════════════════════════════════════════════════════════════
# 2. Atlas
# ═════════════════════════════════════════════════════════════════════════════════
LABELS = pd.read_csv(os.path.join(ATLAS_DIR, "BN_Atlas_246_LUT.txt"), sep=r"\s+", header=None,
                     names=["label", "name", "R", "G", "B", "alpha"])["name"][1:].to_numpy().astype(str)
N_NODES = len(LABELS)
ZONE_OF = pd.read_csv(os.path.join(ATLAS_DIR, "BN_Atlas_246_LUT_with_size.csv"))["Region_alter"].to_numpy()
IS_LEFT = np.array([lab.endswith("_L") for lab in LABELS])
if not (IS_LEFT.any() and all(lab.endswith(("_L", "_R")) for lab in LABELS)):
    IS_LEFT = np.arange(N_NODES) % 2 == 0     # Brainnetome order: left, right, left, right ...
_index_of = {lab: i for i, lab in enumerate(LABELS)}
MIRROR = np.array([_index_of.get(lab[:-2] + ("_R" if lab.endswith("_L") else "_L"), i ^ 1)
                   for i, lab in enumerate(LABELS)])  # the same region in the other hemisphere


def zone_mask(zones):
    """True for the nodes of one zone (a string) or of several (a list), by Region_alter."""
    return np.isin(ZONE_OF, [zones] if isinstance(zones, str) else list(zones))


# ═════════════════════════════════════════════════════════════════════════════════
# 3. Clinical
# ═════════════════════════════════════════════════════════════════════════════════
def load_clinical():
    """One row per patient (index = subject). For every scale with admission and discharge columns, adds
        EFF <scale> = (ALT - ING) / (1 - ING): the fraction of what could be recovered that was recovered;
                      undefined (NaN) at ceiling (ING = 1)
    SEX coded M = 0, F = 1. Subjects in EXCLUDE are dropped."""
    df = pd.read_csv(CLINICAL_FILE).set_index("BIDS")
    df = df.drop(index=[s for s in EXCLUDE if s in df.index])
    if "SEX" in df and not pd.api.types.is_numeric_dtype(df["SEX"]):
        df["SEX"] = df["SEX"].map({"M": 0, "F": 1})
    for sc in SCALES:
        if f"ING {sc}" in df and f"ALT {sc}" in df:
            ing, alt = df[f"ING {sc}"], df[f"ALT {sc}"]
            df[f"EFF {sc}"] = ((alt - ing) / (1 - ing)).where(ing < 1)
    return df


def outcome_and_baseline(scale, kind):
    """The outcome column and the unpenalized clinical baseline for one scale:
        "effectiveness"  EFF <scale>, no clinical baseline (admission is already inside the definition)
        "discharge"      ALT <scale>, with ING <scale>
        "admission"      ING <scale>, with LESION_VOLUME (acute severity beyond lesion size)"""
    return {"effectiveness": (f"EFF {scale}", []),
            "discharge": (f"ALT {scale}", [f"ING {scale}"]),
            "admission": (f"ING {scale}", ["LESION_VOLUME"])}[kind]


# ═════════════════════════════════════════════════════════════════════════════════
# 4. Lesions
# ═════════════════════════════════════════════════════════════════════════════════
def load_lesions():
    """Overlap of every node (DataFrame subject x 246, missing = 0), and lesion side per subject
    (side_R = 1 if the summed overlap is larger in the right hemisphere)."""
    ov = pd.read_csv(OVERLAP_FILE).set_index("Lesion")[LABELS].fillna(0.0)
    ov = ov.drop(index=[s for s in ["hand_mask"] + EXCLUDE if s in ov.index])
    side_R = (ov.loc[:, ~IS_LEFT].sum(axis=1) > ov.loc[:, IS_LEFT].sum(axis=1)).astype(float)
    return {"overlap": ov, "lesioned": ov > AFF_TH, "side_R": side_R}


# ═════════════════════════════════════════════════════════════════════════════════
# 5. Node values: one value per patient and node (DataFrame subject x 246), plus the healthy vector
# ═════════════════════════════════════════════════════════════════════════════════
def node_strength(W):
    """Row sum of a connectivity matrix without its diagonal."""
    W = np.asarray(W, float)
    return W.sum(axis=1) - np.diag(W)


def load_fc_ns(band=FC_BAND):
    """FC node strength of every patient and of the healthy simulation (old single-seed simulations)."""
    fcs = np.load(FC_FILE)
    ns = {k: node_strength(fcs[k][band]) for k in fcs.files if k != "bands"}
    healthy = ns.pop("healthy")
    return pd.DataFrame(ns, index=LABELS).T, healthy


def load_sc_ns():
    """SC node strength of every patient's lesioned connectome and of the healthy one."""
    scs = np.load(SC_FILE)
    if "healthy" in scs.files:
        healthy = node_strength(scs["healthy"])
    else:
        from scipy.io import loadmat
        healthy = node_strength(loadmat(HEALTHY_SC_MAT)[HEALTHY_SC_VAR])
    ns = {k: node_strength(scs[k]) for k in scs.files if k.startswith("sub-")}
    return pd.DataFrame(ns, index=LABELS).T, healthy


def load_nodal(fname):
    """Any other per-node feature in FEATURES_DIR, e.g. the spectral ones:
        .npz  one vector per subject (key 'sub-XXX...') and one 'healthy' vector -> (values, healthy)
        .csv  one row per subject, already measured against healthy (e.g. Jensen-Shannon distance) -> (values, None)"""
    path = os.path.join(FEATURES_DIR, fname)
    if fname.endswith(".npz"):
        arr = np.load(path)
        healthy, per_sub = None, {}
        for key in arr.files:
            v = np.asarray(arr[key], float).ravel()
            if "healthy" in key.lower():
                healthy = v
            elif key.startswith("sub-"):
                per_sub[key.split("_")[0]] = v
        assert healthy is not None, f"no healthy entry in {fname}"
        return pd.DataFrame(per_sub, index=LABELS).T, healthy
    df = pd.read_csv(path, index_col=0)[list(LABELS)]
    df = df[~df.index.astype(str).str.lower().str.contains("healthy")]
    df.index = [str(i).split("_")[0] for i in df.index]
    return df.astype(float), None


# ═════════════════════════════════════════════════════════════════════════════════
# 6. Regions: which nodes of a patient to average over
# ═════════════════════════════════════════════════════════════════════════════════
REGIONS = ("lesion", "spared_ipsi", "mirror", "contra", "whole")


def region_nodes(region, lesioned, side_R, zone=None):
    """Nodes of one patient (boolean, 246) for a region:
        lesion       lesioned nodes
        spared_ipsi  nodes of the lesioned hemisphere that are not lesioned
        mirror       the same regions as the lesioned nodes, in the other hemisphere (never lesioned nodes)
        contra       every node of the other hemisphere (never lesioned nodes)
        whole        every node
    zone (optional): keep only the nodes of that zone (or list of zones), e.g. "SPF" -> lesion within the motor zone"""
    ipsi = ~IS_LEFT if side_R else IS_LEFT
    if region == "lesion":
        nodes = lesioned.copy()
    elif region == "spared_ipsi":
        nodes = ipsi & ~lesioned
    elif region == "mirror":
        nodes = np.zeros(N_NODES, bool)
        nodes[MIRROR[lesioned]] = True
        nodes &= ~ipsi & ~lesioned
    elif region == "contra":
        nodes = ~ipsi & ~lesioned
    elif region == "whole":
        nodes = np.ones(N_NODES, bool)
    else:
        raise ValueError(f"region must be one of {REGIONS}")
    if zone is not None:
        nodes &= zone_mask(zone)
    return nodes


def region_feature(values, healthy, lesions, region="lesion", zone=None, kind="raw", name="feat"):
    """One value per patient: the mean of a node value over the patient's region.
        kind = "raw"     the patient's value (e.g. FC node strength)
               "change"  patient - healthy, node by node (needs the healthy vector)
    Returns columns  <name>      the mean (NaN if the patient has no node in the region)
                     has_<name>  1 if the patient has at least one node in the region, else 0
                     side_R      lesion side"""
    if kind == "change":
        assert healthy is not None, "kind='change' needs a healthy vector"
        values = values - healthy                                   # every row minus the healthy vector
    rows = {}
    for s in values.index.intersection(lesions["lesioned"].index):
        nodes = region_nodes(region, lesions["lesioned"].loc[s].to_numpy(), bool(lesions["side_R"][s]), zone)
        v = values.loc[s].to_numpy(float)[nodes]
        rows[s] = {name: np.nanmean(v) if nodes.any() else np.nan, f"has_{name}": float(nodes.any()),
                   "side_R": lesions["side_R"][s]}
    return pd.DataFrame(rows).T


# ═════════════════════════════════════════════════════════════════════════════════
# 7. Model
# ═════════════════════════════════════════════════════════════════════════════════
class PartialRidge(RegressorMixin, BaseEstimator):
    """Linear model whose first `n_unpenalized` columns (and an intercept) are not penalized and whose remaining
    columns (the tested features) are ridge-penalized.
    fit:
        Z = [1, unpenalized columns], F = tested features, standardized on the training patients
        1. remove from y and from F what Z predicts (least squares): what is left of each
        2. RidgeCV of the leftover y on the leftover F -> c (penalty chosen by leave-one-out on the training patients)
        3. least squares of (y - F c) on Z -> b
        (same predictions as one ridge that penalizes only F: Frisch-Waugh-Lovell)
    predict: Z b + F c, clipped to the range of y in the training patients (clip=True)"""

    def __init__(self, n_unpenalized=0, alphas=ALPHAS, clip=True):
        self.n_unpenalized, self.alphas, self.clip = n_unpenalized, alphas, clip

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        k = self.n_unpenalized
        Z = np.column_stack([np.ones(len(X)), X[:, :k]])
        F = X[:, k:]
        self.y_range_ = (y.min(), y.max())
        if F.shape[1] == 0:                                         # baseline only
            self.b_ = np.linalg.lstsq(Z, y, rcond=None)[0]
            self.c_, self.f_mean_, self.f_sd_, self.alpha_ = np.zeros(0), np.zeros(0), np.ones(0), np.nan
            return self
        self.f_mean_, self.f_sd_ = F.mean(axis=0), F.std(axis=0)
        self.f_sd_[self.f_sd_ == 0] = 1
        Fs = (F - self.f_mean_) / self.f_sd_
        leftover = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
        ridge = RidgeCV(alphas=self.alphas, fit_intercept=False).fit(leftover(Fs), leftover(y))
        self.c_, self.alpha_ = ridge.coef_, ridge.alpha_
        self.b_ = np.linalg.lstsq(Z, y - Fs @ self.c_, rcond=None)[0]
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        k = self.n_unpenalized
        pred = np.column_stack([np.ones(len(X)), X[:, :k]]) @ self.b_
        if len(self.c_):
            pred = pred + ((X[:, k:] - self.f_mean_) / self.f_sd_) @ self.c_
        return np.clip(pred, *self.y_range_) if self.clip else pred


def design(table, unpenalized, features):
    """Model input: unpenalized columns first, then the tested features. A feature that does not exist for a patient
    (NaN, e.g. no lesioned node in the motor zone) is set to 0; its indicator column (has_<name>), which must be
    among the unpenalized columns, carries the difference between patients with and without it."""
    X = table[list(unpenalized) + list(features)].copy()
    X[list(features)] = X[list(features)].fillna(0.0)
    return X


# ═════════════════════════════════════════════════════════════════════════════════
# 8. Evaluation
# ═════════════════════════════════════════════════════════════════════════════════
def r2_oos(y, pred):
    """Out-of-sample R2: 1 - squared error of the predictions / squared error of predicting the mean.
    0 = no better than the mean; negative = worse."""
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def cv_predictions(model, X, y):
    """Out-of-fold predictions of every patient, one row per repeat (N_REPEATS x patients): in each repeat the
    patients are split into N_SPLITS folds, and each fold is predicted by the model fitted on the others."""
    return np.vstack([cross_val_predict(clone(model), X, y,
                                        cv=KFold(N_SPLITS, shuffle=True, random_state=SEED + r))
                      for r in range(N_REPEATS)])


def mean_r2(model, X, y):
    return np.mean([r2_oos(y, p) for p in cv_predictions(model, X, y)])


def mean_error(model, X, y):
    """Out-of-sample mean absolute error, in outcome units, averaged over repeats."""
    return np.mean([mean_absolute_error(y, p) for p in cv_predictions(model, X, y)])


def permutation_p(full, X, y, shuffle, strata, observed_gain, r2_reduced, n_perm=N_PERM):
    """p of the gain: the `shuffle` columns are given to other patients (only within each stratum, e.g. among
    patients who have the feature), the full model is cross-validated again, and the gain recomputed.
    p = (number of shuffled gains >= observed + 1) / (n_perm + 1). Returns (p, shuffled gains)."""
    strata = np.asarray(strata)

    def one(seed):
        rng = np.random.default_rng(seed)
        order = np.arange(len(X))
        for g in np.unique(strata):
            idx = np.flatnonzero(strata == g)
            order[idx] = rng.permutation(idx)
        Xs = X.copy()
        Xs[list(shuffle)] = X[list(shuffle)].to_numpy()[order]
        return mean_r2(full, Xs, y) - r2_reduced

    seeds = np.random.default_rng(SEED).integers(0, 2 ** 62, n_perm)
    null = np.array(Parallel(n_jobs=N_JOBS)(delayed(one)(int(s)) for s in seeds))
    return (np.sum(null >= observed_gain) + 1) / (n_perm + 1), null


def partial_pearson(y, x, covariates=None):
    """Pearson correlation of x and y after removing the covariates (straight-line fits) from both.
    Rows with any missing value are dropped. Returns (r, p, n); p has one degree of freedom less per covariate."""
    df = pd.DataFrame({"y": np.asarray(y, float), "x": np.asarray(x, float)})
    if covariates is not None:
        df = df.join(pd.DataFrame(np.asarray(covariates, float), index=df.index).add_prefix("c"))
    df = df.dropna()
    Z = np.column_stack([np.ones(len(df))] + [df[c] for c in df if c.startswith("c")])
    leftover = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    ey, ex = leftover(df["y"].to_numpy()), leftover(df["x"].to_numpy())
    r = float(ey @ ex / np.sqrt((ey @ ey) * (ex @ ex)))
    dof = len(df) - Z.shape[1] - 1
    return r, float(2 * stats.t.sf(abs(r * np.sqrt(dof / (1 - r ** 2))), dof)), len(df)


# ═════════════════════════════════════════════════════════════════════════════════
# 9. test_feature: one call per question
# ═════════════════════════════════════════════════════════════════════════════════
def test_feature(table, outcome, baseline, indicators, features, extra_unpenalized=(), strata=None,
                 n_perm=N_PERM, groups=None):
    """Do `features` improve out-of-sample prediction of `outcome` beyond the unpenalized baseline?
        baseline           clinical columns, e.g. [] or ["ING NIHSS"] (see outcome_and_baseline)
        indicators         has_<feature> columns, e.g. ["has_fc"] (unpenalized)
        extra_unpenalized  anything else unpenalized, e.g. ["side_R"] or a structural feature to control for
        features           the tested (penalized) columns
        strata             shuffle only within these groups (default: the first indicator; None if no indicators)
        groups             optional dict name -> True/False per patient (a column of `table`, e.g. table.has_fc == 1):
                           R2 and error inside each group, from the same predictions (descriptive)
    Patients missing the outcome or any baseline column are left out (sub-074 is already excluded).
    Returns a dict: n, r2_reduced, r2_full, gain, p, error_mean, error_reduced, error_full, alpha, coef, groups."""
    unpen = list(baseline) + list(indicators) + list(extra_unpenalized)
    ok = table[[outcome] + unpen].notna().all(axis=1) & np.isfinite(table[outcome])
    if outcome.startswith("ALT"):
        ok &= table[outcome] >= 0
    t = table[ok]
    y = t[outcome].to_numpy(float)
    X = design(t, unpen, features)
    reduced = PartialRidge(n_unpenalized=len(unpen))
    full = PartialRidge(n_unpenalized=len(unpen))
    X_red = X[unpen]

    pred_red, pred_full = cv_predictions(reduced, X_red, y), cv_predictions(full, X, y)
    r2_red = np.mean([r2_oos(y, p) for p in pred_red])
    r2_full = np.mean([r2_oos(y, p) for p in pred_full])
    if strata is None:
        strata = t[indicators[0]].to_numpy() if indicators else np.zeros(len(t))
    p, null = permutation_p(full, X, y, features, strata, r2_full - r2_red, r2_red, n_perm)
    fitted = clone(full).fit(X, y)

    out = {"n": len(y), "r2_reduced": r2_red, "r2_full": r2_full, "gain": r2_full - r2_red, "p": p,
           "error_mean": np.mean([mean_absolute_error(y, p_) for p_ in cv_predictions(DummyRegressor(), X_red, y)]),
           "error_reduced": np.mean([mean_absolute_error(y, p_) for p_ in pred_red]),
           "error_full": np.mean([mean_absolute_error(y, p_) for p_ in pred_full]),
           "alpha": fitted.alpha_, "coef": dict(zip(features, fitted.c_)), "null": null, "groups": {}}
    for gname, mask in (groups or {}).items():
        mask = mask.reindex(t.index).fillna(False).to_numpy(bool)       # the patients of this test only
        out["groups"][gname] = {
            "n": int(mask.sum()),
            "r2_reduced": np.mean([r2_oos(y[mask], p_[mask]) for p_ in pred_red]),
            "r2_full": np.mean([r2_oos(y[mask], p_[mask]) for p_ in pred_full]),
            "error_reduced": np.mean([mean_absolute_error(y[mask], p_[mask]) for p_ in pred_red]),
            "error_full": np.mean([mean_absolute_error(y[mask], p_[mask]) for p_ in pred_full])}
    return out


def report(name, res):
    """One line per test, plus one per group if any."""
    print(f"{name:45s} N {res['n']:3d}  R2 {res['r2_reduced']:+.3f} -> {res['r2_full']:+.3f}  "
          f"gain {res['gain']:+.3f}  p = {res['p']:.3f}  |  error {res['error_reduced']:.3f} -> "
          f"{res['error_full']:.3f} (mean: {res['error_mean']:.3f})")
    for g, r in res["groups"].items():
        print(f"{'':6s}{g:39s} N {r['n']:3d}  R2 {r['r2_reduced']:+.3f} -> {r['r2_full']:+.3f}  "
              f"|  error {r['error_reduced']:.3f} -> {r['error_full']:.3f}")
