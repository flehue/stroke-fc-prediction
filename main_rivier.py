"""
main_rivier.py
==============
Whole-cohort replication of the idea in Rivier et al. (2023, Brain Communications):
do GLOBAL graph measures of each patient's lesioned connectome add predictive
information about recovery beyond a clinical baseline?

Two feature sets are tested separately:
  SC : lesioned structural connectome (HCP tractography with lesion-touching tracts cut)
  FC : simulated functional connectivity (model run on that lesioned SC)

Outcome (primary) : gain = ALT - ING   (normalized scales, higher = better)
Baseline model    : intercept + SEX + AGE + LESION_VOLUME + ING + ING^2,
                    ordinary least squares, no penalty
Full model        : baseline + 12 graph measures. Only the graph measures get a ridge
                    penalty; the baseline terms are never shrunk.

STEP 1  data: clinical table (data_utils.load_clinical) + matrices -> 12 graph measures
STEP 2  fit on all patients: in-sample R^2, chosen ridge lambda, feature weights
STEP 3  leave-one-out R^2 of baseline and full model; delta R^2 = full - baseline
STEP 4  permutation test of delta R^2 (Freedman-Lane: permute the baseline residuals)

Patients per scale: those with effectiveness on that scale in the clinical file (so
data_utils' exclusions apply, e.g. sub-074 for NIHSS), a lesion map, ING, ALT, the
covariates, and a matrix in EVERY feature set (so SC and FC use the same patients).
Everything is matched by BIDS id.

Inside every leave-one-out fold, everything learned from data (standardization,
variance-inflation-factor pruning of collinear graph measures, ridge lambda) uses the
training patients only. Lambda is chosen by an inner leave-one-out on the training
patients, computed in closed form (exact for penalized least squares).

Only CFG needs adapting. data_utils.py is used as is, not modified.
"""

import os
import re
import time

import numpy as np
import pandas as pd
import networkx as nx
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

import data_utils

# =============================================================== CONFIG ====
CFG = dict(
    # Matrix files: one 246 x 246 matrix per patient, nodes in LUT order.
    # Each patient's entry can be a square matrix OR the upper-triangle vector of
    # 246*245/2 = 30135 values saved by save_fc_matrices.py (np.triu_indices(246, 1)).
    # Accepted files:
    #   .npz with one entry per patient, key = BIDS id ("sub-326": ...), like your
    #        other files (a "healthy" entry is ignored)  -> leave KEY = None
    #   .npz / .mat with ONE stacked array under KEY plus the BIDS ids, in the same
    #        order, under IDS_KEY
    MATRICES={
        "SC": dict(FILE="input_data/aligned_lesioned_SCs.npz", KEY=None, IDS_KEY=None),       # ADAPT
        "FC": dict(FILE="input_data/fc_matrices_plv.npz", KEY=None, IDS_KEY=None),   # envelope FC
    },
    SCALES=["NIHSS","BARTHEL", "DEAMB"],   # ADAPT: names exactly as you pass to load_df
    COVARIATES=["SEX", "AGE", "LESION_VOLUME"],
    # Admission / discharge columns of the clinical file. None = detect automatically
    # (a column containing the scale name and the word ING / ALT). Or give a template,
    # e.g. "{scale}_ING" and "{scale}_ALT".
    ING_COL="ING {scale}",
    ALT_COL="ALT {scale}",
    OUTCOME="gain",          # "gain" (primary) or "effectiveness" (your EFF column)
    BIN_DENSITY=0.15,        # fraction of strongest edges kept for the binary measures
    VIF_MAX=10.0,            # drop graph measures whose variance inflation factor > this
    LAMBDAS=np.logspace(-2, 4, 25),
    N_PERM=200,             # use ~200 for a quick first pass
    SEED=0,
    OUT_DIR="output_rivier",
    REUSE_FEATURES=True,     # reuse graph_measures_<SET>.csv if it covers all patients
    MAKE_PLOTS=True,
)


# ============================================================ LOAD DATA ====
def _read_container(path):
    if path.endswith(".npz"):
        with np.load(path, allow_pickle=True) as f:
            return {k: f[k] for k in f.files}
    if path.endswith(".mat"):
        from scipy.io import loadmat
        return {k: v for k, v in loadmat(path).items() if not k.startswith("__")}
    raise ValueError(f"Matrix file must be .npz or .mat: {path}")


def _to_square(v):
    """Square matrix as is, or an upper-triangle vector (np.triu_indices(N, 1) order,
    as saved by save_fc_matrices.py) rebuilt into a symmetric N x N matrix.
    The diagonal is irrelevant: the graph measures set it to 0. None if neither."""
    v = np.asarray(v, dtype=float)
    if v.ndim == 2 and v.shape[0] == v.shape[1]:
        return v
    if v.ndim == 1:
        n = (1 + np.sqrt(1 + 8 * v.size)) / 2
        if n == int(n):
            n = int(n)
            M = np.zeros((n, n))
            M[np.triu_indices(n, 1)] = v
            return M + M.T
    return None


def load_matrices(spec):
    """Return {BIDS id: (N, N) matrix}."""
    data = _read_container(spec["FILE"])
    data.pop("healthy", None)
    if spec["KEY"] is None:  # one entry per patient (square matrix or upper triangle)
        mats = {str(k): _to_square(v) for k, v in data.items()}
        mats = {k: m for k, m in mats.items() if m is not None}
    else:                    # one stacked array + ids
        M = np.asarray(data[spec["KEY"]], float)
        ids = [str(np.squeeze(i)) for i in np.ravel(data[spec["IDS_KEY"]])]
        axis = [a for a in range(M.ndim) if M.shape[a] == len(ids)]
        if not axis:
            raise ValueError(f"{spec['FILE']}: shape {M.shape} but {len(ids)} ids")
        M = np.moveaxis(M, axis[-1] if M.ndim == 3 else axis[0], 0)
        mats = {i: _to_square(m) for i, m in zip(ids, M)}
        if any(m is None for m in mats.values()):
            raise ValueError(f"{spec['FILE']}: entries are neither square nor upper triangles")
    if not mats:
        raise ValueError(f"No matrices (square or upper-triangle vectors) in {spec['FILE']}")
    sizes = {m.shape[0] for m in mats.values()}
    if len(sizes) != 1:
        raise ValueError(f"{spec['FILE']}: matrices of different sizes {sorted(sizes)}")
    return mats


def _find_col(columns, scale, word, template):
    if template is not None:
        col = template.format(scale=scale)
        if col not in columns:
            raise KeyError(f"Column {col!r} not in the clinical file")
        return col
    def tokens(c):
        return [t.upper() for t in re.split(r"[^A-Za-z0-9]+", c) if t]
    scale_tokens = tokens(scale)
    hits = [c for c in columns
            if word in tokens(c) and all(t in tokens(c) for t in scale_tokens)]
    if len(hits) != 1:
        related = [c for c in columns if scale.lower() in c.lower()]
        raise KeyError(f"Could not pick the {word} column for {scale} (found {hits}). "
                       f"Columns mentioning {scale}: {related}. "
                       f"Set CFG['{word}_COL'] to a template such as '{{scale}}_{word}'.")
    return hits[0]


def load_scale(scale):
    """Clinical table for one scale: covariates, ING, ALT, EFF; index = BIDS id."""
    clin = data_utils.load_clinical(scale)
    clin = clin[clin["EFF"].notna()]          # same exclusions as your load_df
    clin = clin[clin.index.isin(list(data_utils.load_overlap()))]  # has a lesion map
    ing = _find_col(clin.columns, scale, "ING", CFG["ING_COL"])
    alt = _find_col(clin.columns, scale, "ALT", CFG["ALT_COL"])
    out = clin[CFG["COVARIATES"]].apply(pd.to_numeric, errors="coerce")
    out["ING"] = pd.to_numeric(clin[ing], errors="coerce")
    out["ALT"] = pd.to_numeric(clin[alt], errors="coerce")
    out["EFF"] = clin["EFF"]
    return out.dropna(), ing, alt


# ======================================================= GRAPH MEASURES ====
FEATURE_NAMES = [
    # weighted graph
    "w_algebraic_connectivity",  # 2nd smallest Laplacian eigenvalue: how hard to cut in two
    "w_eigcent_mean",            # eigenvector centrality (unit norm): mean ...
    "w_eigcent_median",          # ... and median; low = centrality concentrated in hubs
    "w_modularity",              # Louvain modularity Q
    "w_global_efficiency",       # mean inverse shortest path (length = 1/weight)
    "w_participation_mean",      # mean participation coefficient (Louvain modules)
    # binary graph (strongest BIN_DENSITY of edges)
    "b_degree_median",
    "b_clustering",
    "b_transitivity",
    "b_modularity",
    "b_eigcent_mean",
    "b_betweenness_mean",
]


def _clean(W):
    W = np.array(W, dtype=float)
    W[~np.isfinite(W)] = 0.0
    W = 0.5 * (W + W.T)
    np.fill_diagonal(W, 0.0)
    W[W < 0] = 0.0  # non-negative weights only (negative FC values set to 0)
    return W


def _eigcent(A):
    _, vecs = np.linalg.eigh(A)
    v = np.abs(vecs[:, -1])
    nv = np.linalg.norm(v)
    return v / nv if nv > 0 else v


def _algebraic_connectivity(W):
    L = np.diag(W.sum(1)) - W
    return np.linalg.eigvalsh(L)[1]


def _global_efficiency(W):
    with np.errstate(divide="ignore"):
        length = np.where(W > 0, 1.0 / W, 0.0)
    D = shortest_path(csr_matrix(length), method="D", directed=False)
    with np.errstate(divide="ignore"):
        inv = 1.0 / D
    inv[~np.isfinite(inv)] = 0.0
    np.fill_diagonal(inv, 0.0)
    n = W.shape[0]
    return inv.sum() / (n * (n - 1))


def _louvain(W, seed):
    G = nx.from_numpy_array(W)
    comms = nx.community.louvain_communities(G, weight="weight", seed=seed)
    Q = nx.community.modularity(G, comms, weight="weight")
    labels = np.empty(W.shape[0], dtype=int)
    for c, nodes in enumerate(comms):
        labels[list(nodes)] = c
    return labels, Q


def _participation_mean(W, labels):
    s = W.sum(1)
    acc = np.zeros_like(s)
    for c in np.unique(labels):
        acc += W[:, labels == c].sum(1) ** 2
    ok = s > 0
    return float(np.mean(1.0 - acc[ok] / s[ok] ** 2))


def _binarize(W, density):
    n = W.shape[0]
    iu = np.triu_indices(n, 1)
    w = W[iu]
    k = min(int(round(density * w.size)), int((w > 0).sum()))
    A = np.zeros_like(W)
    if k > 0:
        top = np.argpartition(-w, k - 1)[:k]
        A[iu[0][top], iu[1][top]] = 1.0
        A += A.T
    return A


def graph_measures(W, density, seed):
    W = _clean(W)
    labels, Qw = _louvain(W, seed)
    ev = _eigcent(W)
    A = _binarize(W, density)
    Gb = nx.from_numpy_array(A)
    _, Qb = _louvain(A, seed)
    evb = _eigcent(A)
    btw = np.fromiter(nx.betweenness_centrality(Gb, normalized=True).values(), float)
    return np.array([
        _algebraic_connectivity(W), ev.mean(), np.median(ev),
        Qw, _global_efficiency(W), _participation_mean(W, labels),
        np.median(A.sum(1)), nx.average_clustering(Gb), nx.transitivity(Gb),
        Qb, evb.mean(), btw.mean(),
    ])


def compute_features(name, mats, patients):
    """DataFrame (index = BIDS id) of the 12 graph measures, cached to CSV."""
    path = os.path.join(CFG["OUT_DIR"], f"graph_measures_{name}.csv")
    need = [p for p in patients if p in mats]
    if CFG["REUSE_FEATURES"] and os.path.exists(path):
        cached = pd.read_csv(path, index_col=0)
        if set(need) <= set(cached.index) and list(cached.columns) == FEATURE_NAMES:
            print(f"[STEP 1] {name}: reusing {path}")
            return cached.loc[need]
    print(f"[STEP 1] {name}: computing {len(FEATURE_NAMES)} graph measures "
          f"for {len(need)} patients ...")
    t0 = time.time()
    F = pd.DataFrame([graph_measures(mats[p], CFG["BIN_DENSITY"], CFG["SEED"]) for p in need],
                     index=need, columns=FEATURE_NAMES)
    F.to_csv(path)
    print(f"         done in {time.time() - t0:.0f} s -> {path}")
    return F


# ================================================================ MODELS ====
def _r2(y, pred):
    return 1.0 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)


def _vif_keep(F):
    """Iteratively drop the graph measure with the largest VIF until all <= VIF_MAX."""
    keep = list(range(F.shape[1]))
    while len(keep) > 1:
        C = np.corrcoef(F[:, keep], rowvar=False)
        vif = np.diag(np.linalg.inv(C + 1e-10 * np.eye(len(keep))))
        j = int(np.argmax(vif))
        if vif[j] <= CFG["VIF_MAX"]:
            break
        keep.pop(j)
    return keep


def _design(Braw, Fraw, tr, use_feats):
    """Standardize with TRAINING statistics, add ING^2 and intercept, prune features.
    Braw: covariates with ING as the LAST column. Returns B (all rows), F (all rows or
    None) and the indices of the graph measures that were kept."""
    mu, sd = Braw[tr].mean(0), Braw[tr].std(0)
    sd[sd == 0] = 1.0
    Bz = (Braw - mu) / sd
    B = np.column_stack([np.ones(len(Bz)), Bz, Bz[:, -1] ** 2])
    if not use_feats:
        return B, None, np.array([], dtype=int)
    mu_f, sd_f = Fraw[tr].mean(0), Fraw[tr].std(0)
    var_ok = np.flatnonzero(sd_f > 1e-12)
    F = (Fraw[:, var_ok] - mu_f[var_ok]) / sd_f[var_ok]
    keep = _vif_keep(F[tr])
    return B, F[:, keep], var_ok[keep]


def _system(B, F, lam):
    X = B if F is None else np.column_stack([B, F])
    pen = np.zeros(X.shape[1])
    if F is not None:
        pen[B.shape[1]:] = lam  # ridge on graph measures only
    return X, np.linalg.pinv(X.T @ X + np.diag(pen))


def _fit(B, F, y, lam):
    X, Ainv = _system(B, F, lam)
    return Ainv @ (X.T @ y)


def _inner_loo_mse(B, F, y, lam):
    # exact leave-one-out error of penalized least squares: e_i / (1 - h_ii)
    X, Ainv = _system(B, F, lam)
    h = np.einsum("ij,jk,ik->i", X, Ainv, X)
    resid = y - X @ (Ainv @ (X.T @ y))
    return np.mean((resid / np.clip(1.0 - h, 1e-8, None)) ** 2)


def _choose_lambda(B, F, y):
    errs = [_inner_loo_mse(B, F, y, lam) for lam in CFG["LAMBDAS"]]
    return CFG["LAMBDAS"][int(np.argmin(errs))]


def loo_predict(Braw, Fraw, y, use_feats):
    """Outer leave-one-out: each patient is predicted by a model that never saw them."""
    n = len(y)
    pred = np.empty(n)
    for i in range(n):
        tr = np.r_[0:i, i + 1:n]
        B, F, _ = _design(Braw, Fraw, tr, use_feats)
        Ftr = None if F is None else F[tr]
        lam = _choose_lambda(B[tr], Ftr, y[tr]) if use_feats else 0.0
        coef = _fit(B[tr], Ftr, y[tr], lam)
        x = B[i] if F is None else np.r_[B[i], F[i]]
        pred[i] = x @ coef
    return pred


# ============================================================== ANALYSIS ====
def analyse(clin, feats, scale, set_name, rng):
    """clin: one scale's clinical table; feats: graph measures; both indexed by BIDS id."""
    y = (clin["ALT"] - clin["ING"] if CFG["OUTCOME"] == "gain" else clin["EFF"]).to_numpy()
    Braw = clin[CFG["COVARIATES"] + ["ING"]].to_numpy()  # ING last
    Fraw = feats.loc[clin.index].to_numpy()
    n, idx_all = len(y), np.arange(len(y))
    print(f"\n=== {scale} | {set_name} | outcome = {CFG['OUTCOME']} | n = {n} ===")

    # STEP 2: fit on all patients
    B, F, kept = _design(Braw, Fraw, idx_all, True)
    lam_all = _choose_lambda(B, F, y)
    coef_full = _fit(B, F, y, lam_all)
    coef_base = _fit(B, None, y, 0.0)
    r2_in_base = _r2(y, B @ coef_base)
    r2_in_full = _r2(y, np.column_stack([B, F]) @ coef_full)
    weights = dict(zip([FEATURE_NAMES[k] for k in kept], coef_full[B.shape[1]:]))
    print(f"[STEP 2] in-sample R2: baseline {r2_in_base:.3f} | full {r2_in_full:.3f} "
          f"| ridge lambda {lam_all:.3g}")
    print(f"         kept after VIF pruning ({len(kept)}/{len(FEATURE_NAMES)}), weight in "
          f"outcome units per SD:")
    for k, w in sorted(weights.items(), key=lambda kv: -abs(kv[1])):
        print(f"           {k:28s} {w:+.3f}")

    # STEP 3: leave-one-out
    pred_base = loo_predict(Braw, Fraw, y, False)
    pred_full = loo_predict(Braw, Fraw, y, True)
    r2_base, r2_full = _r2(y, pred_base), _r2(y, pred_full)
    d_obs = r2_full - r2_base
    mse_b, mse_f = np.mean((y - pred_base) ** 2), np.mean((y - pred_full) ** 2)
    err_change = 100.0 * (mse_f - mse_b) / mse_b
    print(f"[STEP 3] leave-one-out R2: baseline {r2_base:.3f} | full {r2_full:.3f} "
          f"| delta R2 {d_obs:+.3f} | prediction error change {err_change:+.1f}%")

    # STEP 4: Freedman-Lane permutation test of delta R2
    B0 = _design(Braw, None, idx_all, False)[0]
    fitted0 = B0 @ _fit(B0, None, y, 0.0)
    resid0 = y - fitted0
    null = np.empty(CFG["N_PERM"])
    t0 = time.time()
    for k in range(CFG["N_PERM"]):
        y_star = fitted0 + rng.permutation(resid0)
        null[k] = (_r2(y_star, loo_predict(Braw, Fraw, y_star, True))
                   - _r2(y_star, loo_predict(Braw, Fraw, y_star, False)))
        if k == 9:
            eta = (time.time() - t0) / 10 * (CFG["N_PERM"] - 10)
            print(f"         permutations: ~{eta / 60:.1f} min remaining")
    p = (1 + np.sum(null >= d_obs)) / (1 + CFG["N_PERM"])
    print(f"[STEP 4] permutation p = {p:.4f} ({CFG['N_PERM']} Freedman-Lane permutations; "
          f"null delta R2 95th percentile {np.percentile(null, 95):+.3f})")

    tag = f"{scale}_{set_name}_{CFG['OUTCOME']}".replace(" ", "")
    pd.DataFrame({"observed": y, "loo_pred_baseline": pred_base,
                  "loo_pred_full": pred_full}, index=clin.index).to_csv(
        os.path.join(CFG["OUT_DIR"], f"loo_predictions_{tag}.csv"))
    if CFG["MAKE_PLOTS"]:
        _plot(y, pred_base, pred_full, null, d_obs, p, tag, r2_base, r2_full)

    return dict(scale=scale, feature_set=set_name, outcome=CFG["OUTCOME"], n=n,
                R2_loo_baseline=r2_base, R2_loo_full=r2_full, delta_R2=d_obs,
                error_change_pct=err_change, p_perm=p,
                R2_insample_baseline=r2_in_base, R2_insample_full=r2_in_full,
                lambda_all=lam_all, kept_measures=";".join(weights))


def _plot(y, pb, pf, null, d_obs, p, tag, r2b, r2f):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    lo, hi = np.min([y, pb, pf]), np.max([y, pb, pf])
    ax[0].plot([lo, hi], [lo, hi], color="0.7", lw=1)
    ax[0].scatter(pb, y, s=14, color="0.55", label=f"baseline (R² {r2b:.2f})")
    ax[0].scatter(pf, y, s=14, color="#2a6fbb", label=f"+ graph measures (R² {r2f:.2f})")
    ax[0].set_xlabel("leave-one-out prediction")
    ax[0].set_ylabel(f"observed {CFG['OUTCOME']}")
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].hist(null, bins=40, color="0.75")
    ax[1].axvline(d_obs, color="#c0392b", lw=2, label=f"observed {d_obs:+.3f}, p = {p:.3f}")
    ax[1].set_xlabel("ΔR² (full − baseline), permutation null")
    ax[1].legend(frameon=False, fontsize=8)
    fig.suptitle(tag.replace("_", " | "))
    fig.tight_layout()
    fig.savefig(os.path.join(CFG["OUT_DIR"], f"plot_{tag}.png"), dpi=150)
    plt.close(fig)


# ================================================================== MAIN ====
def main():
    rng = np.random.default_rng(CFG["SEED"])
    os.makedirs(CFG["OUT_DIR"], exist_ok=True)

    # STEP 1: data
    mats = {name: load_matrices(spec) for name, spec in CFG["MATRICES"].items()}
    tables = {}
    for scale in CFG["SCALES"]:
        clin, ing, alt = load_scale(scale)
        has_all = clin.index[[all(p in m for m in mats.values()) for p in clin.index]]
        tables[scale] = clin.loc[has_all]
        r = np.corrcoef(tables[scale]["ALT"] - tables[scale]["ING"], tables[scale]["EFF"])[0, 1]
        print(f"[STEP 1] {scale}: ING = {ing!r}, ALT = {alt!r}, {len(has_all)} patients "
              f"(of {len(clin)} with clinical data); corr(gain, EFF) = {r:.2f}")
    everyone = sorted(set().union(*[t.index for t in tables.values()]))
    feats = {name: compute_features(name, m, everyone) for name, m in mats.items()}

    rows = [analyse(tables[scale], F, scale, name, rng)
            for scale in CFG["SCALES"] for name, F in feats.items()]
    res = pd.DataFrame(rows)
    out = os.path.join(CFG["OUT_DIR"], f"results_{CFG['OUTCOME']}.csv")
    res.to_csv(out, index=False)
    print("\n" + res.drop(columns="kept_measures").to_string(
        index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()