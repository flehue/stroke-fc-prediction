"""
rivier_graph_measures.py: the whole-brain graph measures of Rivier et al. 2023 (Brain Communications), computed on
every patient's connectome, saved in output/. The connectome is a toggle (SOURCE): the lesioned structural
connectome, as in Rivier, or the simulated FC (PLV, envelope or cos), to run the same pipeline on the dynamics.

WHAT IS COMPUTED (Brain Connectivity Toolbox, bctpy), one number per patient:
    weighted graph:  algebraic connectivity, eigenvector centrality (mean, median over nodes), modularity,
                     global efficiency, participation coefficient (mean over nodes)
    binary graph:    density, degree (median), clustering coefficient (mean, median), flow coefficient (mean),
                     transitivity, modularity, eigenvector centrality (mean, median), betweenness (mean, median)
    Columns start with w_ (weighted) or b_ (binary). Row "healthy" is the same on the healthy connectome.
    The node-level measures are also saved node by node, one file per measure, in the same format as the other
    nodal files (keys = subjects + "healthy", 246 values each, atlas order).

FILES (SC keeps the original names, so earlier results stay valid)
    SOURCE = "SC":   output/rivier_graph_measures.csv,         output/rivier_nodal_<measure>.npz
    SOURCE = "plv":  output/rivier_graph_measures_FC_plv.csv,  output/rivier_nodal_FC_plv_<measure>.npz
    (the same for "env" and "cos")

HOW (as close to Rivier as the data allow)
    weights:  every matrix is divided by the largest weight of the healthy connectome, so all patients share one
              scale (weights in [0, 1], as global efficiency needs) and a lesion's loss is not normalized away
    negative weights (FC only; graph measures need weights >= 0): NEGATIVE = "zero" sets them to 0 (keeps only
              positive coupling), "abs" uses their size. PLV is never negative, so this only matters for env/cos
    binary:   Rivier kept the binary graph at the density of the weighted one, i.e. every non-zero edge. That works
              for the SC, but FC has a value for every pair, so it would be a complete graph with trivial binary
              measures. BINARY_DENSITY = "auto" keeps every non-zero edge for SC and the strongest 20% for FC;
              a number (e.g. 0.2) or None (every non-zero edge) sets it by hand. A threshold is always taken from
              the healthy connectome and applied to every patient (so edges the lesion weakens below it are lost)
    modularity: Louvain is random, so each graph keeps the best of N_LOUVAIN runs (fixed seeds, reproducible);
              the participation coefficient uses that partition
DIFFERENCES FROM RIVIER: one normative connectome per patient instead of 60 averaged; Brainnetome 246 instead of
    Glasser 360; your SC weights instead of fibre counts / region volume; quasi-idempotence left out (not in
    bctpy); and, with an FC source, the measures describe the simulated dynamics instead of the structure.

Run from the repo folder.
"""
import os
import numpy as np
import pandas as pd
import bct
from joblib import Parallel, delayed
from scipy.io import loadmat

#SETTINGS
SOURCE = "env"                 # which connectome: "SC" (lesioned structure), or simulated FC: "plv", "env", "cos"
NEGATIVE = "zero"             # FC only, negative weights: "zero" (set to 0) or "abs" (absolute value)
BINARY_DENSITY = "auto"       # "auto" (SC: every non-zero edge; FC: 0.2), None, or a density such as 0.2
N_LOUVAIN = 10                # Louvain runs per graph; the best partition is kept
N_JOBS = 10

# files
SC_MATRICES_PATH = r""        # FILL for SOURCE = "SC": npz, one (246, 246) lesioned SC per patient
HEALTHY_SC_PATH = "input_data/ANTONIO_20regiones_DET_PROB.mat"
FC_MATRICES_PATH = f"output/fc_matrices_{SOURCE}.npz"        # from save_fc_matrices.py (FC sources)
SUFFIX = "" if SOURCE == "SC" else f"_FC_{SOURCE}"
OUT_PATH = f"output/rivier_graph_measures{SUFFIX}.csv"


def clean(W):
    """Symmetric, non-negative (NEGATIVE rule), no self-connections."""
    W = np.nan_to_num(np.asarray(W, float))
    W = np.abs(W) if NEGATIVE == "abs" else np.clip(W, 0, None)
    W = (W + W.T) / 2
    np.fill_diagonal(W, 0)
    return W


def unpack(v, n=246):
    """Full symmetric matrix from its upper triangle (as saved by save_fc_matrices.py), diagonal 0."""
    M = np.zeros((n, n))
    M[np.triu_indices(n, 1)] = v
    return M + M.T


def algebraic_connectivity(W):
    """Second smallest eigenvalue of the graph Laplacian (0 if the graph is disconnected)."""
    return np.sort(np.linalg.eigvalsh(np.diag(W.sum(axis=1)) - W))[1]


def best_partition(W):
    """Louvain community structure: the best of N_LOUVAIN runs."""
    best_ci, best_q = None, -np.inf
    for seed in range(N_LOUVAIN):
        ci, q = bct.community_louvain(W, seed=seed)
        if q > best_q:
            best_ci, best_q = ci, q
    return best_ci, best_q


def measures(W, scale, threshold):
    """The node-level measures (246 values each) and the whole-graph numbers of one connectome."""
    W = clean(W) / scale
    B = (W > threshold).astype(float)
    np.fill_diagonal(B, 0)
    ci_w, q_w = best_partition(W)
    _, q_b = best_partition(B)
    nodal = {"w_eigenvector": bct.eigenvector_centrality_und(W),
             "w_participation": bct.participation_coef(W, ci_w),
             "b_degree": bct.degrees_und(B).astype(float),
             "b_clustering": bct.clustering_coef_bu(B),
             "b_flow": bct.flow_coef_bd(B)[0],
             "b_eigenvector": bct.eigenvector_centrality_und(B),
             "b_betweenness": bct.betweenness_bin(B)}
    whole = {"w_algebraic_connectivity": algebraic_connectivity(W),
             "w_eigenvector_mean": nodal["w_eigenvector"].mean(),
             "w_eigenvector_median": np.median(nodal["w_eigenvector"]),
             "w_modularity": q_w,
             "w_global_efficiency": bct.efficiency_wei(W),
             "w_participation_mean": nodal["w_participation"].mean(),
             "b_density": bct.density_und(B)[0],
             "b_degree_median": np.median(nodal["b_degree"]),
             "b_clustering_mean": nodal["b_clustering"].mean(),
             "b_clustering_median": np.median(nodal["b_clustering"]),
             "b_flow_mean": nodal["b_flow"].mean(),
             "b_transitivity": bct.transitivity_bu(B),
             "b_modularity": q_b,
             "b_eigenvector_mean": nodal["b_eigenvector"].mean(),
             "b_eigenvector_median": np.median(nodal["b_eigenvector"]),
             "b_betweenness_mean": nodal["b_betweenness"].mean(),
             "b_betweenness_median": np.median(nodal["b_betweenness"])}
    return whole, nodal


#%% STEP 1. Load, and fix the common scale and the binary threshold from the healthy connectome
if SOURCE == "SC":
    stored = np.load(SC_MATRICES_PATH)
    raw_healthy = loadmat(HEALTHY_SC_PATH)["Cprob"].astype(float)
    matrix = lambda p: stored[p]
else:
    stored = np.load(FC_MATRICES_PATH)
    raw_healthy = unpack(stored["healthy"].astype(float))
    matrix = lambda p: unpack(stored[p].astype(float))
patients = [p for p in stored.files if p != "healthy"]

healthy = clean(raw_healthy)
scale = healthy.max()
upper = (healthy / scale)[np.triu_indices(len(healthy), 1)]
density_target = (None if SOURCE == "SC" else 0.2) if BINARY_DENSITY == "auto" else BINARY_DENSITY
threshold = 0 if density_target is None else np.quantile(upper, 1 - density_target)
density = np.mean(upper > threshold)
print(f"STEP 1: {SOURCE}, {len(patients)} patients; healthy binary graph density = {density:.2f}"
      + ("  <- almost complete: set BINARY_DENSITY" if density > 0.9 else ""))

# check: are these the matrices behind the node strengths used so far?
check_file = "input_data/sc_ns.npz" if SOURCE == "SC" else f"output/phasecheck_{SOURCE}.npz"
if os.path.exists(check_file):
    reference = np.load(check_file)
    p = next((p for p in patients if p in reference.files), None)
    if p is not None:
        raw = np.asarray(matrix(p), float)
        np.fill_diagonal(raw, 0)
        r = np.corrcoef(raw.sum(axis=1), reference[p])[0, 1]
        print(f"        check: {p} node strength from these matrices vs {check_file}, r = {r:.3f}")

#%% STEP 2. Compute (in parallel) and save
results = Parallel(n_jobs=N_JOBS, verbose=5)(delayed(measures)(matrix(p), scale, threshold) for p in patients)
results = [measures(raw_healthy, scale, threshold)] + results
subjects = ["healthy"] + patients
os.makedirs("output", exist_ok=True)

table = pd.DataFrame([whole for whole, _ in results], index=subjects)
table.index.name = "subject"
table.to_csv(OUT_PATH)
print(f"STEP 2: saved {OUT_PATH}: {len(table)} rows ({len(patients)} patients + healthy), {table.shape[1]} measures")

for name in results[0][1]:
    path = f"output/rivier_nodal{SUFFIX}_{name}.npz"
    np.savez(path, **{subject: nodal[name] for subject, (_, nodal) in zip(subjects, results)})
    print(f"        saved {path}")
print(table.describe().T[["mean", "std", "min", "max"]].round(3))
