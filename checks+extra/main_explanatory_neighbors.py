"""
main_explanatory_neighbors.py: what explains the FC change of a set of target nodes? Their intact neighbors?

WHY
    The main feature (FC node strength at the lesioned motor-zone nodes) tracks recovery. The change the lesion
    causes there (patient minus healthy) barely correlates with the structural loss at those same nodes
    (r = -0.16 NIHSS, -0.12 Barthel), so local damage does not decide it.
    Hypothesis: the intact structural neighbors of the target nodes keep them functionally alive.
    TARGET_REGION = "intersection": the lesioned motor-zone nodes (the main feature).
    TARGET_REGION = "lesion":       every lesioned node, the natural extension (defined for the whole cohort).
    TARGET_REGION = "contralesion": the intact hemisphere opposite the lesion (diaschisis): is its FC change
                                    driven by the intact tissue on the lesion's side that connects to it?
    The target nodes are exactly the region data_utils.load_df uses for the feature (region_nodes).

DEFINITIONS (per patient with target nodes)
    target               the nodes of TARGET_REGION for that patient
    candidates           intact nodes that are not targets (the possible neighbors)
    weight of node j     how strongly candidate j connects to the target nodes in the healthy connectome
                         (sum of healthy SC between j and every target node; 0 for lesioned and target nodes)
    Every candidate's FC and SC strength is computed WITHOUT its edges to the target nodes. Otherwise the
    targets' strength and their neighbors' would share the same edges and correlate by construction.
    neighbor_fc_change   weighted mean over candidates of their FC strength change (patient - healthy)
    global_fc_change     the same, unweighted: how much the rest of the intact brain changed
    neighbor_sc_change   weighted mean of their SC strength change: how damaged the neighborhood is
    local_sc_change      SC strength change at the target nodes themselves (sc_ns); for "contralesion" this
                         is the structural input the intact hemisphere lost
    change               FC strength change at the target nodes (the feature minus its healthy value)

STEPS AND RULES (written before running)
    1-2. Build the table. Step 2 checks that the matrices give the node strengths in fc_ns_band5-15.npz.
    3. Mechanism (no outcome involved), patients with target nodes:
       change ~ local_sc_change + global_fc_change + neighbor_fc_change + neighbor_sc_change
       Rule: if neighbor_fc_change (or neighbor_sc_change) explains change beyond the local damage and beyond
       the global change, the target nodes stay alive through their intact neighbors.
       With "lesion", a similar result to "intersection" means the mechanism is general, not motor-specific.
       With "contralesion", it means the intact hemisphere's change is driven by the intact tissue on the
       lesion's side that connects to it, not by the lesion's loss of input alone (local_sc_change).
    4. Recovery, one test (neighbor = neighbor_fc_change):
       "intersection": EFF ~ indicator + neighbor, then + feature (0 without a motor lesion, as the feature).
           Rule: if the neighbors act through the target nodes, neighbor tracks EFF and loses most of its effect
           once the feature is in.
       "lesion": EFF ~ neighbor, then + feature (every patient has target nodes, so no indicator).
           Rule, direction fixed in advance: a positive neighbor effect with permutation p < 0.05 would be
           predictive value over the whole cohort. Expected null: the whole-lesion FC already is.
       "contralesion": EFF ~ neighbor, then + feature (every patient has target nodes, so no indicator).
           Exploratory, two-sided: the literature disagrees on whether the intact hemisphere helps or
           hinders recovery, so no direction is fixed.
    5. Whole cohort, one test (the same for both settings): motor_disconnection = share of the healthy
       structural input to the intact motor nodes on the lesion's side that comes from lesioned nodes.
       EFF ~ motor_disconnection (permutation p), then + indicator + feature.
       Rule, direction fixed in advance: more disconnection -> worse recovery (negative b).

FILES TO FILL (SETTINGS)
    FC_MATRICES_PATH and SC_MATRICES_PATH, plus HEALTHY_FC_PATH if the healthy FC is not in the FC file.
    Keys: patients as "sub-XXX" (anything after the first "_" is ignored); the healthy entry has "healthy" in
    its key. Node order: the LUT order, as everything in input_data/.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib import pyplot as plt
from scipy.io import loadmat

from data_utils import load_df, load_overlap, load_atlas, load_nodal, region_nodes

pd.set_option("display.width", 200)                  # print whole tables in the console
pd.set_option("display.max_columns", None)

#SETTINGS
SCALE = "NIHSS"             # "NIHSS" or "BARTHEL"
TARGET_REGION = "contralesion"   # "intersection", "lesion" or "contralesion" (see the header)
ZONE = "SPF"                # the motor zone in the atlas (precentral gyrus + paracentral lobule)
FC_MATRICES_PATH = r"C:\Users\flehu\OneDrive\Escritorio\postdocs\wael_post\fernando_stroke\data\processed\features\functional_features\lesioned_FCs_twobands_and_broad.npz"      # FILL: npz, one (3, 246, 246) FC array per patient (lesioned_FCs_twobands_and_broad.npz)
FC_BAND = 1                 # in that file: 0 = 0.5-45 Hz, 1 = 5-15 Hz, 2 = 15-45 Hz
HEALTHY_FC_PATH = FC_MATRICES_PATH   # FILL if the healthy FC matrix is in another npz
SC_MATRICES_PATH = r"C:\Users\flehu\OneDrive\Escritorio\postdocs\wael_post\fernando_stroke\data\processed\aligned_lesioned_SCs.npz"      # FILL: npz, one (246, 246) lesioned SC per patient (aligned_lesioned_SCs.npz)
HEALTHY_SC_PATH = "input_data/ANTONIO_20regiones_DET_PROB.mat"
N_SHUFFLES = 500           # how many shuffles for each permutation p-value
assert TARGET_REGION in ("intersection", "lesion", "contralesion"), "unknown TARGET_REGION"


def show(model, title):
    print(f"\n{title}   (N = {int(model.nobs)})")
    print(pd.DataFrame({"b": model.params, "CI low": model.conf_int()[0], "CI high": model.conf_int()[1],
                        "p": model.pvalues}).round(4))


def permutation_p(formula, data, column, among):
    """Two-sided: shuffle `column` among the rows in `among`, refit, compare |t| with the real one."""
    rng = np.random.default_rng(0)
    t_real = smf.ols(formula, data=data).fit().tvalues[column]
    null = np.empty(N_SHUFFLES)
    for k in range(N_SHUFFLES):
        shuffled = data.copy()
        shuffled.loc[among, column] = rng.permutation(data.loc[among, column].to_numpy())
        null[k] = smf.ols(formula, data=shuffled).fit().tvalues[column]
    return (1 + np.sum(np.abs(null) >= abs(t_real))) / (1 + N_SHUFFLES)


def keys_by_patient(npz):
    """{patient: key} for the keys that start with sub- (the patient is the part before the first _)."""
    return {key.split("_")[0]: key for key in npz.files if key.startswith("sub-")}


def strength(matrix, without=None):
    """Row sums without the diagonal and, if given, without the columns of the nodes in `without`."""
    matrix = matrix.copy()
    np.fill_diagonal(matrix, 0)
    return matrix.sum(axis=1) if without is None else matrix[:, ~without].sum(axis=1)


#%% STEP 1. The main table: EFF, indicator, feature, and the changes at the target nodes
df = load_df(SCALE, "fc_ns_band5-15", TARGET_REGION, ZONE, [])
df["change"] = load_df(SCALE, "fc_ns_band5-15", TARGET_REGION, ZONE, [], minus_healthy=True)["feature"]
df["local_sc_change"] = load_df(SCALE, "sc_ns", TARGET_REGION, ZONE, [], minus_healthy=True)["feature"]
# the main result is always the motor intersection: keep its indicator and feature for steps 4 and 5
motor_table = load_df(SCALE, "fc_ns_band5-15", "intersection", ZONE, [])
df["motor_indicator"], df["motor_feature"] = motor_table["indicator"], motor_table["feature"]
with_target = df["indicator"] == 1
print(f"STEP 1: {SCALE}, target region {TARGET_REGION}: {len(df)} patients, {with_target.sum()} with target nodes")

#%% STEP 2. Neighbor measures, from the full matrices
overlap = load_overlap()
names, zones = load_atlas()
motor = zones == ZONE
is_left = np.char.endswith(names, "_L")
sc_healthy = loadmat(HEALTHY_SC_PATH)["Cprob"].astype(float)

fc_file, sc_file, healthy_file = np.load(FC_MATRICES_PATH), np.load(SC_MATRICES_PATH), np.load(HEALTHY_FC_PATH)
fc_keys, sc_keys = keys_by_patient(fc_file), keys_by_patient(sc_file)
healthy_keys = [key for key in healthy_file.files if "healthy" in key.lower()]
if not healthy_keys:
    raise ValueError("no 'healthy' entry in HEALTHY_FC_PATH: point it to the file that has the healthy FC")
fc_healthy = healthy_file[healthy_keys[0]].astype(float)
fc_healthy = fc_healthy[FC_BAND] if fc_healthy.ndim == 3 else fc_healthy

fc_ns = load_nodal("fc_ns_band5-15")
rows, mismatch, skipped = {}, 0.0, []
for patient in df.index[with_target]:
    if patient not in fc_keys or patient not in sc_keys:
        skipped.append(patient)
        continue
    lesioned = overlap[patient] > 0
    target = region_nodes(TARGET_REGION, overlap[patient], names, zones, ZONE)   # same nodes as the feature
    excluded = lesioned | target                                                    # never neighbors
    fc = fc_file[fc_keys[patient]][FC_BAND].astype(float)
    sc = sc_file[sc_keys[patient]].astype(float)
    mismatch = max(mismatch, np.abs(strength(fc) - fc_ns[patient]).max())        # same matrices, same order?
    weight = sc_healthy[target].sum(axis=0)                                        # connection to the targets
    weight[excluded] = 0                                                           # intact, non-target only
    if weight.sum() == 0:
        skipped.append(patient)
        continue
    fc_diff = strength(fc, without=target) - strength(fc_healthy, without=target)   # shared edges left out
    sc_diff = strength(sc, without=target) - strength(sc_healthy, without=target)
    rows[patient] = {"neighbor_fc_change": np.average(fc_diff, weights=weight),
                     "neighbor_fc_change_shared": np.average(strength(fc) - strength(fc_healthy), weights=weight),
                     "global_fc_change": fc_diff[~excluded].mean(),
                     "neighbor_sc_change": np.average(sc_diff, weights=weight)}
df = df.join(pd.DataFrame.from_dict(rows, orient="index"))
print(f"STEP 2: neighbor measures for {len(rows)} patients; skipped (no matrix or no neighbors): {skipped}")
print(f"        largest difference with fc_ns_band5-15.npz: {mismatch:.2g} (should be ~0; if not, check the "
      f"band or the node order)")

#%% STEP 3. Mechanism: what explains the FC change at the target nodes? (no outcome involved)
mech = df[with_target].dropna(subset=["neighbor_fc_change"])
print("\nSTEP 3: correlations among the patients with target nodes")
print(mech[["feature", "change", "local_sc_change", "global_fc_change", "neighbor_fc_change",
            "neighbor_sc_change"]].corr().round(2))
print(f"        change vs neighbor_fc_change: r = {mech['change'].corr(mech['neighbor_fc_change']):+.2f} "
      f"without the shared edges, {mech['change'].corr(mech['neighbor_fc_change_shared']):+.2f} with them")
mechanism = smf.ols("change ~ local_sc_change + global_fc_change + neighbor_fc_change + neighbor_sc_change",
                    data=mech).fit()
show(mechanism, "STEP 3: change ~ local damage + global change + neighbors")
print(f"        share of the target nodes' FC change explained: R2 = {mechanism.rsquared:.2f}")

#%% STEP 4. Recovery
rec = df.drop(index=df.index[with_target & df["neighbor_fc_change"].isna()])
rec_target = rec["indicator"] == 1
rec["neighbor"] = 0.0
rec.loc[rec_target, "neighbor"] = (rec.loc[rec_target, "neighbor_fc_change"]
                                   - rec.loc[rec_target, "neighbor_fc_change"].mean())
first = "EFF ~ indicator + neighbor" if TARGET_REGION == "intersection" else "EFF ~ neighbor"
show(smf.ols(first, data=rec).fit(), f"STEP 4a: {first}")
p_neighbor = permutation_p(first, rec, "neighbor", rec_target)
print(f"        permutation p of neighbor = {p_neighbor:.4f}")
show(smf.ols(first + " + feature", data=rec).fit(), f"STEP 4b: {first} + feature")


#%% STEP 5. Whole cohort: indirect disconnection of the motor zone (the same for both settings)
def motor_disconnection(lesion):
    """Share of the healthy structural input to the intact motor nodes on the lesion's side that comes from
    lesioned nodes. The lesion's side is the hemisphere with more overlap."""
    lesioned = lesion > 0
    side = ~is_left if np.nansum(lesion[~is_left]) > np.nansum(lesion[is_left]) else is_left
    inputs = sc_healthy[:, motor & side & ~lesioned]
    return inputs[lesioned].sum() / inputs.sum() if inputs.sum() > 0 else np.nan


df["motor_disconnection"] = [motor_disconnection(overlap[patient]) for patient in df.index]
whole = df.dropna(subset=["motor_disconnection"])
show(smf.ols("EFF ~ motor_disconnection", data=whole).fit(), "STEP 5a: EFF ~ motor_disconnection (whole cohort)")
p_disc = permutation_p("EFF ~ motor_disconnection", whole, "motor_disconnection",
                       pd.Series(True, index=whole.index))
print(f"        permutation p of motor_disconnection = {p_disc:.4f}")
show(smf.ols("EFF ~ motor_disconnection + motor_indicator + motor_feature", data=whole).fit(),
     "STEP 5b: EFF ~ motor_disconnection + the main result's indicator and feature")

#%% Pictures
plt.figure(1, figsize=(5, 4))
plt.clf()
ax = plt.subplot(1, 1, 1)
ax.scatter(mech["neighbor_fc_change"], mech["change"], s=12, alpha=0.7)
ax.set_xlabel("neighbor FC change (weighted by healthy SC, shared edges out)")
ax.set_ylabel(f"FC change at the target nodes ({TARGET_REGION})")
ax.set_title(f"r = {mech['change'].corr(mech['neighbor_fc_change']):+.2f} (N = {len(mech)})", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()

plt.figure(2, figsize=(5, 4))
plt.clf()
ax = plt.subplot(1, 1, 1)
colors = np.where(whole["motor_indicator"] == 1, "tab:red", "tab:blue")
ax.scatter(whole["motor_disconnection"], whole["EFF"], s=12, alpha=0.7, c=colors)
ax.set_xlabel("motor disconnection (red: motor lesion)")
ax.set_ylabel(f"EFF {SCALE}")
ax.set_title(f"whole cohort, N = {len(whole)}, permutation p = {p_disc:.4f}", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()

#%%

from data_utils import load_overlap, load_atlas

overlap = load_overlap()
names, zones = load_atlas()
motor = zones == ZONE
values = np.concatenate([overlap[s][motor & (overlap[s] > 0)] for s in df.index[df["indicator"] == 1]])
print(f"{len(values)} hit motor nodes; overlap percentiles 10/25/50/75/90:",
      np.percentile(values, [10, 25, 50, 75, 90]).round(2))
print(f"share with overlap below 1: {(values < 1).mean():.2f}")