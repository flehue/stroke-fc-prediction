"""
data_utils.py: load the data for the prediction scripts. Only loading, no modelling.

Everything is read from input_data/ (next to this file):
    normalized_scales_antonio_rehab.csv    clinical scales, SEX, AGE, LESION_VOLUME (index BIDS)
    atlas/BN_Atlas_246_LUT_with_size.csv   node names (Label) and zones (Region_alter), in LUT order
    lesion_overlaps_rois.npz               {patient: lesion overlap of each of the 246 nodes}
    <feature>.npz                          {patient: value of each of the 246 nodes}; some also have "healthy"
        e.g. fc_ns_band5-15, fc_ns_band15-45, entropy_allsubs, wasserstein_allsubs,
             peak-diff_allsubs, jensen-shannon_allsubs, sc_ns
Every node array is in LUT order.
"""
import os
import numpy as np
import pandas as pd

INPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "input_data")


def load_atlas():
    """Node names and zones, in LUT order."""
    lut = pd.read_csv(os.path.join(INPUT_DIR, "atlas", "BN_Atlas_246_LUT_with_size.csv"))
    return lut["Label"].to_numpy(str), lut["Region_alter"].to_numpy(str)


def load_clinical(scale):
    """One row per patient: the clinical file, with EFF = its {scale}_effectiveness column.
    SEX becomes men 0, women 1."""
    clin = pd.read_csv(os.path.join(INPUT_DIR, "normalized_scales_antonio_rehab.csv"), index_col="BIDS")
    clin["SEX"] = clin["SEX"].map({"M": 0, "F": 1})
    clin["EFF"] = clin[f"{scale}_effectiveness"]
    if scale == "NIHSS":
        clin.loc[clin.index == "sub-074", "EFF"] = np.nan   # implausible discharge NIHSS
    return clin


def load_overlap():
    """{patient: lesion overlap of each node}. A node is lesioned when its overlap is > 0."""
    return dict(np.load(os.path.join(INPUT_DIR, "lesion_overlaps_rois.npz")))


def load_nodal(feature, minus_healthy=False):
    """{patient: value of each node} from input_data/<feature>.npz.
    minus_healthy=True subtracts the healthy simulation node by node (only files with a "healthy" entry)."""
    data = dict(np.load(os.path.join(INPUT_DIR, f"{feature}.npz")))
    healthy = data.pop("healthy", None)
    if minus_healthy:
        data = {patient: values - healthy for patient, values in data.items()}
    return data


def region_nodes(region, overlap, names, zones, zone="SPF"):
    """True for the nodes in one patient's region (overlap = that patient's 246 overlaps):
        "lesion"        every lesioned node
        "intersection"  the lesioned nodes inside the zone
        "zone"          every node of the zone, both hemispheres
        "mirror"        the homologous nodes (X_L <-> X_R) of the lesioned ones, in the hemisphere opposite the lesion
                        (never lesioned nodes)
        "contralesion"  the hemisphere opposite the lesion, minus lesioned nodes
    The lesion side is the hemisphere with more overlap."""
    lesioned = overlap > 0
    is_left = np.char.endswith(names, "_L")
    lesion_side = ~is_left if np.nansum(overlap[~is_left]) > np.nansum(overlap[is_left]) else is_left
    if region == "lesion":
        return lesioned
    if region == "intersection":
        return lesioned & (zones == zone)
    if region == "zone":
        return zones == zone
    if region == "mirror":
        position = {name: i for i, name in enumerate(names)}
        swap = {"_L": "_R", "_R": "_L"}
        mirror = np.zeros(len(names), bool)
        mirror[[position[name[:-2] + swap[name[-2:]]] for name in names[lesioned]]] = True
        return mirror & ~lesion_side & ~lesioned
    if region == "contralesion":
        return ~lesion_side & ~lesioned
    raise ValueError(f"region must be lesion, intersection, zone, mirror or contralesion, not {region}")


def load_df(scale, feature="fc_ns_band5-15", region="intersection", zone="SPF",
            clinical=("SEX", "AGE", "LESION_VOLUME"), minus_healthy=False):
    """One row per patient that has effectiveness, a lesion map and the feature:
        EFF       effectiveness on the scale
        has       1 if the patient has nodes in the region, else 0
        feature   mean of the feature over those nodes (0 when has = 0)
        + the clinical columns (they may have missing values)
    The feature is centred on the patients who have it. This changes no prediction (has absorbs the shift);
    it only makes the coefficient of has readable."""
    clin = load_clinical(scale)
    overlap = load_overlap()
    values = load_nodal(feature, minus_healthy)
    names, zones = load_atlas()

    rows = {}
    for patient in values:                       # same order as the feature file
        if patient not in overlap or patient not in clin.index or np.isnan(clin.loc[patient, "EFF"]):
            continue
        nodes = region_nodes(region, overlap[patient], names, zones, zone)
        has = nodes.any()
        rows[patient] = {"EFF": clin.loc[patient, "EFF"], "indicator": int(has),
                         "feature": values[patient][nodes].mean() if has else 0.0}
    df = pd.DataFrame.from_dict(rows, orient="index")
    df.loc[df["indicator"] == 1, "feature"] -= df.loc[df["indicator"] == 1, "feature"].mean()
    return df.join(clin[list(clinical)])


def load_df_several(scale, features, zone="SPF", clinical=("SEX", "AGE", "LESION_VOLUME")):
    """Several features side by side. features = list of (column name, file, region, minus_healthy).
    One row per patient: EFF, the clinical columns and one column per feature (the mean over the patient's nodes
    in that region). Patients without a value for every column (e.g. no nodes in the region) are left out.
    Each column comes from load_df, so it is shifted by a constant; this changes no prediction."""
    table = None
    for name, feature, region, minus_healthy in features:
        df = load_df(scale, feature, region, zone, clinical, minus_healthy)
        if table is None:
            table = df[["EFF"] + list(clinical)]
        table = table.join(df.loc[df["indicator"] == 1, "feature"].rename(name))   # no nodes in the region: missing
    return table.dropna()
