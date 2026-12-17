import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from matplotlib import pyplot as plt


warnings.filterwarnings("ignore")

plot_folder = "plots/"

#%% Data ───────────────────────────────────────────────────────────────────────
# everything is in input_data/ (run this script from the folder that contains it)
input_dir = "input_data"

zone_labels = pd.read_csv(f"{input_dir}/atlas/BN_Atlas_246_LUT_with_size.csv")["Region_alter"].to_numpy()

patients_data = pd.read_csv(f"{input_dir}/normalized_scales_antonio_rehab.csv").set_index("BIDS")
patients_data = patients_data.drop(["sub-074"])

lesion_overlap = dict(np.load(f"{input_dir}/lesion_overlaps_rois.npz"))  # {patient: overlap of the 246 nodes, LUT order}

#%% Isolate motor patients + helpers

def cohens_d(a, b):
    """Cohen's d for two independent samples: (mean_a - mean_b) / pooled SD.
    Pooled SD weights each sample's variance (ddof=1) by its degrees of freedom. NaNs are ignored."""
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    b = np.asarray(b, float); b = b[np.isfinite(b)]
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp

#entries of the given zone
def zone_mask(zone_names, zone_labels=zone_labels):
    """Boolean array over all nodes: True where the node belongs to any of the named zones.
    zone_names: one zone name ("SPF") or a list of them (["SPF", "PoG"])."""
    if isinstance(zone_names, str):
        zone_names = [zone_names]
    return np.isin(zone_labels, zone_names)
            

##determine if the patient has a lesion there
def is_zone(lesion_vec,zone="SPF"):
    if (zone_mask(zone)*(lesion_vec>0)).sum() > 0:
        return True
    return False

def volume_residual(df, col, vol="LESION_VOLUME"):
    """Score minus what lesion volume predicts for that patient (straight line fitted on all patients
    that have both values). Positive = better than expected for a lesion of that size."""
    ok = df[[col, vol]].notna().all(axis=1) & np.isfinite(df[col])
    line = LinearRegression().fit(df.loc[ok, [vol]], df.loc[ok, col])
    out = pd.Series(np.nan, index=df.index)
    out[ok] = df.loc[ok, col] - line.predict(df.loc[ok, [vol]])+ df.loc[ok, col].mean()
    return out

#%%

"""
the idea is that these scales are very motor so they maybe don't capture non-motor recovery
hypothesis: 
    
    
(discharge - entry) should be lower for patients that have no motor lesion right?

if this doesn't work it can be for many reasons: 
    1) non motor lesions also cause motor deficits in varied levels

"""

fontscale = 14

zone_list = ["SPF"]
patients_data_motor = patients_data.copy()
volumes = patients_data_motor["LESION_VOLUME"]


lesion_size = "all"#"small" #"all"
if lesion_size == "big":
    patients_data_motor = patients_data_motor[patients_data_motor["LESION_VOLUME"]>=np.percentile(volumes,50)]
elif lesion_size == "small":
    patients_data_motor = patients_data_motor[patients_data_motor["LESION_VOLUME"]<np.percentile(volumes,50)]
elif lesion_size == "all":
    patients_data_motor = patients_data_motor ##stupid line
print(f"{len(patients_data_motor)} {lesion_size} lesions")


patients_data_motor["hit_motor"] = [is_zone(lesion_overlap[sub],zone_list) for sub in patients_data_motor.index]
for sc in ("NIHSS", "BARTHEL"):
    ing, alt = patients_data_motor[f"ING {sc}"], patients_data_motor[f"ALT {sc}"]
    patients_data_motor[f"EFF {sc}"] = ((alt - ing) / (1 - ing)).where(ing < 1)
    for when in ("ING", "ALT", "EFF"):
        patients_data_motor[f"{when} {sc} vol_residual"] = volume_residual(patients_data_motor, f"{when} {sc}")

def scatter_hit_nothit(ax,patients_data_motor,scale):
    xlabel = f"ING {scale}"
    ylabel = f"ALT {scale}"
    
    # patients_data_motor = patients_data_motor[patients_data_motor[xlabel]>0]
    
    title = f"{scale}, {lesion_size} lesions ({len(patients_data_motor)})"
    ax.set_title(title,fontsize=fontscale)
    # ax.grid()
    subdf = patients_data_motor[patients_data_motor[f"hit_motor"]==True]
    x = subdf[xlabel]
    y = subdf[ylabel]
    ax.scatter(x,y,color="tab:red",label=f"motor hit")
    lesioned_improvements = ((y-x)/(1-x)).where(x < 1)
    lesioned_improvements = lesioned_improvements[~np.isnan(lesioned_improvements)]
    
    subdf = patients_data_motor[patients_data_motor[f"hit_motor"]==False]
    x = subdf[xlabel]
    y = subdf[ylabel]
    ax.scatter(x,y,color="tab:blue",label=f"motor not hit")
    non_lesioned_improvements = ((y-x)/(1-x)).where(x < 1)
    non_lesioned_improvements = non_lesioned_improvements[~np.isnan(non_lesioned_improvements)]
    
    ##are differences different
    subax = ax.inset_axes([0.6,0.1,0.4,0.4])
    subax.spines[["top","right"]].set_visible(False)
    subax.boxplot(lesioned_improvements,positions=(0,))
    subax.boxplot(non_lesioned_improvements,positions=(1,))
    st,pvalue = stats.mannwhitneyu(lesioned_improvements,non_lesioned_improvements)
    d = cohens_d(lesioned_improvements,non_lesioned_improvements)
    subax.set_title(f"effectiveness\np={pvalue:.4f}, d={d:.4f}")
    print(f"comparing {scale} effectiveness in hit/not-hit\np={pvalue:.4f}, d={d:.4f}")
    subax.set_xticks([0,1],[f"hit({len(lesioned_improvements)})",f"not hit({len(non_lesioned_improvements)})"],weight="bold")
    for xtick, color in zip(subax.get_xticklabels(), ["tab:red","tab:blue"]):
        xtick.set_color(color)
    
    ax.plot([0,1],[0,1],"--",color="black",label="y=x")
    ax.legend(loc="upper left")
    ax.spines[["top","right"]].set_visible(False)
    ax.set_xlabel(xlabel,fontsize=fontscale-2,weight="bold")
    ax.set_ylabel(ylabel,fontsize=fontscale-2,weight="bold")
    

    return non_lesioned_improvements,lesioned_improvements
    

def plot_hit_nothit(ax,patients_data_motor,scale,when):
    colname = f"{when} {scale}"
    subdf = patients_data_motor[patients_data_motor[f"hit_motor"]==True]
    vals_hit = subdf[colname]
    vals_hit = vals_hit[~np.isnan(vals_hit)]
    ax.boxplot(vals_hit,positions = (0,))
    
    subdf = patients_data_motor[patients_data_motor[f"hit_motor"]==False]
    vals_nothit = subdf[colname]
    vals_nothit = vals_nothit[~np.isnan(vals_nothit)]
    ax.boxplot(vals_nothit,positions = (1,))
    
    
    st,pvalue = stats.mannwhitneyu(vals_hit,vals_nothit)
    d = cohens_d(vals_hit,vals_nothit)
    print(f"comparing {colname} in hit/not-hit\np={pvalue:.4f}, d={d:.4f}")
    ax.set_title(f"{colname}\np={pvalue:.4f}, d={d:.4f}")
    ax.set_xticks([0,1],[f"hit({len(vals_hit)})",f"not hit({len(vals_nothit)})"],weight="bold")
    ax.spines[["top","right"]].set_visible(False)
    for xtick, color in zip(ax.get_xticklabels(), ["tab:red","tab:blue"]):
        xtick.set_color(color)

add = " vol_residual"
plt.figure(1, figsize=(16, 10))
plt.clf()

suptitle = "Recovery in patients with hit/not hit motor cortex\n(Mann Whitney comparisons, Cohen's D effect)"
if lesion_size =="big":
    suptitle +="\n50% of patients with biggest lesions"
elif lesion_size == "small":
    suptitle +="\n50% of patients with smallest lesions"
elif lesion_size == "all":
    suptitle += "\nall patients"

plt.suptitle(suptitle)

ax = plt.subplot(221)
scatter_hit_nothit(ax,patients_data_motor,"NIHSS"+add)

ax = plt.subplot(223)
scatter_hit_nothit(ax,patients_data_motor,"BARTHEL"+add)

plt.tight_layout(w_pad=3,h_pad=3)

ax = plt.subplot(243)
plot_hit_nothit(ax,patients_data_motor,"NIHSS"+add,"ING")

ax = plt.subplot(244)
plot_hit_nothit(ax,patients_data_motor,"NIHSS"+add,"ALT")

ax = plt.subplot(247)
plot_hit_nothit(ax,patients_data_motor,"BARTHEL"+add,"ING")

ax = plt.subplot(248)
plot_hit_nothit(ax,patients_data_motor,"BARTHEL"+add,"ALT")

plt.tight_layout(w_pad=3,h_pad=3)
plt.savefig(f"{plot_folder}effectiveness_{lesion_size}_lesions_{add.replace(' ','')}")
plt.show()




plt.figure(3)
plt.clf()


# patients_data_motor["hit_motor"] = [is_zone(lesion_overlap[sub],zone_list) for sub in patients_data_motor.index]
ax = plt.subplot(221)
ax.set_title("lesion volume in motor hit/not hit")
vals_hit = patients_data_motor[patients_data_motor[f"hit_motor"]==True]["LESION_VOLUME"]
ax.boxplot(vals_hit,positions= (0,))

vals_nothit = patients_data_motor[patients_data_motor[f"hit_motor"]==False]["LESION_VOLUME"]
ax.boxplot(vals_nothit,positions=(1,))

st,pvalue = stats.mannwhitneyu(vals_hit,vals_nothit)
d = cohens_d(vals_hit,vals_nothit)
print(f"comparing lesion volume in hit/not-hit\np={pvalue:.4f}, d={d:.4f}")

ax.set_xticks([0,1],[f"hit({len(vals_hit)})",f"not hit({len(vals_nothit)})"],weight="bold")
for xtick, color in zip(ax.get_xticklabels(), ["tab:red","tab:blue"]):
    xtick.set_color(color)
plt.show()




#%% effectiveness against the clinical variables (lesion volume, age, sex)

clinical = patients_data.copy()
clinical["SEX (women=1)"] = clinical["SEX"].map({"M": 0, "F": 1})
covariates = ["LESION_VOLUME", "AGE", "SEX (women=1)"]
rng = np.random.default_rng(0)  # horizontal jitter for the sex panels

plt.figure(4, figsize=(9, 10)); plt.clf()
plt.suptitle("NIHSS left, BARTHEL right")
for col, scale in enumerate(("NIHSS", "BARTHEL")):
    ing, alt = clinical[f"ING {scale}"], clinical[f"ALT {scale}"]
    eff = ((alt - ing) / (1 - ing)).where(ing < 1)
    for row, cov in enumerate(covariates):
        ax = plt.subplot(3, 2, 2 * row + col + 1)
        ok = eff.notna() & clinical[cov].notna()
        x, y = clinical.loc[ok, cov], eff[ok]
        r, p = stats.pearsonr(x, y)
        if cov.startswith("SEX"):
            ax.scatter(x + rng.uniform(-0.1, 0.1, len(x)), y, s=10, alpha=0.6)
            ax.plot([0, 1], [y[x == 0].mean(), y[x == 1].mean()], "k_", ms=30, mew=2)  # group means
            ax.set_xticks([0, 1], ["men", "women"])
        else:
            slope, intercept = np.polyfit(x, y, 1)
            ax.scatter(x, y, s=10, alpha=0.6)
            ax.plot(np.sort(x), intercept + slope * np.sort(x), "k-")
        ax.set_title(f"r = {r:.2f}, p = {p:.3f}, N = {ok.sum()}", fontsize=10)
        ax.set_xlabel(cov); ax.set_ylabel(f"EFF {scale}")
        ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{plot_folder}/effectiveness_vs_clinical.png", dpi=150)
plt.show()
