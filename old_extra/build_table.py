"""
One row per patient, to explore by hand:
    clinical columns (admission, discharge, effectiveness of SCALE; age, sex, lesion volume)
    FC_les,  FC_contra    mean FC node strength over the lesioned nodes / over the contralesional hemisphere
    ent_les, ent_contra   mean spectral entropy over the same nodes
    side_R                1 = right-hemisphere lesion, 0 = left
Raw values (not change from healthy). Defined for every patient with a lesion, so no missing features;
patients missing a clinical value are dropped at the end (printed).
core is used only to read the files.
"""
import os
import numpy as np
import pandas as pd
import scipy as sp
import core
import seaborn as sns
from matplotlib import pyplot as plt
SCALE = "NIHSS"                   # "NIHSS" | "BARTHEL"
outfolder = "./"
os.makedirs(outfolder, exist_ok=True)

# ── Read the files ─────────────────────────────────────────────────────────────
clin = core.load_clinical()                                   # one row per patient
les = core.load_lesions()                                     # les["lesioned"]: patients x 246, True = lesioned
                                                              # les["side_R"]: 1 = right lesion
fc, fc_healthy = core.load_fc_ns()                            # FC node strength: patients x 246 nodes
ent, ent_healthy = core.load_nodal("entropy_allsubs.npz")     # spectral entropy: patients x 246 nodes

# ── One row per patient ────────────────────────────────────────────────────────
rows = {}
for s in fc.index:
    if s not in les["lesioned"].index or s not in ent.index:
        continue
    lesioned = les["lesioned"].loc[s].to_numpy()              # True for the patient's lesioned nodes
    if not lesioned.any():
        continue                                              # no lesioned node: nothing to average
    side_R = les["side_R"][s]
    lesion_hemisphere = ~core.IS_LEFT if side_R == 1 else core.IS_LEFT
    contra = ~lesion_hemisphere & ~lesioned                   # the other hemisphere (minus any lesioned node there)
    fc_s, ent_s = fc.loc[s].to_numpy(), ent.loc[s].to_numpy()
    rows[s] = {"FC_les": fc_s[lesioned].mean(), "FC_contra": fc_s[contra].mean(),
               "ent_les": ent_s[lesioned].mean(), "ent_contra": ent_s[contra].mean(),
               "side_R": side_R}
features = pd.DataFrame(rows).T

clinical_cols = [f"ING {SCALE}", f"ALT {SCALE}", f"EFF {SCALE}", "AGE", "SEX", "LESION_VOLUME"]
df = clin[clinical_cols].join(features, how="inner")
n_before = len(df)
df = df.dropna()
print(f"{n_before} patients with clinical data and features; {len(df)} after dropping missing values "
      f"({SCALE}: sub-074 and patients without a discharge score)")
print(df.head())
print(df.describe().T.round(3))
# df.to_csv(os.path.join(outfolder, f"table_{SCALE}.csv"))

#%%

X = df.copy().drop(columns = ["ING NIHSS","ALT NIHSS","EFF NIHSS"])
y = df.copy()["EFF NIHSS"]
X.describe()

#%%

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

train_dataset = X_train.copy()
train_dataset.insert(0, "EFF NIHSS", y_train)
_ = sns.pairplot(train_dataset, kind="reg", diag_kind="kde")
plt.savefig(f"pairplot_{SCALE}")


#%% scaling

from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder

categorical_columns = ['SEX','side_R']
numerical_columns = ['AGE', 'LESION_VOLUME', 'FC_les', 'FC_contra', 'ent_les', 'ent_contra']

preprocessor = make_column_transformer(
    (OneHotEncoder(drop="if_binary"), categorical_columns),
    remainder="passthrough",
    verbose_feature_names_out=False,  # avoid to prepend the preprocessor names
)


#%% try this with the logarithm of the outcome, just for funsies

# from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 40)))
model.fit(X_train, y_train)


#%%plot

from sklearn.metrics import PredictionErrorDisplay, median_absolute_error

mae_train = median_absolute_error(y_train, model.predict(X_train))
y_pred = model.predict(X_test)
mae_test = median_absolute_error(y_test, y_pred)
scores = {
    "MedAE on training set": f"{mae_train:.2f}",
    "MedAE on testing set": f"{mae_test:.2f}",
}

_, ax = plt.subplots(figsize=(5, 5))
display = PredictionErrorDisplay.from_predictions(
    y_test, y_pred, kind="actual_vs_predicted", ax=ax, scatter_kwargs={"alpha": 0.5}
)
ax.set_title("Ridge model, small regularization")
for name, score in scores.items():
    ax.plot([], [], " ", label=f"{name}: {score}")
ax.legend(loc="upper left")
plt.tight_layout()











