"""Train the Cardiolens model and save it to model.pkl.

Run:  python train_model.py
Needs "Heart Disease Data.csv.gz" in the same folder.
"""
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

AGE_GROUPS = ["18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54",
              "55-59", "60-64", "65-69", "70-74", "75-79", "80+"]
SEED = 2


def load_features():
    raw = pd.read_csv("Heart Disease Data.csv.gz", low_memory=False)
    raw = raw.drop(columns="ID").drop_duplicates().dropna(how="all")

    x = pd.DataFrame(index=raw.index)
    x["General_Health"] = raw["General_Health"].map({"Poor": 0, "Fair": 1, "Good": 2, "Very Good": 3, "Excellent": 4})
    x["Checkup"] = raw["Checkup"].map({"Never": 0, "Within the past year": 1, "Within the past 2 years": 2,
                                       "Within the past 5 years": 3, "5 or more years ago": 4})
    # "No" and "pre-diabetes / borderline" both count as no diabetes
    x["Diabetes"] = (~raw["Diabetes"].isin(["No", "No, pre-diabetes or borderline diabetes"])).astype(int)
    for col in ["Height_(cm)", "Weight_(kg)", "BMI", "Alcohol_Consumption", "Fruit_Consumption",
                "Green_Vegetables_Consumption", "Friedfood_consumption"]:
        x[col] = raw[col]
    for col in ["Exercise", "Skin_Cancer", "Other_Cancer", "Depression", "Arthritis"]:
        x[col] = (raw[col] == "Yes").astype(int)
    x["Smoking_History"] = (raw["Smoking_History"] == "Yes").astype(int)
    x["Sex_Male"] = (raw["Sex"] == "Male").astype(int)
    x["Age_Group"] = raw["Age_Category"].map({a: i for i, a in enumerate(AGE_GROUPS)})

    # These columns are left out on purpose, because this copy of the data has problems with them:
    #  - Blood_gp: group O has 0 heart-disease cases in 124,025 rows, a missing group has 19%.
    #  - Vaccinated and Martial_status: identical in every single row, so one column under two names.
    #  - Diet_Pref: matches Smoking_History in 99.8% of rows, so it adds nothing new.
    #  - BP: not asked in the app, so the model cannot use it.
    y = (raw["Heart_Disease"] == "Yes").astype(int)
    return x, y


def make_model():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
                                          l2_regularization=1.0, early_stopping=True, random_state=SEED)


def split(x, y):
    return train_test_split(x, y, test_size=0.2, stratify=y, random_state=SEED)


def report(name, y_true, p, cut):
    pred = (p >= cut).astype(int)
    print(f"{name:28} AUC {roc_auc_score(y_true, p):.3f}  PR-AUC {average_precision_score(y_true, p):.3f}  "
          f"precision {precision_score(y_true, pred):.2f}  recall {recall_score(y_true, pred):.2f}  "
          f"F1 {f1_score(y_true, pred):.2f}")


def main():
    x, y = load_features()
    print("rows:", len(x), "| features:", x.shape[1], "| heart disease rate:", round(y.mean(), 4))
    x_train, x_test, y_train, y_test = split(x, y)

    model = make_model()

    # Pick the "higher risk" cut-off on the training data only (out-of-fold predictions),
    # so the test set stays untouched until the very end.
    oof = cross_val_predict(model, x_train, y_train, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                            method="predict_proba")[:, 1]
    cuts = np.arange(0.05, 0.60, 0.01)
    cut = float(cuts[np.argmax([f1_score(y_train, oof >= c) for c in cuts])])
    print("chosen cut-off:", round(cut, 2))

    model.fit(x_train, y_train)
    p_test = model.predict_proba(x_test)[:, 1]
    print("\nTest set,", len(x_test), "people")
    report("Gradient boosting", y_test, p_test, cut)

    base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(x_train, y_train)
    p_base = base.predict_proba(x_test)[:, 1]
    base_oof = cross_val_predict(base, x_train, y_train, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                                 method="predict_proba")[:, 1]
    base_cut = float(cuts[np.argmax([f1_score(y_train, base_oof >= c) for c in cuts])])
    report("Logistic regression (base)", y_test, p_base, base_cut)

    print("\nDo the predicted chances match reality? (test set, 10 equal groups)")
    groups = pd.qcut(pd.Series(p_test).rank(method="first"), 10, labels=False)
    table = pd.DataFrame({"predicted": p_test, "actual": y_test.values, "g": groups.values}).groupby("g").mean().round(3)
    print(table.to_string())

    sample = x_test.sample(30000, random_state=SEED)
    imp = permutation_importance(model, sample, y_test.loc[sample.index], scoring="roc_auc", n_repeats=3, random_state=SEED)
    print("\nWhat the model leans on (drop in AUC when a column is shuffled):")
    print(pd.Series(imp.importances_mean, index=x.columns).sort_values(ascending=False).round(3).head(8).to_string())

    print("\nTypical values for the app (25th / 50th / 99th percentile):")
    for col in ["Alcohol_Consumption", "Fruit_Consumption", "Green_Vegetables_Consumption", "Friedfood_consumption"]:
        print(f"  {col:30}", x[col].quantile([0.25, 0.5, 0.99]).round(0).tolist(), "max", x[col].max())

    # Final model: same settings, refit on every row
    final = make_model().fit(x, y)
    with open("model.pkl", "wb") as f:
        pickle.dump({"model": final, "features": list(x.columns), "threshold": cut, "base_rate": float(y.mean())}, f)
    print("\nSaved model.pkl")


if __name__ == "__main__":
    main()
