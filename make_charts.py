"""Draw the charts used in the README (light and dark versions) into assets/."""
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance

from train_model import AGE_GROUPS, SEED, load_features, make_model, split

THEMES = {
    "": dict(surface="#ffffff", text="#191919", muted="#666666", grid="#e6e6e6", series="#257de0", alert="#ec4647"),
    "_dark": dict(surface="#191919", text="#efefef", muted="#9c9c9c", grid="#2e2e2e", series="#338ced", alert="#eb6263"),
}
NAMES = {"Age_Group": "Age", "General_Health": "Self-rated health", "Sex_Male": "Sex", "Diabetes": "Diabetes",
         "Smoking_History": "Smoking", "Arthritis": "Arthritis", "Checkup": "Last check-up"}

# ---- data -------------------------------------------------------------------------------------
raw = pd.read_csv("Heart Disease Data.csv.gz", low_memory=False).drop(columns="ID").drop_duplicates().dropna(how="all")
raw["sick"] = (raw["Heart_Disease"] == "Yes") * 100.0
by_age = raw.groupby("Age_Category")["sick"].mean().reindex(AGE_GROUPS)
by_health = raw.groupby("General_Health")["sick"].mean().reindex(["Poor", "Fair", "Good", "Very Good", "Excellent"])
blood = raw.groupby(raw["Blood_gp"].fillna("Not recorded"))["sick"].agg(["mean", "size"]).reindex(["A", "B", "O", "Not recorded"])
average = raw["sick"].mean()

x, y = load_features()
x_train, x_test, y_train, y_test = split(x, y)
model = make_model().fit(x_train, y_train)
p = model.predict_proba(x_test)[:, 1]
groups = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
calib = pd.DataFrame({"predicted": p, "actual": y_test.values, "g": groups.values}).groupby("g").mean() * 100
sample = x_test.sample(30000, random_state=SEED)
imp = permutation_importance(model, sample, y_test.loc[sample.index], scoring="roc_auc", n_repeats=3, random_state=SEED)
drivers = pd.Series(imp.importances_mean, index=x.columns).sort_values(ascending=False).head(7)

# four made-up people, run through the saved app model
saved = pickle.load(open("model.pkl", "rb"))
base = dict(General_Health=2, Checkup=1, Diabetes=0, **{"Height_(cm)": 170}, **{"Weight_(kg)": 70}, BMI=24.2,
            Alcohol_Consumption=1, Fruit_Consumption=30, Green_Vegetables_Consumption=12, Friedfood_consumption=4,
            Exercise=1, Skin_Cancer=0, Other_Cancer=0, Depression=0, Arthritis=0, Smoking_History=0, Sex_Male=0, Age_Group=3)
people = [
    ("Anita, 28\nactive, great health", dict(General_Health=4, Age_Group=1)),
    ("Ravi, 52\never smoked, BMI 28, no exercise", dict(Sex_Male=1, Age_Group=6, Smoking_History=1, Exercise=0, BMI=28.1, **{"Weight_(kg)": 81})),
    ("Meena, 66\ndiabetes and arthritis", dict(Diabetes=1, Arthritis=1, General_Health=1, Age_Group=9, Exercise=0)),
    ("Harbans, 74\nsmoked, poor health, diabetes", dict(Sex_Male=1, Age_Group=11, Smoking_History=1, General_Health=0, Diabetes=1, Exercise=0)),
]
rows = pd.DataFrame([{**base, **d} for _, d in people])[saved["features"]]
chance = saved["model"].predict_proba(rows)[:, 1] * 100


def style(ax, t, grid="both"):
    ax.set_facecolor(t["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(t["grid"])
    ax.tick_params(colors=t["muted"], labelsize=10, length=0)
    ax.grid(axis=grid, color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def title(ax, t, text, sub=None):
    ax.set_title(text, color=t["text"], fontsize=14, loc="left", pad=22 if sub else 14, fontweight="bold")
    if sub:
        ax.text(0, 1.03, sub, transform=ax.transAxes, color=t["muted"], fontsize=10, va="bottom")


def save(fig, name, suffix, t):
    fig.tight_layout()
    fig.savefig(f"assets/{name}{suffix}.png", facecolor=t["surface"])
    plt.close(fig)


for suffix, t in THEMES.items():
    # 1. risk by age and by health
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.4), dpi=150, facecolor=t["surface"], gridspec_kw={"width_ratios": [2.3, 1]})
    for ax in (a1, a2):
        style(ax, t, grid="y")
    a1.bar(range(len(by_age)), by_age.values, color=t["series"], width=0.62)
    a1.set_xticks(range(len(by_age))); a1.set_xticklabels(by_age.index, rotation=40, ha="right", fontsize=9)
    a1.set_title("By age", color=t["muted"], fontsize=11, loc="left")
    a1.text(len(by_age) - 1, by_age.values[-1] + 0.6, f"{by_age.values[-1]:.0f}%", ha="center", color=t["text"], fontsize=10)
    a1.text(0, by_age.values[0] + 0.6, f"{by_age.values[0]:.1f}%", ha="center", color=t["text"], fontsize=10)
    a2.bar(range(5), by_health.values, color=t["series"], width=0.62)
    a2.set_xticks(range(5)); a2.set_xticklabels(["Poor", "Fair", "Good", "Very\nGood", "Excellent"], fontsize=9)
    a2.set_title("By how people rate their own health", color=t["muted"], fontsize=11, loc="left")
    a2.text(0, by_health.values[0] + 0.6, f"{by_health.values[0]:.0f}%", ha="center", color=t["text"], fontsize=10)
    a2.text(4, by_health.values[-1] + 0.6, f"{by_health.values[-1]:.0f}%", ha="center", color=t["text"], fontsize=10)
    for ax in (a1, a2):
        ax.set_ylim(0, 36 if ax is a2 else 25)
        ax.set_yticks([0, 10, 20, 30] if ax is a2 else [0, 5, 10, 15, 20])
        ax.set_yticklabels([f"{v}%" for v in ax.get_yticks()])
    fig.suptitle("Out of every 100 people, how many have heart disease?", color=t["text"], fontsize=14, x=0.02, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(f"assets/risk_by_age_health{suffix}.png", facecolor=t["surface"]); plt.close(fig)

    # 2. four example people
    fig, ax = plt.subplots(figsize=(8.6, 4.2), dpi=150, facecolor=t["surface"])
    style(ax, t, grid="x")
    order = list(range(len(people)))[::-1]
    ax.barh([people[i][0] for i in order], [chance[i] for i in order], color=t["series"], height=0.52)
    for pos, i in enumerate(order):
        ax.text(max(chance[i] + 0.8, average + 1.0), pos, f"{chance[i]:.1f}%", va="center", color=t["text"], fontsize=11, fontweight="bold")
    ax.axvline(average, color=t["muted"], linewidth=1.5, linestyle=(0, (4, 4)))
    ax.set_ylim(-0.85, len(people) - 0.5)
    ax.text(average + 0.6, -0.62, f"average person in the data: {average:.0f}%", color=t["muted"], fontsize=9.5, va="center")
    ax.set_xlim(0, max(chance) * 1.18); ax.set_xticks([0, 10, 20, 30, 40, 50]); ax.set_xticklabels([f"{v}%" for v in ax.get_xticks()])
    ax.tick_params(axis="y", labelsize=10, labelcolor=t["text"])
    title(ax, t, "What the app says for four made-up people", "Chance of heart disease, as estimated by the model")
    save(fig, "example_people", suffix, t)

    # 3. does the model say what is really happening
    fig, ax = plt.subplots(figsize=(7, 4.6), dpi=150, facecolor=t["surface"])
    style(ax, t)
    top = 36
    ax.plot([0, top], [0, top], color=t["muted"], linewidth=1.5, linestyle=(0, (4, 4)), zorder=1)
    ax.scatter(calib["predicted"], calib["actual"], s=70, color=t["series"], edgecolor=t["surface"], linewidth=2, zorder=3)
    ax.text(27, 19, "a perfect model\nwould sit on this line", color=t["muted"], fontsize=10, ha="center")
    ax.set_xlim(0, top); ax.set_ylim(0, top)
    ax.set_xlabel("Chance the model predicts (%)", color=t["muted"], fontsize=11)
    ax.set_ylabel("Share who really have it (%)", color=t["muted"], fontsize=11)
    title(ax, t, "When the model says 30%, about 30% really have it")
    ax.text(0, -0.2, "Test set, 61,767 people in 10 equal groups. Each dot is one group.", transform=ax.transAxes, color=t["muted"], fontsize=9)
    save(fig, "calibration", suffix, t)

    # 4. the blood group trap
    fig, ax = plt.subplots(figsize=(7.4, 4.4), dpi=150, facecolor=t["surface"])
    style(ax, t, grid="y")
    labels = [f"{g}\n{int(n):,} people" for g, n in zip(blood.index, blood["size"])]
    colors = [t["alert"] if g == "O" else t["series"] for g in blood.index]
    ax.bar(range(4), blood["mean"].values, color=colors, width=0.55)
    for i, v in enumerate(blood["mean"].values):
        ax.text(i, v + 0.6, f"{v:.1f}%" if v > 0 else "0", ha="center", color=t["text"], fontsize=12, fontweight="bold")
    ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 27); ax.set_yticks([0, 10, 20]); ax.set_yticklabels(["0%", "10%", "20%"])
    ax.annotate("too perfect to be real", xy=(2, 1.2), xytext=(2.0, 8), color=t["alert"], fontsize=10.5, ha="center",
                arrowprops=dict(arrowstyle="-", color=t["alert"], linewidth=1.2))
    title(ax, t, "The data trap: blood group O has zero cases", "Share with heart disease, by blood group")
    save(fig, "blood_group_trap", suffix, t)

    # 5. what the model leans on
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150, facecolor=t["surface"])
    style(ax, t, grid="x")
    labels = [NAMES[c] for c in drivers.index][::-1]
    vals = drivers.values[::-1]
    ax.barh(labels, vals, color=t["series"], height=0.55)
    for i, v in enumerate(vals):
        ax.text(v + 0.002, i, f"{v:.3f}", va="center", color=t["text"], fontsize=10)
    ax.set_xlim(0, vals.max() * 1.15)
    ax.set_xlabel("How much the score drops if this column is scrambled", color=t["muted"], fontsize=10)
    title(ax, t, "Age and self-rated health do most of the work")
    save(fig, "drivers", suffix, t)

print("example people:", dict(zip([p[0].split(chr(10))[0] for p in people], chance.round(1))))
print(by_age.round(1).to_dict()); print(by_health.round(1).to_dict()); print(blood.round(3).to_dict())
