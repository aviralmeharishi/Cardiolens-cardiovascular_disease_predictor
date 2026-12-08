"""Draw the two charts used in the README (light and dark versions) into assets/."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance

from train_model import SEED, load_features, make_model, split

THEMES = {
    "": dict(surface="#ffffff", text="#191919", muted="#666666", grid="#e6e6e6", series="#257de0"),
    "_dark": dict(surface="#191919", text="#efefef", muted="#9c9c9c", grid="#2e2e2e", series="#338ced"),
}
NAMES = {"Age_Group": "Age", "General_Health": "Self-rated health", "Sex_Male": "Sex", "Diabetes": "Diabetes",
         "Smoking_History": "Smoking", "Arthritis": "Arthritis", "Checkup": "Last check-up"}

x, y = load_features()
x_train, x_test, y_train, y_test = split(x, y)
model = make_model().fit(x_train, y_train)
p = model.predict_proba(x_test)[:, 1]

# ten equal-sized groups, from lowest to highest predicted chance
groups = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
calib = pd.DataFrame({"predicted": p, "actual": y_test.values, "g": groups.values}).groupby("g").mean() * 100

sample = x_test.sample(30000, random_state=SEED)
imp = permutation_importance(model, sample, y_test.loc[sample.index], scoring="roc_auc", n_repeats=3, random_state=SEED)
drivers = pd.Series(imp.importances_mean, index=x.columns).sort_values(ascending=False).head(7)


def style(ax, t):
    ax.set_facecolor(t["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(t["grid"])
    ax.tick_params(colors=t["muted"], labelsize=10, length=0)
    ax.grid(color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


for suffix, t in THEMES.items():
    # 1. predicted vs actual
    fig, ax = plt.subplots(figsize=(7, 4.6), dpi=150, facecolor=t["surface"])
    style(ax, t)
    top = 36
    ax.plot([0, top], [0, top], color=t["muted"], linewidth=1.5, linestyle=(0, (4, 4)), zorder=1)
    ax.scatter(calib["predicted"], calib["actual"], s=70, color=t["series"], edgecolor=t["surface"], linewidth=2, zorder=3)
    ax.text(27, 19, "a perfect model\nwould sit on this line", color=t["muted"], fontsize=10, ha="center")
    ax.set_xlim(0, top); ax.set_ylim(0, top)
    ax.set_xlabel("Chance the model predicts (%)", color=t["muted"], fontsize=11)
    ax.set_ylabel("Share who really have it (%)", color=t["muted"], fontsize=11)
    ax.set_title("When the model says 30%, about 30% really have it", color=t["text"], fontsize=13, loc="left", pad=14)
    ax.text(0, -0.2, "Test set, 61,767 people in 10 equal groups. Each dot is one group.", transform=ax.transAxes, color=t["muted"], fontsize=9)
    fig.tight_layout(); fig.savefig(f"assets/calibration{suffix}.png", facecolor=t["surface"]); plt.close(fig)

    # 2. what the model leans on
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150, facecolor=t["surface"])
    style(ax, t)
    ax.grid(axis="y", visible=False)
    labels = [NAMES[c] for c in drivers.index][::-1]
    vals = drivers.values[::-1]
    ax.barh(labels, vals, color=t["series"], height=0.55)
    for i, v in enumerate(vals):
        ax.text(v + 0.002, i, f"{v:.3f}", va="center", color=t["text"], fontsize=10)
    ax.set_xlim(0, vals.max() * 1.15)
    ax.set_xlabel("Drop in AUC when the column is shuffled (higher = the model leans on it more)", color=t["muted"], fontsize=10)
    ax.set_title("Age and self-rated health do most of the work", color=t["text"], fontsize=13, loc="left", pad=14)
    fig.tight_layout(); fig.savefig(f"assets/drivers{suffix}.png", facecolor=t["surface"]); plt.close(fig)

print(calib.round(1).to_string()); print(drivers.round(3).to_string())
