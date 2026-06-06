"""
Step 6 — Additional Visualizations (model comparison, similarity map, trend charts)
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

BASE   = "/home/claude/cognevance_movierecommendation"
CHARTS = f"{BASE}/outputs/charts"
DATA   = f"{BASE}/data"
OUT    = f"{BASE}/outputs"

plt.rcParams.update({
    "figure.facecolor": "#0d0d0d", "axes.facecolor": "#161616",
    "axes.edgecolor": "#333",      "text.color": "#e8e8e8",
    "axes.labelcolor": "#e8e8e8",  "xtick.color": "#aaa",
    "ytick.color": "#aaa",         "grid.color": "#2a2a2a",
    "grid.linewidth": 0.6,         "font.family": "monospace",
})
ACCENT, PINK, CYAN = "#f5c518", "#e879a0", "#38bdf8"

recs    = pd.read_csv(f"{OUT}/recommendations.csv")
metrics = pd.read_csv(f"{OUT}/model_metrics.csv")
ratings = pd.read_csv(f"{DATA}/ratings.csv")
movies  = pd.read_csv(f"{DATA}/movies.csv")
users   = pd.read_csv(f"{DATA}/users.csv")
user_item = pd.read_csv(f"{DATA}/user_item_matrix.csv", index_col=0)
user_item.columns = user_item.columns.astype(int)

# ══════════════════════════════════════════════════════════════════════════════
#  CHART 7 — Model Comparison (MAE & RMSE)
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.patch.set_facecolor("#0d0d0d")
fig.suptitle("🤖  Model Performance Comparison", fontsize=14, color=ACCENT, y=1.02)

for ax, metric, color in zip(axes, ["MAE", "RMSE"], [CYAN, PINK]):
    bars = ax.bar(metrics["model"], metrics[metric], color=color, alpha=0.85, width=0.5, zorder=3)
    ax.set_title(metric, fontsize=12, color="#ccc")
    ax.set_ylim(0, max(metrics[metric]) * 1.3)
    ax.grid(axis="y", zorder=0)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.01, f"{h:.4f}",
                ha="center", fontsize=9, color="#ccc")
    ax.tick_params(axis="x", labelrotation=15, labelsize=8)

plt.tight_layout()
plt.savefig(f"{CHARTS}/07_model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()

# ══════════════════════════════════════════════════════════════════════════════
#  CHART 8 — User Similarity Heatmap (cosine)
# ══════════════════════════════════════════════════════════════════════════════
from sklearn.metrics.pairwise import cosine_similarity
filled = user_item.fillna(0)
sim    = pd.DataFrame(cosine_similarity(filled), index=user_item.index, columns=user_item.index)
name_map = dict(zip(users["userId"], users["name"]))
sim.index   = [name_map.get(i, i) for i in sim.index]
sim.columns = [name_map.get(i, i) for i in sim.columns]

fig, ax = plt.subplots(figsize=(12, 10))
fig.patch.set_facecolor("#0d0d0d")
mask = np.eye(len(sim), dtype=bool)
sns.heatmap(sim, ax=ax, cmap="magma", mask=mask,
            annot=True, fmt=".2f", annot_kws={"size": 7},
            linewidths=0.4, linecolor="#0d0d0d",
            cbar_kws={"label": "Cosine Similarity", "shrink": 0.7})
ax.set_title("👥  User-User Cosine Similarity Matrix", fontsize=13, color=ACCENT, pad=14)
ax.tick_params(axis="x", rotation=45, labelsize=8)
ax.tick_params(axis="y", rotation=0,  labelsize=8)
plt.tight_layout()
plt.savefig(f"{CHARTS}/08_user_similarity.png", dpi=150, bbox_inches="tight")
plt.close()

# ══════════════════════════════════════════════════════════════════════════════
#  CHART 9 — Top Recommended Movies (across all users)
# ══════════════════════════════════════════════════════════════════════════════
top_recs = recs.groupby("title").agg(
    times_recommended=("userId", "count"),
    avg_pred_rating=("predicted_rating", "mean")
).sort_values("times_recommended", ascending=False).head(12)

short = [t[:38] + "…" if len(t) > 38 else t for t in top_recs.index]
fig, ax = plt.subplots(figsize=(11, 6))
fig.patch.set_facecolor("#0d0d0d")
scatter = ax.scatter(
    top_recs["avg_pred_rating"],
    range(len(top_recs)),
    s=top_recs["times_recommended"] * 80,
    c=top_recs["times_recommended"],
    cmap="plasma", alpha=0.85, zorder=3
)
ax.set_yticks(range(len(top_recs)))
ax.set_yticklabels(short, fontsize=8.5)
ax.invert_yaxis()
ax.set_xlabel("Avg Predicted Rating", fontsize=11)
ax.set_title("🌟  Most Frequently Recommended Movies", fontsize=14, color=ACCENT, pad=14)
ax.grid(axis="x", zorder=0)
cbar = plt.colorbar(scatter, ax=ax, shrink=0.7)
cbar.set_label("# Users Recommended", fontsize=9)
plt.tight_layout()
plt.savefig(f"{CHARTS}/09_top_recommended.png", dpi=150, bbox_inches="tight")
plt.close()

# ══════════════════════════════════════════════════════════════════════════════
#  CHART 10 — Ratings Per User (activity distribution)
# ══════════════════════════════════════════════════════════════════════════════
user_activity = ratings.groupby("userId")["rating"].agg(["count", "mean"]).reset_index()
user_activity = user_activity.merge(users[["userId", "name"]], on="userId")

fig, ax = plt.subplots(figsize=(12, 5))
fig.patch.set_facecolor("#0d0d0d")
colors_act = plt.cm.viridis(user_activity["mean"] / 5.0)
bars = ax.bar(user_activity["name"], user_activity["count"],
              color=colors_act, alpha=0.9, zorder=3)
ax2 = ax.twinx()
ax2.plot(user_activity["name"], user_activity["mean"],
         color=ACCENT, marker="o", linewidth=2, markersize=5, alpha=0.85, zorder=4)
ax2.set_ylabel("Avg Rating", fontsize=10, color=ACCENT)
ax2.tick_params(axis="y", colors=ACCENT)
ax2.set_ylim(2.0, 5.0)
ax.set_xlabel("User", fontsize=11)
ax.set_ylabel("# Ratings", fontsize=11)
ax.set_title("📈  User Rating Activity & Average Rating", fontsize=14, color=ACCENT, pad=14)
ax.tick_params(axis="x", rotation=45, labelsize=8)
ax.grid(axis="y", zorder=0)
plt.tight_layout()
plt.savefig(f"{CHARTS}/10_user_activity.png", dpi=150, bbox_inches="tight")
plt.close()

print("✅ Charts 7–10 saved:")
print("   07_model_comparison.png")
print("   08_user_similarity.png")
print("   09_top_recommended.png")
print("   10_user_activity.png")
