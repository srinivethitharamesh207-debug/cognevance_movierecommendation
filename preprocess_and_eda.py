"""
Step 2 & 3 — Data Preprocessing + EDA
Cleans data, analyzes ratings and genres, prepares user-item matrix.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
import warnings, os
warnings.filterwarnings("ignore")

BASE   = "/home/claude/cognevance_movierecommendation"
CHARTS = f"{BASE}/outputs/charts"
DATA   = f"{BASE}/data"

# ── Fonts / style ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0d0d0d",
    "axes.facecolor":   "#161616",
    "axes.edgecolor":   "#333",
    "text.color":       "#e8e8e8",
    "axes.labelcolor":  "#e8e8e8",
    "xtick.color":      "#aaa",
    "ytick.color":      "#aaa",
    "grid.color":       "#2a2a2a",
    "grid.linewidth":   0.6,
    "font.family":      "monospace",
})
ACCENT = "#f5c518"   # IMDb gold
PINK   = "#e879a0"
CYAN   = "#38bdf8"

# ── Load ──────────────────────────────────────────────────────────────────────
movies  = pd.read_csv(f"{DATA}/movies.csv")
ratings = pd.read_csv(f"{DATA}/ratings.csv")
users   = pd.read_csv(f"{DATA}/users.csv")

print("=" * 55)
print("  MOVIE RECOMMENDATION SYSTEM — DATA PREPROCESSING")
print("=" * 55)

# ── 1. Basic info ─────────────────────────────────────────────────────────────
print(f"\n📊 Dataset Shape")
print(f"   Movies  : {movies.shape[0]} rows × {movies.shape[1]} cols")
print(f"   Ratings : {ratings.shape[0]} rows × {ratings.shape[1]} cols")
print(f"   Users   : {users.shape[0]} rows × {users.shape[1]} cols")

# ── 2. Null check ─────────────────────────────────────────────────────────────
print(f"\n🔍 Missing Values")
for df, name in [(movies, "movies"), (ratings, "ratings")]:
    nulls = df.isnull().sum().sum()
    print(f"   {name}: {nulls} nulls")

# ── 3. Rating stats ───────────────────────────────────────────────────────────
print(f"\n⭐ Rating Statistics")
print(ratings["rating"].describe().to_string())

# ── 4. Duplicates ─────────────────────────────────────────────────────────────
dups = ratings.duplicated(subset=["userId", "movieId"]).sum()
print(f"\n🔄 Duplicate (userId, movieId) pairs: {dups}")
ratings = ratings.drop_duplicates(subset=["userId", "movieId"])

# ── 5. Merge ──────────────────────────────────────────────────────────────────
full = ratings.merge(movies, on="movieId")
print(f"\n✅ Merged dataset: {full.shape[0]} rows")

# ── 6. Genre explosion ────────────────────────────────────────────────────────
genre_expanded = full.copy()
genre_expanded["genre_list"] = genre_expanded["genres"].str.split("|")
genre_exploded = genre_expanded.explode("genre_list")

# ── 7. User-item matrix ───────────────────────────────────────────────────────
user_item = ratings.pivot_table(index="userId", columns="movieId", values="rating")
sparsity  = 1 - user_item.notna().sum().sum() / (user_item.shape[0] * user_item.shape[1])
print(f"\n📐 User-Item Matrix: {user_item.shape[0]} users × {user_item.shape[1]} movies")
print(f"   Sparsity: {sparsity:.1%}")

# ── Save preprocessed data ────────────────────────────────────────────────────
full.to_csv(f"{DATA}/full_merged.csv", index=False)
user_item.to_csv(f"{DATA}/user_item_matrix.csv")
print(f"\n💾 Saved: full_merged.csv, user_item_matrix.csv")

# ══════════════════════════════════════════════════════════════════════════════
#  CHART 1 — Rating Distribution
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10, 5))
fig.patch.set_facecolor("#0d0d0d")
vals = ratings["rating"].value_counts().sort_index()
bars = ax.bar(vals.index, vals.values, width=0.35,
              color=ACCENT, alpha=0.85, zorder=3)
for bar in bars:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 3,
            str(int(h)), ha="center", va="bottom", fontsize=9, color="#ccc")
ax.set_xlabel("Rating", fontsize=11)
ax.set_ylabel("Number of Ratings", fontsize=11)
ax.set_title("⭐  Rating Distribution", fontsize=14, color=ACCENT, pad=14)
ax.grid(axis="y", zorder=0)
ax.set_xticks(vals.index)
plt.tight_layout()
plt.savefig(f"{CHARTS}/01_rating_distribution.png", dpi=150, bbox_inches="tight")
plt.close()

# ══════════════════════════════════════════════════════════════════════════════
#  CHART 2 — Top 15 Most Rated Movies
# ══════════════════════════════════════════════════════════════════════════════
top_rated_count = full.groupby("title")["rating"].count().sort_values(ascending=False).head(15)
short_titles = [t[:35] + "…" if len(t) > 35 else t for t in top_rated_count.index]

fig, ax = plt.subplots(figsize=(11, 7))
fig.patch.set_facecolor("#0d0d0d")
colors = [ACCENT if i == 0 else CYAN if i < 3 else "#4a9eff" for i in range(15)]
bars = ax.barh(range(15), top_rated_count.values, color=colors, alpha=0.88)
ax.set_yticks(range(15))
ax.set_yticklabels(short_titles, fontsize=8.5)
ax.invert_yaxis()
for i, (bar, val) in enumerate(zip(bars, top_rated_count.values)):
    ax.text(val + 0.3, bar.get_y() + bar.get_height()/2,
            str(val), va="center", fontsize=8, color="#ccc")
ax.set_xlabel("Number of Ratings", fontsize=11)
ax.set_title("🎬  Top 15 Most Rated Movies", fontsize=14, color=ACCENT, pad=14)
ax.grid(axis="x", zorder=0)
plt.tight_layout()
plt.savefig(f"{CHARTS}/02_top_rated_movies.png", dpi=150, bbox_inches="tight")
plt.close()

# ══════════════════════════════════════════════════════════════════════════════
#  CHART 3 — Top 15 Highest Avg Rated Movies (≥5 ratings)
# ══════════════════════════════════════════════════════════════════════════════
avg_ratings = full.groupby("title").agg(
    avg_rating=("rating", "mean"),
    count=("rating", "count")
).reset_index()
qualified = avg_ratings[avg_ratings["count"] >= 5].sort_values("avg_rating", ascending=False).head(15)
short_q = [t[:35] + "…" if len(t) > 35 else t for t in qualified["title"]]

fig, ax = plt.subplots(figsize=(11, 7))
fig.patch.set_facecolor("#0d0d0d")
cmap_vals = [ACCENT if v >= 4.5 else PINK if v >= 4.0 else "#7cb4e8" for v in qualified["avg_rating"]]
bars = ax.barh(range(len(qualified)), qualified["avg_rating"].values, color=cmap_vals, alpha=0.88)
ax.set_yticks(range(len(qualified)))
ax.set_yticklabels(short_q, fontsize=8.5)
ax.invert_yaxis()
ax.set_xlim(3.0, 5.2)
for i, (bar, val) in enumerate(zip(bars, qualified["avg_rating"].values)):
    ax.text(val + 0.02, bar.get_y() + bar.get_height()/2,
            f"{val:.2f}★", va="center", fontsize=8, color="#ccc")
ax.set_xlabel("Average Rating", fontsize=11)
ax.set_title("🏆  Top 15 Highest Rated Movies (≥5 ratings)", fontsize=14, color=ACCENT, pad=14)
ax.grid(axis="x", zorder=0)
plt.tight_layout()
plt.savefig(f"{CHARTS}/03_highest_avg_rated.png", dpi=150, bbox_inches="tight")
plt.close()

# ══════════════════════════════════════════════════════════════════════════════
#  CHART 4 — Genre Popularity
# ══════════════════════════════════════════════════════════════════════════════
genre_counts = genre_exploded["genre_list"].value_counts().head(14)
fig, ax = plt.subplots(figsize=(10, 6))
fig.patch.set_facecolor("#0d0d0d")
palette = plt.cm.plasma(np.linspace(0.15, 0.85, len(genre_counts)))
bars = ax.bar(range(len(genre_counts)), genre_counts.values, color=palette, alpha=0.9, zorder=3)
ax.set_xticks(range(len(genre_counts)))
ax.set_xticklabels(genre_counts.index, rotation=40, ha="right", fontsize=9)
for bar in bars:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 2,
            str(h), ha="center", fontsize=8, color="#ccc")
ax.set_ylabel("Number of Ratings", fontsize=11)
ax.set_title("🎭  Genre Popularity by Rating Count", fontsize=14, color=ACCENT, pad=14)
ax.grid(axis="y", zorder=0)
plt.tight_layout()
plt.savefig(f"{CHARTS}/04_genre_popularity.png", dpi=150, bbox_inches="tight")
plt.close()

# ══════════════════════════════════════════════════════════════════════════════
#  CHART 5 — User Rating Activity Heatmap
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(14, 6))
fig.patch.set_facecolor("#0d0d0d")
sns.heatmap(
    user_item.fillna(0).iloc[:, :30],
    ax=ax, cmap="YlOrRd", linewidths=0.3, linecolor="#0d0d0d",
    cbar_kws={"label": "Rating", "shrink": 0.6},
    vmin=0, vmax=5
)
ax.set_title("🗺  User-Movie Rating Heatmap (first 30 movies)", fontsize=14, color=ACCENT, pad=14)
ax.set_xlabel("Movie ID", fontsize=10)
ax.set_ylabel("User ID", fontsize=10)
ax.tick_params(labelsize=7)
plt.tight_layout()
plt.savefig(f"{CHARTS}/05_user_rating_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()

# ══════════════════════════════════════════════════════════════════════════════
#  CHART 6 — Avg Genre Rating
# ══════════════════════════════════════════════════════════════════════════════
genre_avg = genre_exploded.groupby("genre_list")["rating"].mean().sort_values(ascending=False).head(12)
fig, ax = plt.subplots(figsize=(10, 5))
fig.patch.set_facecolor("#0d0d0d")
colors2 = plt.cm.cool(np.linspace(0.1, 0.9, len(genre_avg)))
ax.barh(range(len(genre_avg)), genre_avg.values, color=colors2, alpha=0.9)
ax.set_yticks(range(len(genre_avg)))
ax.set_yticklabels(genre_avg.index, fontsize=10)
ax.invert_yaxis()
ax.set_xlim(2.5, 5.0)
for i, val in enumerate(genre_avg.values):
    ax.text(val + 0.03, i, f"{val:.2f}", va="center", fontsize=9, color="#ccc")
ax.set_xlabel("Average Rating", fontsize=11)
ax.set_title("📊  Average Rating by Genre", fontsize=14, color=ACCENT, pad=14)
ax.grid(axis="x")
plt.tight_layout()
plt.savefig(f"{CHARTS}/06_avg_genre_rating.png", dpi=150, bbox_inches="tight")
plt.close()

print("\n✅ All 6 charts saved to outputs/charts/")
print("   01_rating_distribution.png")
print("   02_top_rated_movies.png")
print("   03_highest_avg_rated.png")
print("   04_genre_popularity.png")
print("   05_user_rating_heatmap.png")
print("   06_avg_genre_rating.png")
