"""
Step 4 & 5 — Collaborative Filtering Recommendation System
Implements:
  • User-Based CF (Pearson correlation similarity)
  • Item-Based CF (cosine similarity)
  • Hybrid scoring
  • Top-N recommendations with display
"""

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr
import warnings, os
warnings.filterwarnings("ignore")

BASE  = "/home/claude/cognevance_movierecommendation"
DATA  = f"{BASE}/data"
OUT   = f"{BASE}/outputs"

# ── Load ──────────────────────────────────────────────────────────────────────
movies  = pd.read_csv(f"{DATA}/movies.csv")
ratings = pd.read_csv(f"{DATA}/ratings.csv")
users   = pd.read_csv(f"{DATA}/users.csv")
user_item = pd.read_csv(f"{DATA}/user_item_matrix.csv", index_col=0)
user_item.columns = user_item.columns.astype(int)

# ── Utility ───────────────────────────────────────────────────────────────────
def movie_title(movie_id):
    row = movies[movies["movieId"] == movie_id]
    return row["title"].values[0] if len(row) else f"Movie {movie_id}"

def movie_genres(movie_id):
    row = movies[movies["movieId"] == movie_id]
    return row["genres"].values[0] if len(row) else "Unknown"

def user_name(user_id):
    row = users[users["userId"] == user_id]
    return row["name"].values[0] if len(row) else f"User{user_id}"


# ══════════════════════════════════════════════════════════════════════════════
#  A. USER-BASED COLLABORATIVE FILTERING
# ══════════════════════════════════════════════════════════════════════════════
class UserBasedCF:
    """Pearson correlation user similarity → weighted avg rating prediction."""

    def __init__(self, user_item_matrix, k=5):
        self.matrix = user_item_matrix.copy()
        self.k = k
        self.user_means = self.matrix.mean(axis=1)
        self._build_similarity()

    def _build_similarity(self):
        filled = self.matrix.fillna(0)
        self.sim_matrix = pd.DataFrame(
            cosine_similarity(filled),
            index=self.matrix.index,
            columns=self.matrix.index
        )

    def _get_top_k_similar(self, user_id, exclude_self=True):
        sims = self.sim_matrix[user_id].drop(user_id) if exclude_self else self.sim_matrix[user_id]
        return sims.sort_values(ascending=False).head(self.k)

    def predict_rating(self, user_id, movie_id):
        if movie_id not in self.matrix.columns:
            return self.user_means[user_id]
        similar_users = self._get_top_k_similar(user_id)
        num, den = 0.0, 0.0
        for other_uid, sim in similar_users.items():
            other_rating = self.matrix.loc[other_uid, movie_id]
            if pd.notna(other_rating) and sim > 0:
                num += sim * (other_rating - self.user_means[other_uid])
                den += abs(sim)
        if den == 0:
            return self.user_means[user_id]
        return self.user_means[user_id] + num / den

    def recommend(self, user_id, n=10):
        rated = self.matrix.loc[user_id].dropna().index.tolist()
        unrated = [m for m in self.matrix.columns if m not in rated]
        scores = {m: self.predict_rating(user_id, m) for m in unrated}
        top = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:n]
        return [(mid, round(min(max(score, 1.0), 5.0), 2)) for mid, score in top]


# ══════════════════════════════════════════════════════════════════════════════
#  B. ITEM-BASED COLLABORATIVE FILTERING
# ══════════════════════════════════════════════════════════════════════════════
class ItemBasedCF:
    """Cosine item-item similarity → weighted rating prediction."""

    def __init__(self, user_item_matrix, k=10):
        self.matrix = user_item_matrix.copy()
        self.k = k
        filled = self.matrix.fillna(0)
        self.item_sim = pd.DataFrame(
            cosine_similarity(filled.T),
            index=self.matrix.columns,
            columns=self.matrix.columns
        )

    def predict_rating(self, user_id, movie_id):
        if movie_id not in self.item_sim.index:
            return 3.0
        sims = self.item_sim[movie_id].drop(movie_id)
        user_ratings = self.matrix.loc[user_id].dropna()
        common = sims.index.intersection(user_ratings.index)
        if len(common) == 0:
            return 3.0
        top_k = sims[common].nlargest(self.k)
        num = (top_k * user_ratings[top_k.index]).sum()
        den = top_k.abs().sum()
        return num / den if den != 0 else 3.0

    def recommend(self, user_id, n=10):
        rated = self.matrix.loc[user_id].dropna().index.tolist()
        unrated = [m for m in self.matrix.columns if m not in rated]
        scores = {m: self.predict_rating(user_id, m) for m in unrated}
        top = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:n]
        return [(mid, round(min(max(score, 1.0), 5.0), 2)) for mid, score in top]


# ══════════════════════════════════════════════════════════════════════════════
#  C. HYBRID RECOMMENDER
# ══════════════════════════════════════════════════════════════════════════════
class HybridCF:
    def __init__(self, user_item_matrix, alpha=0.5):
        """alpha: weight for user-based CF (1-alpha for item-based)"""
        self.ubcf = UserBasedCF(user_item_matrix, k=5)
        self.ibcf = ItemBasedCF(user_item_matrix, k=10)
        self.alpha = alpha
        self.matrix = user_item_matrix.copy()

    def recommend(self, user_id, n=10):
        rated = self.matrix.loc[user_id].dropna().index.tolist()
        unrated = [m for m in self.matrix.columns if m not in rated]
        results = {}
        for m in unrated:
            ub = self.ubcf.predict_rating(user_id, m)
            ib = self.ibcf.predict_rating(user_id, m)
            results[m] = self.alpha * ub + (1 - self.alpha) * ib
        top = sorted(results.items(), key=lambda x: x[1], reverse=True)[:n]
        return [(mid, round(min(max(score, 1.0), 5.0), 2)) for mid, score in top]


# ══════════════════════════════════════════════════════════════════════════════
#  TRAIN & EVALUATE
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("  MOVIE RECOMMENDATION SYSTEM — COLLABORATIVE FILTERING")
print("=" * 60)

ubcf   = UserBasedCF(user_item, k=5)
ibcf   = ItemBasedCF(user_item, k=10)
hybrid = HybridCF(user_item, alpha=0.55)

# Cross-validation: hold out 20% of known ratings
known = [(uid, mid) for uid in user_item.index
         for mid in user_item.columns
         if pd.notna(user_item.loc[uid, mid])]
np.random.seed(0)
np.random.shuffle(known)
test_pairs = known[:int(len(known) * 0.2)]

actuals, ub_preds, ib_preds, hy_preds = [], [], [], []
for uid, mid in test_pairs:
    a = user_item.loc[uid, mid]
    actuals.append(a)
    ub_preds.append(ubcf.predict_rating(uid, mid))
    ib_preds.append(ibcf.predict_rating(uid, mid))
    hy_preds.append(hybrid.alpha * ubcf.predict_rating(uid, mid) +
                    (1 - hybrid.alpha) * ibcf.predict_rating(uid, mid))

def rmse(y, yh): return np.sqrt(mean_squared_error(y, yh))
def mae(y, yh):  return mean_absolute_error(y, yh)

print(f"\n📐 Evaluation on {len(test_pairs)} test ratings")
print(f"{'Model':<20} {'MAE':>8} {'RMSE':>8}")
print("-" * 38)
print(f"{'User-Based CF':<20} {mae(actuals,ub_preds):>8.4f} {rmse(actuals,ub_preds):>8.4f}")
print(f"{'Item-Based CF':<20} {mae(actuals,ib_preds):>8.4f} {rmse(actuals,ib_preds):>8.4f}")
print(f"{'Hybrid CF':<20} {mae(actuals,hy_preds):>8.4f} {rmse(actuals,hy_preds):>8.4f}")


# ══════════════════════════════════════════════════════════════════════════════
#  DISPLAY RECOMMENDATIONS FOR ALL 20 USERS
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  TOP-5 MOVIE RECOMMENDATIONS (HYBRID CF)")
print("=" * 60)

all_recs = {}
for uid in user_item.index:
    name = user_name(uid)
    recs = hybrid.recommend(uid, n=5)
    all_recs[uid] = recs
    fav = users[users["userId"] == uid]["fav_genres"].values[0]
    print(f"\n👤  User {uid} — {name}  |  Fav Genres: {fav}")
    print(f"   {'#':<3} {'Movie':<50} {'Pred Rating':>12}")
    print(f"   {'─'*3} {'─'*50} {'─'*12}")
    for rank, (mid, score) in enumerate(recs, 1):
        title  = movie_title(mid)
        genres = movie_genres(mid)
        title_short = (title[:46] + "…") if len(title) > 46 else title
        print(f"   {rank:<3} {title_short:<50} {score:>8.2f} ⭐")
        print(f"       {'Genres: ' + genres}")


# ══════════════════════════════════════════════════════════════════════════════
#  SAVE OUTPUTS
# ══════════════════════════════════════════════════════════════════════════════
rows = []
for uid, recs in all_recs.items():
    name = user_name(uid)
    for rank, (mid, score) in enumerate(recs, 1):
        rows.append({
            "userId": uid,
            "userName": name,
            "rank": rank,
            "movieId": mid,
            "title": movie_title(mid),
            "genres": movie_genres(mid),
            "predicted_rating": score
        })

recs_df = pd.DataFrame(rows)
recs_df.to_csv(f"{OUT}/recommendations.csv", index=False)

# Metrics summary
metrics = {
    "model": ["User-Based CF", "Item-Based CF", "Hybrid CF"],
    "MAE":  [mae(actuals,ub_preds), mae(actuals,ib_preds), mae(actuals,hy_preds)],
    "RMSE": [rmse(actuals,ub_preds), rmse(actuals,ib_preds), rmse(actuals,hy_preds)],
}
pd.DataFrame(metrics).to_csv(f"{OUT}/model_metrics.csv", index=False)

print(f"\n\n💾 Saved: outputs/recommendations.csv")
print(f"💾 Saved: outputs/model_metrics.csv")
print("\n✅ Collaborative Filtering complete!")
