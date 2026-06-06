# Project Report — Movie Recommendation System
**Cognevance AI/ML Internship | Level 1 | June 2026**

---

## 1. Introduction

A recommendation system is a type of information filtering system that predicts and suggests items a user might like based on past behavior and patterns from similar users. This project implements a movie recommendation system using **Collaborative Filtering** — one of the most widely used techniques in industry (used by Netflix, Amazon, Spotify).

The goal is to suggest relevant movies to each user without requiring explicit knowledge of movie content — purely based on how users have rated movies in the past.

---

## 2. Dataset Description

Since the project uses a **synthetic dataset** modeled on MovieLens format:

| Attribute | Details |
|-----------|---------|
| Movies | 50 films spanning 1942–2019 |
| Genres | 18 unique genres |
| Users | 20 users with varied taste profiles |
| Ratings | 693 total (scale: 1.0–5.0, step 0.5) |
| Avg ratings/user | ~34.6 |
| Matrix sparsity | 30.7% |

Genre categories include: Action, Adventure, Animation, Biography, Comedy, Crime, Drama, Family, Fantasy, Film-Noir, History, Horror, Music, Mystery, Romance, Sci-Fi, Thriller, War.

---

## 3. Data Preprocessing

### 3.1 Loading & Inspection
- Loaded `movies.csv`, `ratings.csv`, `users.csv` using Pandas
- Checked for null values → **0 missing values found**
- Checked for duplicate (userId, movieId) pairs → **0 duplicates**

### 3.2 Feature Engineering
- Merged ratings with movie metadata (title, genres)
- Exploded pipe-separated genres into individual rows for genre-level analysis
- Created the **User-Item Matrix** (20 × 50 pivot table) with ratings as values

### 3.3 Statistical Summary
- Mean rating: **3.00** | Std dev: **0.84**
- Min: 1.0 | Max: 5.0 | Median: 3.0

---

## 4. Exploratory Data Analysis

### 4.1 Rating Distribution
Ratings follow a near-normal distribution centered around 3.0 with slight preference for mid-range ratings (2.5–3.5).

### 4.2 Genre Analysis
- **Drama**, **Action**, and **Adventure** are the most frequently rated genres
- **Biography**, **History**, and **Music** genres receive fewer but often higher average ratings
- **Animation** films (Spirited Away, Toy Story, WALL-E) score consistently high

### 4.3 Popular Movies
- Most frequently rated: Inception, The Dark Knight, The Matrix
- Highest average rating: Spirited Away, The Shawshank Redemption, Schindler's List

### 4.4 User Behavior
- All users rate between 28–41 movies
- Users with niche preferences (Animation fans, Horror fans) show tighter rating ranges
- Drama-lovers tend to rate more broadly across categories

---

## 5. Recommendation Algorithms

### 5.1 User-Based Collaborative Filtering

**Concept:** "Users who agreed in the past will agree in the future."

**Steps:**
1. Build the user-item matrix M (20 × 50)
2. Compute cosine similarity between all user pairs → Similarity matrix S (20 × 20)
3. For target user u and unrated movie m:
   - Find top-K most similar users who have rated m
   - Predict rating using mean-centered weighted average:
   
   ```
   pred(u,m) = mean(u) + Σ[sim(u,v) × (r(v,m) - mean(v))] / Σ|sim(u,v)|
   ```
4. Recommend top-N unrated movies by predicted score

**Parameters:** K = 5 similar users

---

### 5.2 Item-Based Collaborative Filtering

**Concept:** "Users like items similar to items they already liked."

**Steps:**
1. Compute cosine similarity between all item (movie) pairs → Item Similarity matrix (50 × 50)
2. For each unrated movie m, find K most similar movies that the user has rated
3. Predict:
   ```
   pred(u,m) = Σ[sim(m,j) × r(u,j)] / Σ|sim(m,j)|
   ```

**Parameters:** K = 10 similar items

---

### 5.3 Hybrid Model

Combines both approaches with a weighted blend:

```
hybrid_score = α × user_based_pred + (1-α) × item_based_pred
```

With **α = 0.55** (slight preference for user-based signals).

---

## 6. Evaluation Results

Evaluated on **138 held-out ratings** (20% of known data).

| Model | MAE | RMSE |
|-------|-----|------|
| User-Based CF | 0.7332 | 0.9022 |
| Item-Based CF | 0.6457 | 0.7966 |
| **Hybrid CF** | **0.6606** | **0.8125** |

**Observations:**
- Item-Based CF achieves the lowest MAE/RMSE individually
- Hybrid model provides balanced predictions and is more robust across diverse user types
- All models perform within acceptable range for a 1–5 scale system (MAE < 1.0)

---

## 7. Sample Recommendations

| User | Genre Preferences | Top Recommendation |
|------|------------------|--------------------|
| Alice | Drama, Romance, Animation | La La Land (2016) |
| Bob | Action, Sci-Fi, Adventure | The Lord of the Rings (2001) |
| Carol | Crime, Thriller, Mystery | The Godfather (1972) |
| David | Animation, Comedy, Family | Pulp Fiction (1994) |
| Frank | Action, Crime, Drama | The Lord of the Rings (2001) |

---

## 8. Visualizations Summary

10 charts were produced covering:
- Rating distributions and statistics
- Genre-level popularity and quality
- User behavior patterns
- Model performance comparison
- User similarity matrix
- Recommendation frequency analysis

---

## 9. Conclusions

1. **Collaborative Filtering** is effective even without content features — purely based on rating patterns
2. **Item-Based CF** edges out User-Based CF on this dataset, likely because item similarities are more stable than user similarities with limited data
3. **Hybrid approach** is recommended for production as it balances both strategies
4. **Sparsity** (30.7%) is manageable; real-world systems (Netflix: >99% sparse) need matrix factorization (SVD, ALS) for scale

---

## 10. Future Improvements

- Implement **Matrix Factorization** (SVD / ALS) for better handling of sparse data
- Add **Content-Based Filtering** using movie genres, cast, director
- Build a **Flask/FastAPI web interface** for interactive recommendations
- Use larger real-world datasets (MovieLens 1M, 25M)
- Add **cold-start handling** for new users with no ratings history

---

*Report prepared for Cognevance AI/ML Internship submission.*
*Contact: support@cognevance.online*
