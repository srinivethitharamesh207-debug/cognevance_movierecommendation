# 🎬 Movie Recommendation System
> **Cognevance AI/ML Internship — Level 1 Project**

A collaborative filtering-based movie recommendation system that predicts and suggests movies tailored to individual user preferences using User-Based CF, Item-Based CF, and a Hybrid model.

---

## 📁 Repository Structure

```
cognevance_movierecommendation/
│
├── data/
│   ├── movies.csv              # 50 movies with titles & genres
│   ├── ratings.csv             # 693 user-movie ratings
│   ├── users.csv               # 20 users with genre preferences
│   ├── full_merged.csv         # Merged ratings + movie info
│   └── user_item_matrix.csv    # Pivot table for CF algorithms
│
├── src/
│   ├── generate_dataset.py     # Synthetic MovieLens-style data generator
│   ├── preprocess_and_eda.py   # Cleaning, EDA, and 6 visualizations
│   ├── recommendation_engine.py# User-Based, Item-Based & Hybrid CF
│   └── visualizations.py       # Model comparison & additional charts
│
├── outputs/
│   ├── recommendations.csv     # Top-5 recommendations for all 20 users
│   ├── model_metrics.csv       # MAE & RMSE for all 3 models
│   └── charts/                 # 10 visualization PNG files
│
├── reports/
│   └── project_report.md       # Detailed project report
│
└── README.md
```

---

## 🚀 Project Workflow

### Step 1 — Dataset
- Synthetic dataset inspired by **MovieLens** format
- **50 movies** across genres: Action, Drama, Sci-Fi, Animation, Thriller, etc.
- **20 users** with distinct genre preferences
- **693 ratings** (1.0–5.0 scale, 0.5 increments) — avg 34.6 per user
- Sparsity: ~30.7% (realistic for recommender systems)

### Step 2 — Preprocessing
- Null value check (0 missing values)
- Duplicate detection and removal
- User-item pivot matrix construction
- Genre explosion for per-genre analytics

### Step 3 — Exploratory Data Analysis
- Rating distribution analysis (mean: 3.0)
- Genre popularity and average ratings
- User activity patterns
- Sparsity analysis

### Step 4 — Recommendation Algorithms

#### A) User-Based Collaborative Filtering
- Computes **cosine similarity** between users
- Finds top-K similar users (K=5)
- Predicts rating using weighted average of similar users' ratings
- Adjusts for per-user rating bias (mean-centered)

#### B) Item-Based Collaborative Filtering
- Computes **cosine similarity** between items
- For each unrated movie, finds K most similar rated movies
- Predicts rating as similarity-weighted average

#### C) Hybrid Model (α=0.55)
- Combines User-Based (55%) + Item-Based (45%) predictions
- Best of both approaches — reduces variance

### Step 5 — Model Evaluation (20% hold-out)

| Model         | MAE    | RMSE   |
|---------------|--------|--------|
| User-Based CF | 0.7332 | 0.9022 |
| Item-Based CF | 0.6457 | 0.7966 |
| **Hybrid CF** | **0.6606** | **0.8125** |

---

## 🛠️ Technologies Used

| Tool | Purpose |
|------|---------|
| Python 3.12 | Core language |
| Pandas | Data manipulation |
| NumPy | Numerical computing |
| Scikit-learn | Cosine similarity, metrics |
| SciPy | Pearson correlation |
| Matplotlib | Custom dark-theme visualizations |
| Seaborn | Heatmaps |

---

## 📊 Visualizations (10 charts)

| # | Chart | Description |
|---|-------|-------------|
| 01 | Rating Distribution | Bar chart of all rating values |
| 02 | Top 15 Most Rated | Movies with most user engagement |
| 03 | Top 15 Highest Rated | Best avg-rated movies (≥5 ratings) |
| 04 | Genre Popularity | Rating count per genre |
| 05 | User-Movie Heatmap | Ratings matrix visualization |
| 06 | Avg Rating by Genre | Which genres get rated best |
| 07 | Model Comparison | MAE & RMSE side-by-side |
| 08 | User Similarity | Cosine similarity matrix heatmap |
| 09 | Top Recommended | Most frequently recommended movies |
| 10 | User Activity | Ratings count + avg per user |

---

## ⚙️ How to Run

```bash
# 1. Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn scipy

# 2. Generate dataset
python src/generate_dataset.py

# 3. Preprocess & EDA
python src/preprocess_and_eda.py

# 4. Run recommendation engine
python src/recommendation_engine.py

# 5. Generate additional charts
python src/visualizations.py
```

---

## 📤 Expected Outputs

- `outputs/recommendations.csv` — Top-5 movies for each of 20 users
- `outputs/model_metrics.csv`   — MAE/RMSE evaluation results
- `outputs/charts/*.png`        — 10 visualization charts

---

## 👤 Author

**Srinivethitha Ramesh**
Cognevance AI/ML Internship — Level 1
Repository: `cognevance_movierecommendation`
