"""
Dataset Generator — MovieLens-style synthetic dataset
Simulates realistic movie ratings with genre preferences and rating patterns.
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)

# ── Movies ────────────────────────────────────────────────────────────────────
movies_data = [
    (1,  "The Shawshank Redemption (1994)", "Drama"),
    (2,  "The Godfather (1972)",             "Crime|Drama"),
    (3,  "The Dark Knight (2008)",            "Action|Crime|Drama"),
    (4,  "Pulp Fiction (1994)",               "Crime|Drama|Thriller"),
    (5,  "Forrest Gump (1994)",               "Comedy|Drama|Romance"),
    (6,  "Inception (2010)",                  "Action|Adventure|Sci-Fi"),
    (7,  "The Matrix (1999)",                 "Action|Sci-Fi"),
    (8,  "Goodfellas (1990)",                 "Biography|Crime|Drama"),
    (9,  "Interstellar (2014)",               "Adventure|Drama|Sci-Fi"),
    (10, "Fight Club (1999)",                 "Drama|Mystery|Thriller"),
    (11, "The Silence of the Lambs (1991)",   "Crime|Drama|Thriller"),
    (12, "Schindler's List (1993)",            "Biography|Drama|History"),
    (13, "The Lord of the Rings: FOTR (2001)","Adventure|Drama|Fantasy"),
    (14, "Star Wars: A New Hope (1977)",       "Action|Adventure|Fantasy"),
    (15, "Avengers: Endgame (2019)",           "Action|Adventure|Drama"),
    (16, "Joker (2019)",                       "Crime|Drama|Thriller"),
    (17, "Parasite (2019)",                    "Drama|Thriller"),
    (18, "Whiplash (2014)",                    "Drama|Music"),
    (19, "La La Land (2016)",                  "Comedy|Drama|Music|Romance"),
    (20, "Get Out (2017)",                     "Horror|Mystery|Thriller"),
    (21, "Blade Runner 2049 (2017)",           "Drama|Mystery|Sci-Fi"),
    (22, "Mad Max: Fury Road (2015)",          "Action|Adventure|Sci-Fi"),
    (23, "Coco (2017)",                        "Animation|Adventure|Comedy"),
    (24, "Spider-Man: Into the Spider-Verse (2018)", "Animation|Action|Adventure"),
    (25, "Your Name (2016)",                   "Animation|Drama|Fantasy|Romance"),
    (26, "Spirited Away (2001)",               "Animation|Adventure|Family|Fantasy"),
    (27, "Toy Story (1995)",                   "Animation|Adventure|Comedy"),
    (28, "Up (2009)",                          "Animation|Adventure|Comedy|Drama"),
    (29, "WALL-E (2008)",                      "Animation|Adventure|Family|Romance|Sci-Fi"),
    (30, "The Lion King (1994)",               "Animation|Adventure|Drama|Family"),
    (31, "Titanic (1997)",                     "Drama|Romance"),
    (32, "Avatar (2009)",                      "Action|Adventure|Fantasy|Sci-Fi"),
    (33, "Jurassic Park (1993)",               "Action|Adventure|Sci-Fi|Thriller"),
    (34, "Home Alone (1990)",                  "Comedy|Family"),
    (35, "The Truman Show (1998)",             "Comedy|Drama|Sci-Fi"),
    (36, "Memento (2000)",                     "Mystery|Thriller"),
    (37, "The Prestige (2006)",                "Drama|Mystery|Sci-Fi|Thriller"),
    (38, "No Country for Old Men (2007)",      "Crime|Drama|Thriller"),
    (39, "There Will Be Blood (2007)",         "Drama"),
    (40, "2001: A Space Odyssey (1968)",       "Adventure|Sci-Fi"),
    (41, "Casablanca (1942)",                  "Drama|Romance|War"),
    (42, "Vertigo (1958)",                     "Mystery|Romance|Thriller"),
    (43, "Psycho (1960)",                      "Horror|Mystery|Thriller"),
    (44, "Rear Window (1954)",                 "Mystery|Thriller"),
    (45, "Sunset Boulevard (1950)",            "Drama|Film-Noir"),
    (46, "Alien (1979)",                       "Horror|Sci-Fi"),
    (47, "The Terminator (1984)",              "Action|Sci-Fi"),
    (48, "Back to the Future (1985)",          "Adventure|Comedy|Sci-Fi"),
    (49, "E.T. (1982)",                        "Family|Fantasy|Sci-Fi"),
    (50, "Raiders of the Lost Ark (1981)",     "Action|Adventure"),
]

movies_df = pd.DataFrame(movies_data, columns=["movieId", "title", "genres"])

# ── User profiles with genre preferences ─────────────────────────────────────
user_profiles = {
    1:  {"name": "Alice",   "fav_genres": ["Drama", "Romance", "Animation"]},
    2:  {"name": "Bob",     "fav_genres": ["Action", "Sci-Fi", "Adventure"]},
    3:  {"name": "Carol",   "fav_genres": ["Crime", "Thriller", "Mystery"]},
    4:  {"name": "David",   "fav_genres": ["Animation", "Comedy", "Family"]},
    5:  {"name": "Eve",     "fav_genres": ["Sci-Fi", "Drama", "Mystery"]},
    6:  {"name": "Frank",   "fav_genres": ["Action", "Crime", "Drama"]},
    7:  {"name": "Grace",   "fav_genres": ["Romance", "Drama", "Music"]},
    8:  {"name": "Hank",    "fav_genres": ["Horror", "Thriller", "Mystery"]},
    9:  {"name": "Iris",    "fav_genres": ["Animation", "Fantasy", "Adventure"]},
    10: {"name": "Jack",    "fav_genres": ["Biography", "History", "Drama"]},
    11: {"name": "Kara",    "fav_genres": ["Comedy", "Romance", "Music"]},
    12: {"name": "Leo",     "fav_genres": ["Action", "Adventure", "Fantasy"]},
    13: {"name": "Maya",    "fav_genres": ["Drama", "Thriller", "Crime"]},
    14: {"name": "Nate",    "fav_genres": ["Sci-Fi", "Action", "Adventure"]},
    15: {"name": "Olivia",  "fav_genres": ["Drama", "Romance", "Fantasy"]},
    16: {"name": "Paul",    "fav_genres": ["Crime", "Drama", "Thriller"]},
    17: {"name": "Quinn",   "fav_genres": ["Animation", "Comedy", "Adventure"]},
    18: {"name": "Rosa",    "fav_genres": ["Music", "Drama", "Romance"]},
    19: {"name": "Sam",     "fav_genres": ["Horror", "Sci-Fi", "Mystery"]},
    20: {"name": "Tina",    "fav_genres": ["Family", "Animation", "Comedy"]},
}

def genre_match_score(user_genres, movie_genres):
    movie_genre_list = movie_genres.split("|")
    matches = sum(1 for g in user_genres if g in movie_genre_list)
    return matches / len(user_genres)

ratings = []
for user_id, profile in user_profiles.items():
    # Each user rates ~30-40 movies
    n_ratings = np.random.randint(28, 42)
    rated_movies = np.random.choice(movies_df["movieId"].values, size=n_ratings, replace=False)
    for movie_id in rated_movies:
        movie_genres = movies_df[movies_df["movieId"] == movie_id]["genres"].values[0]
        match = genre_match_score(profile["fav_genres"], movie_genres)
        base = 2.5 + match * 2.0
        rating = round(np.clip(base + np.random.normal(0, 0.6), 1.0, 5.0) * 2) / 2
        timestamp = np.random.randint(1000000000, 1700000000)
        ratings.append((user_id, movie_id, rating, timestamp))

ratings_df = pd.DataFrame(ratings, columns=["userId", "movieId", "rating", "timestamp"])

# ── Save ──────────────────────────────────────────────────────────────────────
out = "/home/claude/cognevance_movierecommendation/data"
movies_df.to_csv(f"{out}/movies.csv", index=False)
ratings_df.to_csv(f"{out}/ratings.csv", index=False)

users_df = pd.DataFrame([
    {"userId": uid, "name": p["name"], "fav_genres": "|".join(p["fav_genres"])}
    for uid, p in user_profiles.items()
])
users_df.to_csv(f"{out}/users.csv", index=False)

print(f"✅ movies.csv      → {len(movies_df)} movies")
print(f"✅ ratings.csv     → {len(ratings_df)} ratings")
print(f"✅ users.csv       → {len(users_df)} users")
print(f"   avg ratings/user: {len(ratings_df)/len(users_df):.1f}")
