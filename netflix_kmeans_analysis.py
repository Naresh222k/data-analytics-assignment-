"""
Netflix Movies & TV Shows - catalogue analytics (CSE431A, Part B)
Run:  python netflix_kmeans_analysis.py netflix_titles.csv
Needs: pandas, numpy, scikit-learn, matplotlib
Prints a "SLIDE FILL SHEET" with every number that is highlighted (▲) in the deck.
Charts are saved as PNG files next to the script.
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
from sklearn.model_selection import KFold

CSV = sys.argv[1] if len(sys.argv) > 1 else "netflix_titles.csv"
SEED = 42
df = pd.read_csv(CSV)
print("Shape:", df.shape)

# ------------------------------------------------------------------ B.1.2 cleaning
print("\n--- Missing values (raw) ---")
print(df.isna().sum()[df.isna().sum() > 0])
print("Total missing cells:", int(df.isna().sum().sum()))
print("Duplicate rows:", int(df.duplicated().sum()), "| duplicate show_id:", int(df["show_id"].duplicated().sum()))

df = df.drop_duplicates().copy()
for c in ["type", "director", "cast", "country", "date_added", "rating", "duration", "listed_in"]:
    df[c] = df[c].astype("string").str.strip()

# 3 titles have a runtime in the rating column and a blank duration -> move it
bad = df["rating"].str.contains("min", na=False)
print("Runtimes found in rating column:", int(bad.sum()))
df.loc[bad & df["duration"].isna(), "duration"] = df.loc[bad, "rating"]
df.loc[bad, "rating"] = pd.NA
for c in ["director", "cast", "country", "rating"]:
    df[c] = df[c].fillna("Unknown")

df["date_added"] = pd.to_datetime(df["date_added"], errors="coerce")
df["year_added"] = df["date_added"].dt.year
df["is_tv"] = (df["type"] == "TV Show").astype(int)
df["minutes"] = np.where(df["is_tv"] == 0, df["duration"].str.extract(r"(\d+)")[0].astype(float), np.nan)
df["seasons"] = np.where(df["is_tv"] == 1, df["duration"].str.extract(r"(\d+)")[0].astype(float), np.nan)
df["runtime"] = df["minutes"].fillna(df["seasons"])

level = {"TV-Y": 0, "TV-Y7": 0, "TV-Y7-FV": 0, "TV-G": 0, "G": 0,
         "TV-PG": 1, "PG": 1, "TV-14": 2, "PG-13": 2, "TV-MA": 3, "R": 3, "NC-17": 3}
df["rating_level"] = df["rating"].map(level)          # NR / UR / Unknown -> NaN
df["rating_level"] = df["rating_level"].fillna(df["rating_level"].median())
# runtime z-scored within content type (minutes and seasons are different units)
df["runtime_z"] = df.groupby("is_tv")["runtime"].transform(lambda s: (s - s.mean()) / s.std())
df["runtime_z"] = df["runtime_z"].fillna(0)
df = df.set_index("show_id")

# ------------------------------------------------------------------ B.1.2 descriptive statistics
print("\n=== Type split ===")
print(df["type"].value_counts(), (df["type"].value_counts(normalize=True) * 100).round(1))
print("\n=== Top ratings ===");   print(df["rating"].value_counts().head(8))
print("\n=== Top countries (raw single/multi label) ===")
raw_country = df["country"][df["country"] != "Unknown"]
print(raw_country.value_counts().head(5))

def describe(name, s):
    s = s.dropna()
    q1, q3 = s.quantile([.25, .75])
    print(f"{name:22s} n={len(s):5d} mean={s.mean():8.2f} median={s.median():7.1f} "
          f"mode={s.mode().iloc[0]:7.1f} std={s.std():7.2f} IQR={q3 - q1:6.1f} min={s.min()} max={s.max()}")
print("\n=== Summary statistics table (slide 6) ===")
describe("release_year", df["release_year"])
describe("Movie duration (min)", df["minutes"])
describe("TV Show seasons", df["seasons"])

# ------------------------------------------------------------------ B.1.3 K-Means
FEATURES = ["release_year", "runtime_z", "rating_level", "is_tv"]
def scale(frame, cols=FEATURES):
    return StandardScaler().fit_transform(frame[cols])
X = scale(df)

rows = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
    rows.append((k, silhouette_score(X, km.labels_, sample_size=5000, random_state=SEED),
                 davies_bouldin_score(X, km.labels_), km.inertia_))
sweep = pd.DataFrame(rows, columns=["k", "silhouette", "davies_bouldin", "inertia"]).set_index("k")
print("\n=== k sweep (slide 9 / 10) ===");  print(sweep.round(3))

baseline = sweep.loc[2]
best_k = int(sweep.loc[3:].silhouette.idxmax())       # best k among 3..8, compared with the k=2 baseline
final = KMeans(n_clusters=best_k, n_init=10, random_state=SEED).fit(X)
df["cluster"] = final.labels_
print(f"\nBaseline k=2  : silhouette={baseline.silhouette:.3f}  DB={baseline.davies_bouldin:.3f}")
print(f"Chosen  k={best_k}: silhouette={sweep.loc[best_k].silhouette:.3f}  DB={sweep.loc[best_k].davies_bouldin:.3f}  inertia={sweep.loc[best_k].inertia:,.0f}")

profile = df.groupby("cluster").agg(
    titles=("type", "size"), pct_tv=("is_tv", lambda s: round(100 * s.mean(), 1)),
    mean_year=("release_year", "mean"), median_minutes=("minutes", "median"),
    median_seasons=("seasons", "median"), mean_rating_level=("rating_level", "mean"),
    top_rating=("rating", lambda s: s.mode().iloc[0])).round(2)
print("\n=== Cluster profile (slide 8) ===");  print(profile)

# ------------------------------------------------------------------ B.1.4 outliers & validation
def iqr_outliers(s):
    q1, q3 = s.quantile([.25, .75]); i = q3 - q1
    return (s < q1 - 1.5 * i) | (s > q3 + 1.5 * i)
mov, tv = df[df.is_tv == 0], df[df.is_tv == 1]
mo, to = iqr_outliers(mov["minutes"]), iqr_outliers(tv["seasons"])
print("\n=== Outliers, 1.5xIQR (slide 9) ===")
print(f"Movie runtime outliers: {int(mo.sum())} of {len(mov)} | TV season outliers: {int(to.sum())} of {len(tv)}")
print("Movies < 10 min:", int((mov.minutes < 10).sum()), "| > 250 min:", int((mov.minutes > 250).sum()))

# stability across 10 random seeds
ref = KMeans(n_clusters=best_k, n_init=10, random_state=SEED).fit(X).labels_
aris, sils = [], []
for sd in range(10):
    lab = KMeans(n_clusters=best_k, n_init=10, random_state=sd).fit(X).labels_
    aris.append(adjusted_rand_score(ref, lab)); sils.append(silhouette_score(X, lab, sample_size=5000, random_state=SEED))
print(f"10 seeds: silhouette {min(sils):.3f}-{max(sils):.3f}, ARI vs reference mean {np.mean(aris):.3f} (min {min(aris):.3f})")

# 5-fold hold-out check
fold_rows = []
for i, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(X), 1):
    sc = StandardScaler().fit(df.iloc[tr][FEATURES])
    km = KMeans(n_clusters=best_k, n_init=10, random_state=SEED).fit(sc.transform(df.iloc[tr][FEATURES]))
    Xte = sc.transform(df.iloc[te][FEATURES]); lab = km.predict(Xte)
    fold_rows.append((i, silhouette_score(Xte, lab), adjusted_rand_score(final.labels_[te], lab)))
folds = pd.DataFrame(fold_rows, columns=["fold", "held_out_silhouette", "ARI_vs_full_model"]).set_index("fold")
print("\n=== 5-fold hold-out (slide 9 / 10) ===");  print(folds.round(3));  print(folds.mean().round(3).to_string())

# sensitivity: drop rating_level; refit without outliers
def sens(label, frame, cols):
    Xs = scale(frame, cols); km = KMeans(n_clusters=best_k, n_init=10, random_state=SEED).fit(Xs)
    print(f"{label:34s} silhouette={silhouette_score(Xs, km.labels_, sample_size=5000, random_state=SEED):.3f} "
          f"sizes={sorted(np.bincount(km.labels_).tolist(), reverse=True)}")
print("\n=== Sensitivity (slide 9) ===")
sens("all features", df, FEATURES)
sens("without rating_level", df, ["release_year", "runtime_z", "is_tv"])
keep = ~df.index.isin(list(mov.index[mo]) + list(tv.index[to]))
sens("without IQR outliers", df[keep], FEATURES)

# ------------------------------------------------------------------ charts
fig, ax = plt.subplots(figsize=(6, 3.4)); df["rating"].value_counts().head(8).plot.bar(ax=ax, color="#009128")
ax.set_title("Maturity rating (top 8)"); ax.set_ylabel("Titles"); plt.tight_layout(); plt.savefig("chart_ratings.png", dpi=200); plt.close()
fig, ax = plt.subplots(figsize=(6, 3.4)); raw_country.value_counts().head(5).sort_values().plot.barh(ax=ax, color="#3A2269")
ax.set_title("Titles by country listing (top 5)"); plt.tight_layout(); plt.savefig("chart_countries.png", dpi=200); plt.close()
fig, ax = plt.subplots(1, 2, figsize=(7, 3.4)); ax[0].boxplot(mov["minutes"].dropna()); ax[0].set_title("Movie runtime (min)")
ax[1].boxplot(tv["seasons"].dropna()); ax[1].set_title("TV seasons"); plt.tight_layout(); plt.savefig("chart_boxplots.png", dpi=200); plt.close()
fig, ax = plt.subplots(figsize=(6, 3.4)); ax.plot(sweep.index, sweep.silhouette, "o-", color="#EE0000")
ax.set_xlabel("k"); ax.set_ylabel("Silhouette"); ax.set_title("Silhouette score by k"); plt.tight_layout(); plt.savefig("chart_silhouette.png", dpi=200); plt.close()
fig, ax = plt.subplots(figsize=(6, 3.4)); ax.plot(sweep.index, sweep.inertia, "o-", color="#3A2269")
ax.set_xlabel("k"); ax.set_ylabel("Inertia"); ax.set_title("Elbow plot"); plt.tight_layout(); plt.savefig("chart_elbow.png", dpi=200); plt.close()
df.reset_index().to_csv("netflix_clustered.csv", index=False)

# ------------------------------------------------------------------ slide fill sheet
print("\n" + "=" * 70 + "\nSLIDE FILL SHEET (replace every amber ▲ in the deck)\n" + "=" * 70)
print(f"Slide 6  release_year   mean={df.release_year.mean():.1f}  std={df.release_year.std():.2f}")
print(f"Slide 6  Movie duration mean={mov.minutes.mean():.1f}  mode={mov.minutes.mode().iloc[0]:.0f}  std={mov.minutes.std():.1f}")
print(f"Slide 6  TV seasons     mean={tv.seasons.mean():.2f}  std={tv.seasons.std():.2f}")
print(f"Slide 8  selected k={best_k}  silhouette={sweep.loc[best_k].silhouette:.3f}  (profile table printed above)")
print(f"Slide 10 silhouette={sweep.loc[best_k].silhouette:.3f}  Davies-Bouldin={sweep.loc[best_k].davies_bouldin:.3f}  inertia={sweep.loc[best_k].inertia:,.0f}")
print(f"Slide 15 k={best_k}")
