"""
train_model.py — AQI India ML Training Pipeline
Loads ALL CSV files from DATASET_FOLDER, merges them, and trains models.
Adding more CSV files to the folder will automatically include them on next retrain.
"""

import os
import glob
import json
import warnings
import numpy as np
import pandas as pd
import joblib

from geopy.geocoders import Nominatim

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(DATA_DIR,  exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ─── DATASET FOLDER (all CSVs here will be loaded automatically) ──────────────
DATASET_FOLDER = r"C:\Users\MANVI KHANNA\OneDrive\Desktop\dataset"

# ─── Feature Columns (must match app.py FEATURE_COLS) ────────────────────────
FEATURE_COLS = [
    "Month", "Year", "is_winter", "is_monsoon",
    "City_enc", "Pollutant_enc", "Stations",
]

# ─── Known city lat/lng for map (extended) ────────────────────────────────────
CITY_LAT_LNG = {
    "Delhi": (28.6139, 77.2090), "Mumbai": (19.0760, 72.8777),
    "Kolkata": (22.5726, 88.3639), "Chennai": (13.0827, 80.2707),
    "Bengaluru": (12.9716, 77.5946), "Bangalore": (12.9716, 77.5946),
    "Hyderabad": (17.3850, 78.4867), "Ahmedabad": (23.0225, 72.5714),
    "Pune": (18.5204, 73.8567), "Jaipur": (26.9124, 75.7873),
    "Lucknow": (26.8467, 80.9462), "Kanpur": (26.4499, 80.3319),
    "Surat": (21.1702, 72.8311), "Nagpur": (21.1458, 79.0882),
    "Patna": (25.5941, 85.1376), "Bhopal": (23.2599, 77.4126),
    "Agra": (27.1767, 78.0081), "Varanasi": (25.3176, 82.9739),
    "Meerut": (28.9845, 77.7064), "Faridabad": (28.4089, 77.3178),
    "Ghaziabad": (28.6692, 77.4538), "Amritsar": (31.6340, 74.8723),
    "Visakhapatnam": (17.6868, 83.2185), "Indore": (22.7196, 75.8577),
    "Thane": (19.2183, 72.9781), "Vadodara": (22.3072, 73.1812),
    "Rajkot": (22.3039, 70.8022), "Agartala": (23.8315, 91.2868),
    "Ajmer": (26.4499, 74.6399), "Alwar": (27.5530, 76.6346),
    "Ambala": (30.3782, 76.7767), "Ankleshwar": (21.6266, 73.0054),
    "Asansol": (23.6734, 86.9591), "Aurangabad": (19.8762, 75.3433),
    "Bagalkot": (16.1826, 75.6965), "Bahadurgarh": (28.6921, 76.9322),
    "Ballabgarh": (28.3412, 77.3243), "Bathinda": (30.2110, 74.9455),
    "Bhilai": (21.2090, 81.4285), "Bhiwadi": (28.2012, 76.8599),
    "Bhiwani": (28.7975, 76.1366), "Bilaspur": (22.0797, 82.1391),
    "Coimbatore": (11.0168, 76.9558),
}


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Load all CSVs from dataset folder
# ═══════════════════════════════════════════════════════════════════════════════
def load_all_csvs() -> pd.DataFrame:
    """
    Loads every CSV file in DATASET_FOLDER and combines them.
    Expected columns per file:
        date, City, No. Stations, Air Quality Index, Value, Prominent Pollutant
    Automatically picks up any NEW CSV files added to the folder.
    """
    print("\n[1/11] Loading CSV files from dataset folder …")
    print(f"    Folder: {DATASET_FOLDER}")

    csv_files = glob.glob(os.path.join(DATASET_FOLDER, "*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in: {DATASET_FOLDER}\n"
            "Please make sure the folder path is correct and contains CSV files."
        )

    print(f"    Found {len(csv_files)} CSV files.")

    frames = []
    skipped = 0
    for fpath in csv_files:
        try:
            df = pd.read_csv(fpath, encoding="utf-8", on_bad_lines="skip")
            frames.append(df)
        except Exception as e:
            print(f"    [WARN] Skipped {os.path.basename(fpath)}: {e}")
            skipped += 1

    if not frames:
        raise ValueError("All CSV files failed to load. Check file formats.")

    combined = pd.concat(frames, ignore_index=True)
    print(f"    Loaded {len(combined):,} rows from {len(frames)} files "
          f"({skipped} skipped).")
    return combined


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Normalise & Preprocess
# ═══════════════════════════════════════════════════════════════════════════════
def preprocess(df: pd.DataFrame):
    """
    Normalises column names, parses dates, engineers features, encodes categoricals.
    Works with the AQI Bulletins format:
        date | City | No. Stations | Air Quality Index | Value | Prominent Pollutant
    """
    print("\n[2/11] Preprocessing …")
    df = df.copy()

    # ── Normalise column names (strip spaces, lowercase for matching) ──────────
    df.columns = df.columns.str.strip()

    # ── Map to canonical column names ─────────────────────────────────────────
    rename_map = {}
    cols_lower = {c.lower(): c for c in df.columns}

    # Date
    for key in ["date"]:
        if key in cols_lower:
            rename_map[cols_lower[key]] = "Date"

    # City
    for key in ["city"]:
        if key in cols_lower:
            rename_map[cols_lower[key]] = "City"

    # AQI numeric value — check all known variants
    for key in ["value", "aqi", "aqi value", "index value", "aqi_value", "index_value"]:
        if key in cols_lower and cols_lower[key] not in rename_map:
            rename_map[cols_lower[key]] = "AQI"
            break

    # No. Stations
    for key in ["no. stations", "no.stations", "stations", "number of stations"]:
        if key in cols_lower and cols_lower[key] not in rename_map:
            rename_map[cols_lower[key]] = "Stations"
            break

    # Prominent Pollutant
    for key in ["prominent pollutant", "prominent_pollutant", "pollutant"]:
        if key in cols_lower and cols_lower[key] not in rename_map:
            rename_map[cols_lower[key]] = "Prominent_Pollutant"
            break

    # AQI Category string (Air Quality Index)
    for key in ["air quality index", "air_quality_index", "aqi_category",
                "aqi category", "air quality", "air_quality"]:
        if key in cols_lower and cols_lower[key] not in rename_map:
            rename_map[cols_lower[key]] = "AQI_Category"
            break

    df = df.rename(columns=rename_map)

    # ── Verify essential columns ───────────────────────────────────────────────
    missing_essential = [c for c in ["Date", "City", "AQI"] if c not in df.columns]
    if missing_essential:
        raise ValueError(
            f"Essential columns missing after rename: {missing_essential}\n"
            f"Available columns: {list(df.columns)}"
        )

    # ── Parse date (handles DD-MM-YYYY and YYYY-MM-DD) ────────────────────────
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date"])

    # ── AQI must be numeric ────────────────────────────────────────────────────
    df["AQI"] = pd.to_numeric(df["AQI"], errors="coerce")
    df = df.dropna(subset=["AQI"])
    df = df[df["AQI"] > 0]        # drop zero / negative AQI rows

    # ── Stations ──────────────────────────────────────────────────────────────
    if "Stations" not in df.columns:
        df["Stations"] = 1
    else:
        df["Stations"] = pd.to_numeric(df["Stations"], errors="coerce").fillna(1).clip(lower=1)

    # ── Prominent Pollutant ───────────────────────────────────────────────────
    if "Prominent_Pollutant" not in df.columns:
        df["Prominent_Pollutant"] = "PM2.5"   # sensible default
    else:
        df["Prominent_Pollutant"] = (
            df["Prominent_Pollutant"]
            .astype(str).str.strip().str.upper()
            .replace({"NAN": "UNKNOWN", "": "UNKNOWN"})
        )

    # Standardise pollutant names
    pollutant_alias = {
        "PM2.5": "PM2.5", "PM 2.5": "PM2.5", "PM25": "PM2.5",
        "PM10": "PM10",   "PM 10": "PM10",
        "NO2": "NO2",     "NO₂": "NO2",
        "SO2": "SO2",     "SO₂": "SO2",
        "CO": "CO",
        "O3": "O3",       "O₃": "O3",   "OZONE": "O3",
        "NH3": "NH3",
        "NO": "NO",
    }
    df["Prominent_Pollutant"] = df["Prominent_Pollutant"].map(
        lambda x: pollutant_alias.get(x, x)
    )

    # ── City name cleanup ────────────────────────────────────────────────────
    df["City"] = df["City"].astype(str).str.strip()
    df = df[df["City"].str.len() > 0]

    # ── Time features ─────────────────────────────────────────────────────────
    df["Month"]      = df["Date"].dt.month
    df["Year"]       = df["Date"].dt.year
    df["is_winter"]  = df["Month"].isin([11, 12, 1, 2]).astype(int)
    df["is_monsoon"] = df["Month"].isin([6, 7, 8, 9]).astype(int)

    # ── Encode categoricals ───────────────────────────────────────────────────
    le_city = LabelEncoder()
    df["City_enc"] = le_city.fit_transform(df["City"])

    le_poll = LabelEncoder()
    df["Pollutant_enc"] = le_poll.fit_transform(df["Prominent_Pollutant"])

    print(f"    Cities: {df['City'].nunique()}  |  "
          f"Rows: {len(df):,}  |  "
          f"Date range: {df['Date'].min().date()} to {df['Date'].max().date()}")
    print(f"    Pollutants seen: {sorted(df['Prominent_Pollutant'].unique())}")

    return df, le_city, le_poll


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Feature Selection
# ═══════════════════════════════════════════════════════════════════════════════
def feature_selection(df: pd.DataFrame):
    print("\n[3/11] Feature selection (SelectKBest) …")
    X_all = df[FEATURE_COLS].values
    y     = df["AQI"].values

    k = min(len(FEATURE_COLS), max(3, len(FEATURE_COLS) - 1))
    selector = SelectKBest(f_regression, k=k)
    selector.fit(X_all, y)

    scores   = dict(zip(FEATURE_COLS, selector.scores_.tolist()))
    selected = [FEATURE_COLS[i] for i in selector.get_support(indices=True)]

    with open(os.path.join(DATA_DIR, "feature_scores.json"), "w") as f:
        json.dump({"scores": scores, "selected": selected}, f, indent=2)

    print(f"    Selected: {selected}")
    return selected, FEATURE_COLS


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Split & Scale
# ═══════════════════════════════════════════════════════════════════════════════
def split_and_scale(df: pd.DataFrame, feature_cols: list):
    print("\n[4/11] Train/test split + StandardScaler …")
    X = df[feature_cols].values
    y = df["AQI"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    scaler     = StandardScaler()
    X_train_s  = scaler.fit_transform(X_train)
    X_test_s   = scaler.transform(X_test)

    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    print(f"    Train: {X_train.shape}, Test: {X_test.shape}")
    return X_train_s, X_test_s, y_train, y_test, scaler


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5 — Linear Regression
# ═══════════════════════════════════════════════════════════════════════════════
def train_linear_regression(X_train, X_test, y_train, y_test):
    print("\n[5/11] Training Linear Regression …")
    lr     = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)

    mse  = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_test, y_pred)
    cv   = cross_val_score(lr, X_train, y_train, cv=5, scoring="neg_mean_squared_error")
    cv_rmse = np.sqrt(-cv)

    print(f"    RMSE: {rmse:.3f} | R²: {r2:.4f}")
    joblib.dump(lr, os.path.join(MODEL_DIR, "lr_model.pkl"))
    return lr, {
        "mse": round(mse, 3), "rmse": round(rmse, 3), "r2": round(r2, 4),
        "cv_mean": round(cv_rmse.mean(), 3), "cv_std": round(cv_rmse.std(), 3),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 6 — Regularization
# ═══════════════════════════════════════════════════════════════════════════════
def train_regularization(X_train, X_test, y_train, y_test):
    print("\n[6/11] Ridge & Lasso regularization sweep …")
    alphas  = [0.01, 0.1, 1.0, 10.0, 100.0]
    results = {"ridge": [], "lasso": []}

    for alpha in alphas:
        for name, ModelClass, key in [("Ridge", Ridge, "ridge"), ("Lasso", Lasso, "lasso")]:
            m = ModelClass(alpha=alpha)
            m.fit(X_train, y_train)
            y_p  = m.predict(X_test)
            rmse = round(np.sqrt(mean_squared_error(y_test, y_p)), 3)
            r2   = round(r2_score(y_test, y_p), 4)
            results[key].append({"alpha": alpha, "rmse": rmse, "r2": r2})
            print(f"    {name} α={alpha:7.2f}  RMSE={rmse:.3f}  R²={r2:.4f}")

    with open(os.path.join(DATA_DIR, "regularization_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 7 — KNN GridSearchCV
# ═══════════════════════════════════════════════════════════════════════════════
def train_knn(X_train, X_test, y_train, y_test):
    print("\n[7/11] KNN GridSearchCV …")
    param_grid = {
        "n_neighbors": list(range(3, 21)),
        "weights":     ["uniform", "distance"],
        "metric":      ["euclidean", "manhattan"],
    }
    knn = GridSearchCV(
        KNeighborsRegressor(), param_grid,
        cv=3, scoring="neg_mean_squared_error", n_jobs=-1, verbose=0
    )
    knn.fit(X_train, y_train)

    best   = knn.best_estimator_
    y_pred = best.predict(X_test)
    rmse   = round(np.sqrt(mean_squared_error(y_test, y_pred)), 3)
    r2     = round(r2_score(y_test, y_pred), 4)
    print(f"    Best params: {knn.best_params_}")
    print(f"    KNN RMSE: {rmse}  R²: {r2}")

    joblib.dump(best, os.path.join(MODEL_DIR, "knn_model.pkl"))

    cv_df        = pd.DataFrame(knn.cv_results_)
    model_results = {
        "best_params": knn.best_params_,
        "knn_rmse":    rmse,
        "knn_r2":      r2,
        "cv_summary":  cv_df[["params", "mean_test_score", "std_test_score"]]
                            .head(20).to_dict(orient="records"),
    }
    with open(os.path.join(DATA_DIR, "model_results.json"), "w") as f:
        json.dump(model_results, f, indent=2, default=str)
    return best, {"rmse": rmse, "r2": r2, "best_params": knn.best_params_}


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 8 — K-Means Clustering
# ═══════════════════════════════════════════════════════════════════════════════
def train_kmeans(df: pd.DataFrame, feature_cols: list, scaler: StandardScaler):
    print("\n[8/11] K-Means clustering (k=2…10) …")
    X = scaler.transform(df[feature_cols].values)

    inertias = []
    for k in range(2, 11):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X)
        inertias.append({"k": k, "inertia": round(km.inertia_, 2)})

    km4 = KMeans(n_clusters=4, random_state=42, n_init=10)
    df = df.copy()
    df["cluster_raw"] = km4.fit_predict(X)

    cluster_aqi = df.groupby("cluster_raw")["AQI"].mean().sort_values()
    label_map   = {old: new for new, old in enumerate(cluster_aqi.index)}
    df["cluster"] = df["cluster_raw"].map(label_map)

    cluster_names  = {0: "Clean", 1: "Moderate", 2: "Polluted", 3: "Critical"}
    cluster_colors = {0: "#00e400", 1: "#ffff00",  2: "#ff7e00",  3: "#8f3f97"}

    profiles = {}
    for cid in range(4):
        sub = df[df["cluster"] == cid]
        profiles[str(cid)] = {
            "name":     cluster_names[cid],
            "color":    cluster_colors[cid],
            "mean_aqi": round(float(sub["AQI"].mean()), 1),
            "std_aqi":  round(float(sub["AQI"].std()),  1),
            "cities":   sub["City"].unique().tolist(),
            "top_pollutants": sub["Prominent_Pollutant"].value_counts().head(3).to_dict(),
        }

    city_cluster = df.groupby("City").agg(
        cluster=("cluster", lambda x: int(x.mode()[0])),
        mean_aqi=("AQI", "mean"),
    ).reset_index()
    city_cluster["mean_aqi"]      = city_cluster["mean_aqi"].round(1)
    city_cluster["cluster_name"]  = city_cluster["cluster"].map(cluster_names)

    cluster_data = {
        "elbow":         inertias,
        "profiles":      profiles,
        "city_clusters": city_cluster.to_dict(orient="records"),
    }
    with open(os.path.join(DATA_DIR, "cluster_data.json"), "w") as f:
        json.dump(cluster_data, f, indent=2)

    print(f"    Cluster sizes: {df['cluster'].value_counts().sort_index().to_dict()}")
    return df, cluster_data


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 9 — t-SNE
# ═══════════════════════════════════════════════════════════════════════════════
def compute_tsne(df: pd.DataFrame, feature_cols: list, scaler: StandardScaler):
    print("\n[9/11] t-SNE (800 balanced samples, perplexity=30) …")
    samples = []
    for cid in range(4):
        sub = df[df["cluster"] == cid]
        n   = min(200, len(sub))
        if n > 0:
            samples.append(sub.sample(n, random_state=42))
    sample_df = pd.concat(samples).reset_index(drop=True)

    X_s  = scaler.transform(sample_df[feature_cols].values)
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, n_iter=1000)
    coords = tsne.fit_transform(X_s)

    cluster_names = {0: "Clean", 1: "Moderate", 2: "Polluted", 3: "Critical"}
    tsne_points = [
        {
            "x":       round(float(coords[i, 0]), 4),
            "y":       round(float(coords[i, 1]), 4),
            "cluster": int(sample_df.loc[i, "cluster"]),
            "label":   cluster_names[int(sample_df.loc[i, "cluster"])],
            "city":    sample_df.loc[i, "City"],
        }
        for i in range(len(coords))
    ]
    with open(os.path.join(DATA_DIR, "tsne_data.json"), "w") as f:
        json.dump(tsne_points, f, indent=2)
    print(f"    t-SNE saved {len(tsne_points)} points.")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 10 — City Stats
# ═══════════════════════════════════════════════════════════════════════════════
def compute_city_stats(df: pd.DataFrame):
    print("\n[10/11] Computing city stats …")
    stats = {}
    geolocator = Nominatim(user_agent="aqi_india_dashboard")

    for city in df["City"].unique():
        lat, lng = 20.5937, 78.9629   # fallback: centre of India
        if city in CITY_LAT_LNG:
            lat, lng = CITY_LAT_LNG[city]
        else:
            try:
                loc = geolocator.geocode(f"{city}, India", timeout=10)
                if loc:
                    lat, lng = loc.latitude, loc.longitude
            except Exception:
                pass

        sub = df[df["City"] == city]
        if sub.empty:
            continue

        monthly = sub.groupby("Month")["AQI"].mean()
        annual  = sub.groupby("Year")["AQI"].mean()

        worst_month = int(monthly.idxmax()) if not monthly.empty else 12
        best_month  = int(monthly.idxmin()) if not monthly.empty else 7

        top_poll = (
            sub["Prominent_Pollutant"].value_counts().idxmax()
            if "Prominent_Pollutant" in sub.columns else "PM2.5"
        )

        stats[city] = {
            "lat":            lat,
            "lng":            lng,
            "annual_avg_aqi": round(sub["AQI"].mean(), 1),
            "worst_month":    worst_month,
            "best_month":     best_month,
            "top_pollutant":  top_poll,
            "monthly_aqi":    [round(monthly.get(m, 0), 1) for m in range(1, 13)],
            "annual_aqi":     {str(yr): round(float(v), 1) for yr, v in annual.items()},
            # These will be estimated from AQI since we have Value only
            "pm25_mean":  round(sub["AQI"].mean() * 0.52, 2),
            "pm10_mean":  round(sub["AQI"].mean() * 0.80, 2),
            "no2_mean":   round(sub["AQI"].mean() * 0.22, 2),
            "so2_mean":   round(sub["AQI"].mean() * 0.09, 2),
            "co_mean":    round(sub["AQI"].mean() * 0.014, 3),
            "nh3_mean":   round(sub["AQI"].mean() * 0.07, 2),
            "o3_mean":    round(sub["AQI"].mean() * 0.28, 2),
        }

    with open(os.path.join(DATA_DIR, "city_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"    Saved stats for {len(stats)} cities.")
    return stats


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 11 — Training Summary
# ═══════════════════════════════════════════════════════════════════════════════
def save_training_summary(df, lr_metrics, knn_metrics, reg_results, feature_scores_path):
    print("\n[11/11] Saving training summary …")
    with open(feature_scores_path) as f:
        fs = json.load(f)

    summary = {
        "dataset": {
            "total_rows":  len(df),
            "cities":      df["City"].nunique(),
            "date_range":  f"{df['Date'].min().date()} to {df['Date'].max().date()}",
            "source":      f"CSV files in {DATASET_FOLDER}",
        },
        "linear_regression": lr_metrics,
        "knn":               knn_metrics,
        "feature_scores":    fs["scores"],
        "selected_features": fs["selected"],
    }
    with open(os.path.join(DATA_DIR, "training_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("    training_summary.json saved.")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    print("=" * 60)
    print("  AQI India — ML Training Pipeline")
    print(f"  Dataset: {DATASET_FOLDER}")
    print("=" * 60)

    # Step 1: Load all CSVs
    df_raw = load_all_csvs()

    # Step 2: Preprocess + encode
    df, le_city, le_poll = preprocess(df_raw)

    # Step 3: Feature selection
    selected, _ = feature_selection(df)

    # Step 4: Split & scale
    X_tr, X_te, y_tr, y_te, scaler = split_and_scale(df, FEATURE_COLS)

    # Step 5–7: Models
    lr,  lr_metrics  = train_linear_regression(X_tr, X_te, y_tr, y_te)
    reg_results      = train_regularization(X_tr, X_te, y_tr, y_te)
    knn, knn_metrics = train_knn(X_tr, X_te, y_tr, y_te)

    # Step 8–9: Clustering / t-SNE
    df, cluster_data = train_kmeans(df, FEATURE_COLS, scaler)
    compute_tsne(df, FEATURE_COLS, scaler)

    # Step 10: City stats
    compute_city_stats(df)

    # Step 11: Summary
    save_training_summary(
        df, lr_metrics, knn_metrics, reg_results,
        os.path.join(DATA_DIR, "feature_scores.json"),
    )

    # Save label encoders so app.py can use them
    le_city_classes = {city: int(idx) for idx, city in enumerate(le_city.classes_)}
    with open(os.path.join(DATA_DIR, "le_classes.json"), "w") as f:
        json.dump(le_city_classes, f, indent=2)

    le_poll_classes = {poll: int(idx) for idx, poll in enumerate(le_poll.classes_)}
    with open(os.path.join(DATA_DIR, "le_poll_classes.json"), "w") as f:
        json.dump(le_poll_classes, f, indent=2)

    print("\n" + "=" * 60)
    print("  Training complete. All artifacts saved.")
    print(f"  Cities trained on: {df['City'].nunique()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
