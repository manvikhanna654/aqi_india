# 🌍 AQI India — City Air Quality Forecaster & Zone Clusterer

An ML-powered web app with a Flask backend and dark dashboard frontend for monitoring and predicting Air Quality Index across 26 Indian cities.

## 🚀 Quick Start

### 1. Install Dependencies
```bash
cd aqi_india
pip install -r requirements.txt
```

### 2. Train the Models
```bash
python train_model.py
```
This generates ~29,000 rows of synthetic data for 26 Indian cities (2015–2020) and trains all models. Takes **5–15 minutes** depending on hardware. Outputs:
- `models/knn_model.pkl` — Best KNN regressor (GridSearchCV tuned)
- `models/lr_model.pkl` — Linear Regression baseline
- `models/scaler.pkl` — StandardScaler
- `data/city_stats.json` — Monthly/annual AQI per city with lat/lng
- `data/feature_scores.json` — SelectKBest F-scores
- `data/regularization_results.json` — Ridge & Lasso comparison
- `data/model_results.json` — KNN GridSearchCV results
- `data/cluster_data.json` — K-Means profiles & elbow curve
- `data/tsne_data.json` — 2D t-SNE coordinates (800 samples)
- `data/training_summary.json` — Full metrics summary
- `data/le_classes.json` — LabelEncoder city mapping

### 3. Run the Flask App
```bash
python app.py
```
Open **http://localhost:5000** in your browser.

---

## 📊 Features

### Tab 1 — Live Map
- Dark Leaflet map (CartoDB Dark tiles) with pulsing circle markers
- Marker size & colour reflect AQI magnitude
- Month slider (1–12) animates all city markers in real time
- **Play Timelapse** button cycles through all 12 months
- Sidebar: national average, most polluted city, cleanest city, severe zone count
- Click any marker → popup with AQI gauge, top pollutant, 12-month trend

### Tab 2 — Predict AQI
- Sliders for all 8 pollutants (PM2.5, PM10, NO₂, SO₂, CO, NH₃, O₃, Benzene)
- City + month + year selectors
- Animated SVG semicircular gauge (needle sweeps with overshoot easing)
- KNN vs LR comparison cards
- Feature contribution horizontal bars
- Health advisory grid (outdoor / children / elderly / mask)
- WHO limit comparison bars
- **What-If Simulator**: wind × traffic × PM2.5 multipliers → live AQI delta

### Tab 3 — City Compare
- Select two cities (blue vs orange)
- Head-to-head stat cards (annual avg, worst month, top pollutant)
- Dual filled-area 12-month trend chart
- Month-by-month comparison table with AQI colour coding
- Verdict card: cleaner city, % difference, best visit months

### Tab 4 — Zone Clusters
- Four zone cards: Clean / Moderate / Polluted / Critical
- K-Means elbow curve chart (k=2–10, marker at k=4)
- Feature F-score horizontal bar chart (top 3 highlighted)
- Interactive t-SNE scatter plot (800 points, 4 cluster colours)

### Tab 5 — About
- ML pipeline flowchart
- Live model metrics (loaded from API)
- Tech stack chips + ML techniques table
- **Retrain button** with live SSE progress (11 steps, progress bar + checkmarks)

---

## 🤖 ML Pipeline

```
Raw Data (29K rows)
  → Preprocessing (date parse, seasonal flags, city-wise median imputation)
  → LabelEncode(City) + Feature Engineering (Month, Year, is_winter, is_monsoon)
  → SelectKBest(f_regression, k=8) → F-scores saved
  → 80/20 train-test split, StandardScaler
  → Linear Regression (MSE, RMSE, R², 5-fold CV)
  → Ridge & Lasso (α ∈ {0.01, 0.1, 1, 10, 100})
  → KNN GridSearchCV (n_neighbors: 3–20, weights, metric)  ← best model saved
  → K-Means (k=2–10 elbow, k=4 final, sorted by AQI mean)
  → t-SNE (800 balanced samples, perplexity=30, 1000 iter)
  → City stats (monthly + annual AQI, top pollutant, lat/lng)
```

---

## 🗂️ Project Structure

```
aqi_india/
├── train_model.py        # Full ML training pipeline
├── app.py                # Flask API (6 routes)
├── requirements.txt      # Python dependencies
├── README.md
├── models/
│   ├── knn_model.pkl
│   ├── lr_model.pkl
│   └── scaler.pkl
├── data/
│   ├── city_stats.json
│   ├── feature_scores.json
│   ├── regularization_results.json
│   ├── model_results.json
│   ├── cluster_data.json
│   ├── tsne_data.json
│   ├── training_summary.json
│   └── le_classes.json
└── templates/
    └── index.html        # Single-file dark dashboard (61 KB)
```

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Serve dashboard |
| GET | `/api/city-stats` | Monthly/annual AQI stats for 15 cities |
| GET | `/api/model-results` | All model metrics + feature scores |
| GET | `/api/cluster-data` | Cluster profiles, elbow, t-SNE, F-scores |
| POST | `/api/predict` | AQI prediction (KNN + LR) with health advisory |
| GET | `/api/whatif` | What-if analysis with multipliers |
| POST | `/api/retrain` | SSE stream of full re-training pipeline |

---

## 🛠️ Tech Stack
- **Backend**: Python 3.11, Flask 3.0, Flask-CORS, scikit-learn, pandas, numpy, joblib
- **Frontend**: Vanilla HTML/CSS/JS, Leaflet.js 1.9.4, Chart.js 4.4.0
- **Fonts**: Rajdhani (headings), DM Mono (data values)
- **Map tiles**: CartoDB Dark_All

---

## 📝 Notes
- If `city_day.csv` (Kaggle dataset) is placed in the `data/` folder, `train_model.py` can be modified to load it instead of generating synthetic data.
- The synthetic dataset uses realistic AQI baselines per city with seasonal patterns (winter ×1.5, monsoon ×0.75) and 8% missing values.
- All predictions come from the Flask API — no hardcoded formulas in JavaScript.
