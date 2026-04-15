"""
app.py — AQI India Flask Backend
"""

import os
import json
import time
import subprocess
import sys
import numpy as np

# ── Load .env file automatically ──────────────────────────────────────────────
_env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
if os.path.exists(_env_path):
    with open(_env_path) as _ef:
        for _line in _ef:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _k, _v = _line.split("=", 1)
                os.environ.setdefault(_k.strip(), _v.strip())


from flask import Flask, request, jsonify, render_template, Response, stream_with_context
from flask_cors import CORS

import joblib

app  = Flask(__name__)
CORS(app)

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
MODEL_DIR  = os.path.join(BASE_DIR, "models")

# Feature columns — must match train_model.py FEATURE_COLS exactly
FEATURE_COLS = [
    "Month", "Year", "is_winter", "is_monsoon",
    "City_enc", "Pollutant_enc", "Stations",
]

# Path to user's dataset folder (for display purposes only)
DATASET_FOLDER = r"C:\Users\MANVI KHANNA\OneDrive\Desktop\dataset"

MONTHS_MAP = {
    1: "January", 2: "February", 3: "March", 4: "April",
    5: "May",     6: "June",     7: "July",  8: "August",
    9: "September",10:"October", 11:"November",12:"December",
}


# ─── Helpers ──────────────────────────────────────────────────────────────────

def models_ready():
    return all(os.path.exists(os.path.join(MODEL_DIR, f))
               for f in ["knn_model.pkl", "lr_model.pkl", "scaler.pkl"])


def load_models():
    knn    = joblib.load(os.path.join(MODEL_DIR, "knn_model.pkl"))
    lr     = joblib.load(os.path.join(MODEL_DIR, "lr_model.pkl"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    return knn, lr, scaler


def load_json(filename):
    path = os.path.join(DATA_DIR, filename)
    with open(path) as f:
        return json.load(f)


def aqi_category(aqi_val):
    v = float(aqi_val)
    if v <= 50:   return "Good",        "#00e400", "Air quality is satisfactory."
    if v <= 100:  return "Satisfactory", "#9cff04", "Air quality is acceptable."
    if v <= 200:  return "Moderate",    "#ffff00", "Sensitive groups may notice effects."
    if v <= 300:  return "Poor",        "#ff7e00", "Everyone may be affected."
    if v <= 400:  return "Very Poor",   "#ff0000", "Health alert for everyone."
    return          "Severe",           "#8f3f97", "Health emergency. Avoid outdoor activity."


def health_advisory(aqi_val):
    cat, _, _ = aqi_category(aqi_val)
    advisories = {
        "Good":        {"outdoor": True,  "children": True,  "elderly": True,  "mask": False},
        "Satisfactory":{"outdoor": True,  "children": True,  "elderly": True,  "mask": False},
        "Moderate":    {"outdoor": True,  "children": True,  "elderly": False, "mask": False},
        "Poor":        {"outdoor": False, "children": False, "elderly": False, "mask": True},
        "Very Poor":   {"outdoor": False, "children": False, "elderly": False, "mask": True},
        "Severe":      {"outdoor": False, "children": False, "elderly": False, "mask": True},
    }
    return advisories.get(cat, advisories["Severe"])


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/city-stats")
def city_stats():
    try:
        data = load_json("city_stats.json")
        return jsonify(data)
    except FileNotFoundError:
        return jsonify({"error": "Models not trained yet. Run: python train_model.py"}), 503
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/model-results")
def model_results():
    try:
        summary = load_json("training_summary.json")
        model_r = load_json("model_results.json")
        reg_r   = load_json("regularization_results.json")
        feat_r  = load_json("feature_scores.json")
        return jsonify({
            "training_summary":     summary,
            "model_results":        model_r,
            "regularization":       reg_r,
            "feature_scores":       feat_r,
        })
    except FileNotFoundError:
        return jsonify({"error": "Models not trained yet. Run: python train_model.py"}), 503
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/cluster-data")
def cluster_data():
    try:
        clusters = load_json("cluster_data.json")
        tsne     = load_json("tsne_data.json")
        feat     = load_json("feature_scores.json")
        return jsonify({
            "profiles":     clusters["profiles"],
            "elbow":        clusters["elbow"],
            "city_clusters":clusters["city_clusters"],
            "tsne":         tsne,
            "feature_scores": feat["scores"],
        })
    except FileNotFoundError:
        return jsonify({"error": "Models not trained yet. Run: python train_model.py"}), 503
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/predict", methods=["POST"])
def predict():
    """
    Predict AQI given: city, month, year, prominent_pollutant, stations.
    Features match the real dataset: Month, Year, is_winter, is_monsoon,
    City_enc, Pollutant_enc, Stations.
    """
    try:
        if not models_ready():
            return jsonify({"error": "Models not trained yet. Run: python train_model.py"}), 503

        body = request.get_json(force=True)

        month     = int(body.get("month", 6))
        year      = int(body.get("year",  2024))
        city_enc  = int(body.get("city_enc", 0))
        poll_enc  = int(body.get("pollutant_enc", 0))
        stations  = float(body.get("stations", 1))

        # Auto-derive seasonal flags
        is_winter  = 1 if month in [11, 12, 1, 2] else 0
        is_monsoon = 1 if month in [6, 7, 8, 9]  else 0

        # Must match FEATURE_COLS order: Month, Year, is_winter, is_monsoon,
        #                                 City_enc, Pollutant_enc, Stations
        feature_vec = np.array([[month, year, is_winter, is_monsoon,
                                  city_enc, poll_enc, stations]])

        knn, lr, scaler = load_models()
        X_scaled        = scaler.transform(feature_vec)

        knn_pred = float(knn.predict(X_scaled)[0])
        lr_pred  = float(lr.predict(X_scaled)[0])

        # Feature contributions via LR coefficients
        coefs         = lr.coef_
        contrib_raw   = np.abs(coefs * X_scaled[0])
        total_contrib = contrib_raw.sum() or 1.0
        contributions = [
            {"feature": FEATURE_COLS[i], "pct": round(float(contrib_raw[i] / total_contrib * 100), 2)}
            for i in np.argsort(contrib_raw)[::-1]
        ]

        cat, color, desc = aqi_category(knn_pred)
        adv = health_advisory(knn_pred)

        return jsonify({
            "knn_prediction":  round(knn_pred, 1),
            "lr_prediction":   round(lr_pred,  1),
            "aqi_category":    cat,
            "aqi_color":       color,
            "category_desc":   desc,
            "health_advisory": adv,
            "contributions":   contributions[:8],
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/whatif")
def whatif():
    try:
        if not models_ready():
            return jsonify({"error": "Models not trained yet. Run: python train_model.py"}), 503

        base_city   = request.args.get("base_city", "Delhi")
        pm25_factor = float(request.args.get("pm25_factor", 1.0))
        wind_factor = float(request.args.get("wind_factor",  1.0))
        traffic_factor = float(request.args.get("traffic_factor", 1.0))

        # Load city stats for baseline values
        city_stats = load_json("city_stats.json")
        le_classes = load_json("le_classes.json")

        city_info = city_stats.get(base_city)
        if not city_info:
            return jsonify({"error": f"City '{base_city}' not found in stats."}), 404

        base_pm25    = city_info["pm25_mean"]
        base_pm10    = city_info["pm10_mean"]
        base_no2     = city_info["no2_mean"]
        base_so2     = city_info["so2_mean"]
        base_co      = city_info["co_mean"]
        base_nh3     = city_info["nh3_mean"]
        base_o3      = city_info["o3_mean"]
        city_enc_val = le_classes.get(base_city, 0)

        base_vec = np.array([[base_pm25, base_pm10, base_no2, base_so2,
                               base_co, base_nh3, base_o3, 1.5,
                               12, 2020, 1, 0, city_enc_val]])

        # Modified values: pm25/pm10 scale with traffic+pm25, wind disperses, traffic affects NO2/CO
        mod_pm25 = base_pm25 * pm25_factor * traffic_factor * (1.0 / max(wind_factor, 0.1))
        mod_pm10 = base_pm10 * traffic_factor * (1.0 / max(wind_factor, 0.1))
        mod_no2  = base_no2  * traffic_factor
        mod_co   = base_co   * traffic_factor

        mod_vec = np.array([[mod_pm25, mod_pm10, mod_no2, base_so2,
                              mod_co, base_nh3, base_o3, 1.5,
                              12, 2020, 1, 0, city_enc_val]])

        knn, lr, scaler = load_models()
        orig_aqi = float(knn.predict(scaler.transform(base_vec))[0])
        mod_aqi  = float(knn.predict(scaler.transform(mod_vec))[0])
        pct_change = round((mod_aqi - orig_aqi) / orig_aqi * 100, 1)

        cat_orig, col_orig, _ = aqi_category(orig_aqi)
        cat_mod,  col_mod,  _ = aqi_category(mod_aqi)

        interpretation = (
            f"AQI {'increased' if pct_change > 0 else 'decreased'} by {abs(pct_change)}% "
            f"from {cat_orig} to {cat_mod} zone."
        )

        return jsonify({
            "city":           base_city,
            "original_aqi":   round(orig_aqi,  1),
            "modified_aqi":   round(mod_aqi,   1),
            "pct_change":     pct_change,
            "original_cat":   cat_orig,
            "modified_cat":   cat_mod,
            "original_color": col_orig,
            "modified_color": col_mod,
            "interpretation": interpretation,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/dataset-info", methods=["GET"])
def dataset_info():
    """Return info about the fixed dataset folder being used for training."""
    import glob
    csv_files = glob.glob(os.path.join(DATASET_FOLDER, "*.csv"))
    return jsonify({
        "folder":     DATASET_FOLDER,
        "csv_count":  len(csv_files),
        "csv_files":  [os.path.basename(f) for f in sorted(csv_files)],
        "message":    f"{len(csv_files)} CSV files found in dataset folder.",
    })


@app.route("/api/encodings", methods=["GET"])
def encodings():
    """Return city and pollutant label-encoder mappings (built during training)."""
    try:
        city_enc  = load_json("le_classes.json")      # {city_name: int}
        poll_enc  = load_json("le_poll_classes.json")  # {pollutant: int}
        return jsonify({"cities": city_enc, "pollutants": poll_enc})
    except FileNotFoundError:
        return jsonify({"error": "Encodings not available. Run: python train_model.py"}), 503
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/retrain", methods=["POST"])
def retrain():
    """SSE endpoint — streams training progress as server-sent events."""
    def generate():
        steps = [
            (1,  "Loading all CSV files from dataset folder …",  9),
            (2,  "Parsing dates, encoding cities & pollutants …", 18),
            (3,  "Feature selection (SelectKBest) …",             27),
            (4,  "Train/test split + StandardScaler …",           36),
            (5,  "Training Linear Regression …",                  45),
            (6,  "Ridge & Lasso regularization sweep …",          55),
            (7,  "KNN GridSearchCV (patience needed) …",          70),
            (8,  "K-Means clustering (k=2–10) …",                 79),
            (9,  "Computing t-SNE (800 samples) …",               88),
            (10, "Computing city stats …",                        94),
            (11, "Saving training summary …",                     100),
        ]

        train_script = os.path.join(BASE_DIR, "train_model.py")
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        proc = subprocess.Popen(
            [sys.executable, train_script],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            encoding="utf-8",
            env=env
        )

        step_idx = 0
        for line in proc.stdout:
            line = line.strip()
            if line.startswith("[") and "/11]" in line:
                if step_idx < len(steps):
                    n, msg, pct = steps[step_idx]
                    ev = json.dumps({"step": n, "message": msg, "pct": pct, "log": line})
                    yield f"data: {ev}\n\n"
                    step_idx += 1
            else:
                ev = json.dumps({"step": step_idx, "message": line, "pct": None, "log": line})
                yield f"data: {ev}\n\n"
            time.sleep(0.05)

        proc.wait()
        if proc.returncode == 0:
            yield f"data: {json.dumps({'step': 11, 'message': 'Training complete!', 'pct': 100, 'done': True})}\n\n"
        else:
            yield f"data: {json.dumps({'step': -1, 'message': 'Training failed. Check server logs.', 'pct': 0, 'done': True, 'error': True})}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )




# ─── Chatbot ──────────────────────────────────────────────────────────────────

def build_dataset_context() -> str:
    """Build a text context string from available data files for the chatbot."""
    ctx_parts = []

    # City stats
    city_stats_path = os.path.join(DATA_DIR, "city_stats.json")
    if os.path.exists(city_stats_path):
        try:
            with open(city_stats_path) as f:
                cs = json.load(f)
            lines = ["## City AQI Statistics (Annual Averages)"]
            ranked = sorted(cs.items(), key=lambda x: x[1].get("annual_avg_aqi", 0), reverse=True)
            for city, info in ranked:
                lines.append(
                    f"- {city}: AQI={info.get('annual_avg_aqi','?')}, "
                    f"Top pollutant={info.get('top_pollutant','?')}, "
                    f"PM2.5={info.get('pm25_mean','?')}, PM10={info.get('pm10_mean','?')}, "
                    f"NO2={info.get('no2_mean','?')}, Worst month={info.get('worst_month','?')}"
                )
            ctx_parts.append("\n".join(lines))
        except Exception:
            pass

    # Training summary
    ts_path = os.path.join(DATA_DIR, "training_summary.json")
    if os.path.exists(ts_path):
        try:
            with open(ts_path) as f:
                ts = json.load(f)
            lines = ["## ML Model Performance"]
            ds = ts.get("dataset", {})
            lines.append(f"- Dataset: {ds.get('total_rows','?')} rows, {ds.get('cities','?')} cities, {ds.get('date_range','?')}")
            knn = ts.get("knn", {})
            lr  = ts.get("linear_regression", {})
            lines.append(f"- KNN model: RMSE={knn.get('rmse','?')}, R²={knn.get('r2','?')}, Best params={knn.get('best_params','?')}")
            lines.append(f"- Linear Regression: RMSE={lr.get('rmse','?')}, R²={lr.get('r2','?')}, CV RMSE={lr.get('cv_mean','?')}±{lr.get('cv_std','?')}")
            lines.append(f"- Selected features: {ts.get('selected_features', [])}")
            ctx_parts.append("\n".join(lines))
        except Exception:
            pass

    # Cluster data
    cl_path = os.path.join(DATA_DIR, "cluster_data.json")
    if os.path.exists(cl_path):
        try:
            with open(cl_path) as f:
                cl = json.load(f)
            profiles = cl.get("profiles", {})
            lines = ["## Zone Cluster Profiles (K-Means k=4)"]
            for cid, p in profiles.items():
                lines.append(f"- Cluster {cid} ({p.get('name','?')}): mean AQI={p.get('mean_aqi','?')}, cities={p.get('cities',[])}")
            ctx_parts.append("\n".join(lines))
        except Exception:
            pass

    return "\n\n".join(ctx_parts) if ctx_parts else "No dataset loaded yet."


SYSTEM_PROMPT = """You are AQI Assist, an intelligent air quality expert embedded in the AQI India Dashboard — \
an ML-powered platform for monitoring and forecasting air quality across 26 Indian cities.

You have deep knowledge about:
- Air Quality Index (AQI) levels, categories, pollutants (PM2.5, PM10, NO2, SO2, CO, NH3, O3, Benzene)
- Health effects of air pollution and specific precautions for different AQI levels
- WHO air quality guidelines and Indian NAAQS standards
- Seasonal patterns of air pollution in India (winter smog, monsoon, festivals like Diwali)
- City-by-city air quality comparison and analysis
- The ML models used: K-Nearest Neighbors (KNN), Linear Regression, Ridge/Lasso, K-Means clustering, t-SNE
- Healthcare measures: masks (N95 vs surgical), air purifiers, indoor plants, nutrition for lung health
- Vulnerable populations: children, elderly, pregnant women, asthma/COPD patients
- India-specific AQI categories: Good (0-50), Satisfactory (51-100), Moderate (101-200), Poor (201-300), Very Poor (301-400), Severe (401+)

DASHBOARD DATASET CONTEXT:
{dataset_context}

RULES:
- Be concise, friendly and helpful. Use bullet points for lists.
- When asked about a specific city, use the dataset context above.
- When asked about health or precautions, give actionable advice.
- If data is not in the context, say so clearly but still answer from general knowledge.
- Use emojis where appropriate (🌬️ 🏭 😷 🌿 ❤️ 📊).
- Always answer in the language the user asks in (default: English).
"""


def rule_based_answer(question: str) -> str:
    """Simple rule-based fallback if no API key is configured."""
    q = question.lower()

    if any(w in q for w in ["aqi", "air quality index", "what is aqi"]):
        return (
            "**AQI (Air Quality Index)** is a number used to communicate how polluted the air is 🌬️\n\n"
            "**India AQI Categories:**\n"
            "- 🟢 0–50: Good\n- 🟡 51–100: Satisfactory\n- 🟠 101–200: Moderate\n"
            "- 🔴 201–300: Poor\n- 🔴 301–400: Very Poor\n- 🟣 401+: Severe\n\n"
            "Higher AQI = more pollution = greater health concern."
        )
    if any(w in q for w in ["mask", "n95", "wear"]):
        return (
            "**Mask Recommendations 😷**\n\n"
            "- **AQI < 100**: No mask needed for healthy people\n"
            "- **AQI 100–200**: Sensitive groups should wear N95\n"
            "- **AQI 200–300**: Everyone should wear N95 outdoors\n"
            "- **AQI 300+**: Stay indoors; N95 mandatory if going out\n\n"
            "N95 masks filter 95% of PM2.5 particles. Surgical masks offer minimal protection against PM2.5."
        )
    if any(w in q for w in ["precaution", "protect", "health", "safe"]):
        return (
            "**Health Precautions for High AQI ❤️**\n\n"
            "- Wear N95/FFP2 masks outdoors\n"
            "- Avoid morning outdoor exercise (pollution peaks at dawn)\n"
            "- Use HEPA air purifiers indoors\n"
            "- Keep windows closed during smog episodes\n"
            "- Stay hydrated and eat antioxidant-rich foods (vitamin C, E)\n"
            "- Children, elderly, and asthma patients should limit outdoor time\n"
            "- Monitor AQI before planning outdoor activities"
        )
    if any(w in q for w in ["pm2.5", "pm 2.5", "particulate"]):
        return (
            "**PM2.5 (Fine Particulate Matter) 🏭**\n\n"
            "PM2.5 are particles < 2.5 micrometers — small enough to penetrate deep into lungs and bloodstream.\n\n"
            "- WHO guideline: < 15 μg/m³ (annual mean)\n"
            "- India NAAQS: < 60 μg/m³ (annual mean)\n"
            "- **Main sources**: Vehicle exhaust, crop burning, industrial emissions, construction dust\n"
            "- **Health effects**: Respiratory disease, cardiovascular disease, cancer risk with long-term exposure"
        )
    if any(w in q for w in ["delhi", "most polluted"]):
        return (
            "**Delhi Air Quality 🏙️**\n\n"
            "Delhi consistently ranks among the world's most polluted capitals.\n\n"
            "- Annual mean AQI typically ~220 in the dataset\n"
            "- Worst months: November–January (severe smog due to crop burning + winter inversion)\n"
            "- Top pollutants: PM2.5, PM10\n"
            "- \"Hazardous\" days peak post-Diwali\n\n"
            "**Delhi-specific precautions**: Use air purifiers at home, avoid morning walks Nov–Jan, check daily AQI on CPCB Sameer app."
        )
    if any(w in q for w in ["bangalore", "bengaluru", "cleanest"]):
        return (
            "**Bangalore Air Quality 🌿**\n\n"
            "Bangalore is one of the cleanest major Indian cities.\n\n"
            "- Annual mean AQI ~75 in the dataset (Satisfactory range)\n"
            "- Green urban canopy and lower industrial density helps\n"
            "- Still affected by vehicle emissions and construction dust\n"
            "- Generally safe for outdoor activities year-round"
        )
    if any(w in q for w in ["model", "knn", "machine learning", "algorithm", "accuracy"]):
        return (
            "**ML Models Used in This Dashboard 🤖**\n\n"
            "- **KNN Regressor**: Best prediction model, optimized via GridSearchCV\n"
            "- **Linear Regression**: Baseline model with regularization (Ridge/Lasso)\n"
            "- **K-Means (k=4)**: City clustering into Clean/Moderate/Polluted/Critical zones\n"
            "- **SelectKBest**: Feature selection (top 8 features by F-score)\n"
            "- **t-SNE**: 2D visualization of cluster structure\n"
            "- **5-Fold Cross-Validation**: Model validation\n\n"
            "Check the **About** tab for live RMSE and R² scores!"
        )
    if any(w in q for w in ["winter", "season", "monsoon", "diwali"]):
        return (
            "**Seasonal AQI Patterns in India 🌦️**\n\n"
            "- **Winter (Nov–Feb)**: WORST season — cold air traps pollution near ground (thermal inversion), crop stubble burning in Punjab/Haryana\n"
            "- **Monsoon (Jun–Sep)**: BEST season — rain washes out pollutants, AQI drops 30–40%\n"
            "- **Summer (Mar–May)**: Moderate — dust storms in north India worsen PM10\n"
            "- **Post-Diwali**: Acute spike in PM2.5 and heavy metals from firecrackers"
        )
    if any(w in q for w in ["who", "guideline", "standard", "limit"]):
        return (
            "**WHO & India Air Quality Standards 📋**\n\n"
            "| Pollutant | WHO Guideline | India NAAQS |\n"
            "|-----------|--------------|-------------|\n"
            "| PM2.5 | 15 μg/m³ | 60 μg/m³ |\n"
            "| PM10 | 45 μg/m³ | 100 μg/m³ |\n"
            "| NO₂ | 25 μg/m³ | 80 μg/m³ |\n"
            "| SO₂ | 40 μg/m³ | 80 μg/m³ |\n"
            "| O₃ | 100 μg/m³ | 180 μg/m³ |\n"
            "| CO | 4 mg/m³ | 10 mg/m³ |\n\n"
            "India's standards are generally 2–4× more lenient than WHO guidelines."
        )
    if any(w in q for w in ["child", "children", "elderly", "pregnant", "asthma"]):
        return (
            "**Vulnerable Groups & Air Pollution ❤️**\n\n"
            "**Children**: Lungs still developing — PM2.5 exposure linked to reduced lung function. Avoid outdoor sports on AQI > 150.\n\n"
            "**Elderly**: Higher risk of heart attacks and strokes from PM2.5. Use air purifiers at home; consult doctor about outdoor activity.\n\n"
            "**Pregnant women**: Air pollution linked to low birth weight and preterm birth. Extra caution needed in AQI > 100 zones.\n\n"
            "**Asthma/COPD patients**: Always carry inhaler; avoid AQI > 100 outdoors; use N95 masks; check CPCB Sameer app daily."
        )
    if any(w in q for w in ["purifier", "hepa", "indoor"]):
        return (
            "**Indoor Air Quality Tips 🏠**\n\n"
            "- **HEPA air purifiers** filter PM2.5 effectively — size purifier to room area (m²)\n"
            "- Keep windows closed during high-AQI days\n"
            "- **Indoor plants** help slightly (snake plant, spider plant, peace lily)\n"
            "- Avoid cooking on high-smoke settings during smog days\n"
            "- Use exhaust fans while cooking\n"
            "- Vacuum with HEPA filter regularly"
        )

    # Try to answer from dataset context
    try:
        cs_path = os.path.join(DATA_DIR, "city_stats.json")
        if os.path.exists(cs_path):
            with open(cs_path) as f:
                cs = json.load(f)
            for city in cs:
                if city.lower() in q:
                    info = cs[city]
                    return (
                        f"**{city} Air Quality 📊**\n\n"
                        f"- Annual Average AQI: **{info.get('annual_avg_aqi', '?')}**\n"
                        f"- Top Pollutant: {info.get('top_pollutant', '?')}\n"
                        f"- PM2.5 Mean: {info.get('pm25_mean', '?')} μg/m³\n"
                        f"- PM10 Mean: {info.get('pm10_mean', '?')} μg/m³\n"
                        f"- Worst Month: Month #{info.get('worst_month', '?')}\n"
                        f"- Best Month: Month #{info.get('best_month', '?')}"
                    )
    except Exception:
        pass

    return (
        "I'm AQI Assist 🌬️ — I can help with:\n\n"
        "- **City AQI data** (e.g. 'What is Delhi AQI?')\n"
        "- **Health precautions** (e.g. 'How to protect myself?')\n"
        "- **Pollutant info** (e.g. 'What is PM2.5?')\n"
        "- **Seasonal patterns** (e.g. 'Why is winter worse?')\n"
        "- **ML model info** (e.g. 'How does the KNN model work?')\n\n"
        "Ask me anything about air quality!"
    )


@app.route("/api/chat", methods=["POST"])
def chat():
    """Chatbot endpoint — uses Gemini API if GEMINI_API_KEY is set, else rule-based fallback."""
    try:
        body = request.get_json(force=True)
        user_msg = body.get("message", "").strip()
        history  = body.get("history", [])   # list of {role, text}

        if not user_msg:
            return jsonify({"error": "Empty message."}), 400

        api_key = os.environ.get("GEMINI_API_KEY", "")

        if api_key:
            try:
                import requests as req
                dataset_ctx = build_dataset_context()
                system_prompt = SYSTEM_PROMPT.format(dataset_context=dataset_ctx)

                # Build conversation for Gemini
                if history:
                    contents = []
                    contents.append({"role": "user",  "parts": [{"text": system_prompt}]})
                    contents.append({"role": "model", "parts": [{"text": "Understood! I'm AQI Assist, ready to help. 🌬️"}]})
                    for h in history[-10:]:
                        role = "user" if h.get("role") == "user" else "model"
                        contents.append({"role": role, "parts": [{"text": h.get("text", "")}]})
                    contents.append({"role": "user", "parts": [{"text": user_msg}]})
                else:
                    contents = [{
                        "role": "user",
                        "parts": [{"text": system_prompt + "\n\nUser question: " + user_msg}]
                    }]

                # Try models in order until one works (lite models have higher free quota)
                models_to_try = [
                    "gemini-2.0-flash-lite",
                    "gemini-2.0-flash",
                    "gemini-2.5-flash-lite",
                    "gemini-flash-lite-latest",
                    "gemini-flash-latest",
                ]
                base_url = "https://generativelanguage.googleapis.com/v1beta/models"
                payload = {
                    "contents": contents,
                    "generationConfig": {"temperature": 0.7, "maxOutputTokens": 800},
                }

                last_err = None
                for model in models_to_try:
                    try:
                        url = f"{base_url}/{model}:generateContent?key={api_key}"
                        resp = req.post(url, json=payload, timeout=30)
                        if resp.status_code in (404, 429):
                            err_msg = resp.json().get("error", {}).get("message", "")[:80]
                            last_err = f"{model} [{resp.status_code}]: {err_msg}"
                            continue
                        resp.raise_for_status()
                        data = resp.json()
                        answer = data["candidates"][0]["content"]["parts"][0]["text"]
                        return jsonify({"answer": answer, "source": "gemini", "model": model})
                    except Exception as model_err:
                        last_err = str(model_err)
                        continue

                # All models failed — fall back to rule-based
                answer = rule_based_answer(user_msg)
                note = "quota exceeded — using local knowledge" if "429" in str(last_err) else f"Gemini unavailable, using local knowledge"
                return jsonify({"answer": answer, "source": "local", "note": note})

            except Exception as api_err:
                # API call failed — graceful fallback
                answer = rule_based_answer(user_msg)
                return jsonify({"answer": answer, "source": "local",
                                "note": f"API error: {api_err}"})
        else:
            answer = rule_based_answer(user_msg)
            return jsonify({"answer": answer, "source": "local"})

    except Exception as e:
        return jsonify({"error": str(e)}), 500



if __name__ == "__main__":
    app.run(debug=True, port=5000)
