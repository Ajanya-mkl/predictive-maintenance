# 🔧 Predictive Maintenance System

> **Predicting machine failure before it happens** — End-to-end ML pipeline for Remaining Useful Life (RUL) prediction, deployed as a REST API with a real-time fleet monitoring dashboard.

![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat-square&logo=python)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green?style=flat-square&logo=fastapi)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red?style=flat-square&logo=streamlit)
![Docker](https://img.shields.io/badge/Docker-ready-blue?style=flat-square&logo=docker)

---

## 📌 Overview

This project implements a complete **Predictive Maintenance (PdM)** system trained on the **NASA CMAPSS FD004** dataset — a widely used benchmark for turbofan engine degradation simulation, and a strong proxy for real-world industrial sensor streams (steel plants, rolling mills, blast furnaces).

The system predicts **Remaining Useful Life (RUL)** — how many operational cycles remain before an engine is expected to fail — and classifies each engine into health zones:

| Zone | RUL | Action |
|------|-----|--------|
| 🟢 HEALTHY | > 60 cycles | No action needed |
| 🟡 WARNING | 31 – 60 cycles | Schedule inspection |
| 🔴 CRITICAL | ≤ 30 cycles | Immediate maintenance |

---

## 🏆 Results

| Model | Val RMSE | Val MAE | Val R² | NASA Score | Time |
|-------|----------|---------|--------|------------|------|
| Random Forest | 19.889 | 13.8 | 0.7612 | 221,403 | 27.6s |
| Gradient Boosting | 19.821 | 14.1 | 0.7628 | 200,394 | 122.8s |
| **XGBoost ★** | **19.458** | **13.6** | **0.7714** | **184,841** | **0.8s** |

> XGBoost selected — best on every metric, 150× faster than Gradient Boosting.

---

## 📁 Project Structure

```
predictive-maintenance/
│
├── data/
│   ├── raw/                          # NASA CMAPSS FD004 CSV files
│   │   ├── processed_train_FD004.csv
│   │   ├── processed_test_FD004.csv
│   │   └── processed_test_RUL_FD004.csv
│   └── processed/                    # Engineered features + plots
│
├── notebooks/
│   ├── 01_EDA.ipynb                  # Exploratory data analysis (10 cells)
│   ├── 02_feature_engineering.ipynb  # Feature pipeline (8 cells)
│   └── 03_model_training.ipynb       # Model training & evaluation (11 cells)
│
├── src/
│   ├── utils.py                      # RMSE, MAE, NASA Score, R² functions
│   ├── preprocess.py                 # Preprocessor class (rolling features, scaling)
│   ├── predict.py                    # RULPredictor class (inference logic)
│   └── train.py                      # Training script — run directly
│
├── api/
│   ├── schemas.py                    # Pydantic v2 request/response models
│   └── main.py                       # FastAPI app (routes, middleware)
│
├── dashboard/
│   └── app.py                        # Streamlit dashboard (4 pages)
│
├── models/
│   ├── best_model.pkl                # Trained XGBoost model (joblib)
│   ├── scaler.pkl                    # Fitted MinMaxScaler
│   └── feature_meta.json             # Feature list + training metrics
│
├── tests/
│   └── test_api.py                   # 11 pytest smoke tests
│
├── Dockerfile                        # 2-stage build (builder + runtime)
├── Dockerfile.streamlit              # Streamlit container
├── docker-compose.yml                # Orchestrates API + dashboard
├── requirements.txt                  # Pinned Python dependencies
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone and setup

```bash
git clone https://github.com/your-username/predictive-maintenance.git
cd predictive-maintenance

pip install -r requirements.txt
```

### 2. Add dataset files

```bash
# Place the 3 CMAPSS CSV files in data/raw/
cp processed_train_FD004.csv     data/raw/
cp processed_test_FD004.csv      data/raw/
cp processed_test_RUL_FD004.csv  data/raw/
```

### 3. Train the model

```bash
python src/train.py
```

Output:
```
Training XGBoost...
XGBoost    RMSE=19.458  MAE=13.6  R²=0.7714  NASA=184,841
Best model saved → models/best_model.pkl
```

### 4. Start the API

```bash
python -m uvicorn api.main:app --reload --port 8000
```

Open **http://127.0.0.1:8000/docs** for interactive Swagger UI.

### 5. Launch the dashboard

```bash
# New terminal
streamlit run dashboard/app.py
```

Open **http://localhost:8501**

---

## 🐳 Docker Deployment

```bash
docker compose up --build
```

| Service | URL |
|---------|-----|
| REST API | http://localhost:8000 |
| Swagger UI | http://localhost:8000/docs |
| Dashboard | http://localhost:8501 |

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Service info |
| GET | `/health` | Model status + uptime |
| POST | `/predict` | Single engine RUL prediction |
| POST | `/predict/batch` | Batch predictions (up to 500 engines) |
| GET | `/docs` | Swagger UI |

### Example request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "unit_number": 1,
    "time_in_cycles": 200,
    "op_setting_1": 42.0049,
    "op_setting_2": 0.84,
    "op_setting_3": 100.0,
    "sensor_1": 518.67,  "sensor_2": 580.0,
    "sensor_3": 1420.0,  "sensor_4": 1130.0,
    "sensor_5": 5.5,     "sensor_6": 21.6,
    "sensor_7": 140.0,   "sensor_8": 2220.0,
    "sensor_9": 8380.0,  "sensor_10": 1.3,
    "sensor_11": 43.0,   "sensor_12": 135.0,
    "sensor_13": 2390.0, "sensor_14": 8055.0,
    "sensor_15": 9.4,    "sensor_16": 0.02,
    "sensor_17": 334.0,  "sensor_18": 2223.0,
    "sensor_19": 100.0,  "sensor_20": 14.8,
    "sensor_21": 8.9
  }'
```

### Example response

```json
{
  "unit_number": 1,
  "time_in_cycles": 200,
  "predicted_rul": 23.4,
  "health_status": "CRITICAL",
  "health_pct": 18.7,
  "alert_message": "IMMEDIATE MAINTENANCE REQUIRED — RUL=23.4 cycles (≤30)",
  "model_version": "XGBoost"
}
```

---

## 📊 Dashboard Pages

| Page | Description |
|------|-------------|
| **Fleet Overview** | KPI cards, predicted vs true RUL scatter, status donut, engine table |
| **Engine Detail** | Health gauge, RUL degradation curve, 6-panel sensor trends |
| **Model Performance** | RMSE · MAE · R² · NASA Score, error distribution, residuals |
| **Alerts** | Critical/warning alert boxes, RUL bar chart, CSV download |

---

## ⚙️ Feature Engineering

| Step | What happens |
|------|-------------|
| Drop flat sensors | 7 sensors with variance < 1.0 removed (sensor_1, 5, 6, 10, 16, 18, 19) |
| Clip RUL at 125 | Piecewise-linear label — early cycles look identical, clipping removes noise |
| Rolling features | 5-cycle and 10-cycle rolling mean per sensor, grouped by engine unit |
| MinMax scaling | Fit on training data only — prevents data leakage on test set |
| **Total features** | **45** (3 op settings + 14 raw sensors + 28 rolling features) |

---

## 🧪 Tests

```bash
pytest tests/test_api.py -v
```

```
test_root                          PASSED
test_health                        PASSED
test_predict_single_returns_200    PASSED
test_predict_response_shape        PASSED
test_predict_rul_in_valid_range    PASSED
test_predict_health_pct_range      PASSED
test_predict_status_is_valid_enum  PASSED
test_batch_predict                 PASSED
test_batch_counts_add_up           PASSED
test_missing_field_returns_422     PASSED
test_docs_available                PASSED

11 passed ✅
```

---

## 📦 Tech Stack

| Layer | Tools |
|-------|-------|
| Data processing | Python, pandas, NumPy, scikit-learn |
| Machine learning | XGBoost, Random Forest, Gradient Boosting, joblib |
| API framework | FastAPI, Uvicorn, Gunicorn, Pydantic v2 |
| Dashboard | Streamlit, Plotly |
| Containerisation | Docker, docker-compose |
| Testing | pytest, httpx |
| Notebooks | Jupyter |

---

## 📸 Screenshots

### 🗂 Fleet Overview
> KPI cards · Predicted vs True RUL scatter · Status donut · Engine fleet table

![Fleet Overview](screenshots/fleet_overview.png)

---

### 🔍 Engine Detail
> Health gauge · RUL degradation curve · 6-panel sensor trends

![Engine Detail](screenshots/engine_detail.png)

---

### 📈 Model Performance
> RMSE · MAE · R² · NASA Score · Error distribution · Residuals

![Model Performance](screenshots/model_performance.png)

---

### 🚨 Alerts
> Critical/warning alert boxes · RUL bar chart · CSV download

![Alerts](screenshots/alerts.png)

---

## 📂 Dataset

**NASA CMAPSS FD004** — Commercial Modular Aero-Propulsion System Simulation

> Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation.* Proceedings of the 1st International Conference on Prognostics and Health Management (PHM).

- 249 training engines × full degradation lifecycle
- 248 test engines × last observable cycles
- 21 sensor channels per cycle
- 6 operating conditions · 2 fault modes
- Target: RUL (Remaining Useful Life in cycles)

---

## 🔮 Future Scope

- LSTM / Transformer for capturing long-range temporal dependencies
- Live OPC-UA / SCADA real-time sensor streaming
- Automated retraining trigger on model drift detection
- Edge deployment on Raspberry Pi / NVIDIA Jetson
- Multi-equipment fleet (pumps, compressors, conveyor belts)

---

## 👩‍💻 Author

**Ajanya M**
PG Diploma in Data Science & Data Analytics
University of Calicut · Kerala, India

📧 mkl.ajanya@gmail.com
🔗 [LinkedIn](https://linkedin.com/in/ajanya-m)
🐙 [GitHub](https://github.com/ajanya-m)

---

## 📄 License

This project is for academic purposes as part of the PG Diploma mini project at the University of Calicut.

---

<p align="center">Built with ❤️ using Python · XGBoost · FastAPI · Streamlit · Docker</p>