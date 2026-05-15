"""
main.py — FastAPI application
Predictive Maintenance REST API — CMAPSS FD004

Endpoints
---------
GET  /                   Welcome + links
GET  /health             Model & service health check
POST /predict            Single engine RUL prediction
POST /predict/batch      Batch predictions (up to 500 engines)
GET  /docs               Swagger UI  (auto-generated)
GET  /redoc              ReDoc UI    (auto-generated)

Run locally
-----------
    uvicorn api.main:app --reload --port 8000

Run in production (inside Docker)
----------------------------------
    gunicorn api.main:app \
        --worker-class uvicorn.workers.UvicornWorker \
        --workers 4 \
        --bind 0.0.0.0:8000
"""

from __future__ import annotations

import os
import sys
import time
import logging
from contextlib import asynccontextmanager
from datetime   import datetime, timezone

from fastapi                  import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors  import CORSMiddleware
from fastapi.responses        import JSONResponse

# Allow running from project root:  uvicorn api.main:app
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from api.schemas import (
    SensorReading,
    BatchSensorReading,
    PredictionResponse,
    BatchPredictionResponse,
    HealthCheckResponse,
    ErrorResponse,
)
from src.predict import RULPredictor

# ── Logging ────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(name)s | %(message)s',
)
logger = logging.getLogger(__name__)

# ── Model paths (configurable via env vars) ────────────
MODEL_PATH  = os.getenv('MODEL_PATH',  'models/best_model.pkl')
SCALER_PATH = os.getenv('SCALER_PATH', 'models/scaler.pkl')
META_PATH   = os.getenv('META_PATH',   'models/feature_meta.json')

# ── Global predictor instance ──────────────────────────
predictor: RULPredictor | None = None
_start_time: float = 0.0


# ══════════════════════════════════════════════════════
# LIFESPAN — load model on startup
# ══════════════════════════════════════════════════════

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup; release on shutdown."""
    global predictor, _start_time
    _start_time = time.time()

    logger.info('Starting up — loading model...')
    try:
        predictor = RULPredictor(
            model_path=MODEL_PATH,
            scaler_path=SCALER_PATH,
            meta_path=META_PATH,
        )
        if predictor.is_loaded:
            logger.info(
                f'Model ready: {predictor.model_version}'
            )
        else:
            logger.warning(
                'Model file not found — running in DEMO mode '
                '(fallback heuristic will be used for predictions)'
            )
    except Exception as exc:
        logger.exception(f'Failed to initialise predictor: {exc}')
        predictor = None

    yield  # ← application runs here

    logger.info('Shutting down.')


# ══════════════════════════════════════════════════════
# APP DEFINITION
# ══════════════════════════════════════════════════════

app = FastAPI(
    title='PredMaint API',
    description=(
        '## Predictive Maintenance REST API\n\n'
        'Predicts **Remaining Useful Life (RUL)** of industrial '
        'engines from 21 sensor readings and 3 operational settings.\n\n'
        '### Health status zones\n'
        '| Status | RUL range | Action |\n'
        '|--------|-----------|--------|\n'
        '| 🟢 `HEALTHY`  | > 60 cycles  | No action needed |\n'
        '| 🟡 `WARNING`  | 31–60 cycles | Schedule inspection |\n'
        '| 🔴 `CRITICAL` | ≤ 30 cycles  | Immediate maintenance |\n\n'
        '### Dataset\n'
        'NASA CMAPSS FD004 — turbofan engine degradation simulation.\n\n'
        '### Source\n'
        'Model trained with `src/train.py`. '
        'See `/health` for loaded model version.'
    ),
    version='1.0.0',
    contact={
        'name':  'Ajanya M',
        'email': 'mkl.ajanya@gmail.com',
    },
    lifespan=lifespan,
    responses={
        422: {'model': ErrorResponse, 'description': 'Validation error'},
        500: {'model': ErrorResponse, 'description': 'Internal server error'},
    },
)


# ══════════════════════════════════════════════════════
# MIDDLEWARE
# ══════════════════════════════════════════════════════

# CORS — allow Streamlit dashboard on same server
# Restrict allow_origins to your domain in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)


@app.middleware('http')
async def log_requests(request: Request, call_next):
    """Log every request with method, path, status, and duration."""
    start    = time.time()
    response = await call_next(request)
    duration = round((time.time() - start) * 1000, 1)
    logger.info(
        f'{request.method} {request.url.path} '
        f'→ {response.status_code} ({duration} ms)'
    )
    return response


# ══════════════════════════════════════════════════════
# DEPENDENCY — guard all prediction endpoints
# ══════════════════════════════════════════════════════

def require_predictor() -> RULPredictor:
    """
    Raises HTTP 503 if the predictor failed to initialise.
    Inject this into endpoints that need the model.
    """
    if predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                'Model is not available. '
                'The service may still be starting up — '
                'try again in a few seconds.'
            ),
        )
    return predictor


# ══════════════════════════════════════════════════════
# ROUTES
# ══════════════════════════════════════════════════════

# ── GET / ──────────────────────────────────────────────
@app.get(
    '/',
    tags=['General'],
    summary='Welcome',
)
async def root():
    """Service discovery endpoint — lists available routes."""
    return {
        'service':     'PredMaint API',
        'version':     '1.0.0',
        'description': 'Predictive Maintenance — RUL prediction',
        'endpoints': {
            'health':        'GET  /health',
            'predict_one':   'POST /predict',
            'predict_batch': 'POST /predict/batch',
            'docs':          'GET  /docs',
            'redoc':         'GET  /redoc',
        },
    }


# ── GET /health ────────────────────────────────────────
@app.get(
    '/health',
    response_model=HealthCheckResponse,
    tags=['General'],
    summary='Model & service health check',
)
async def health():
    """
    Returns current model status and uptime.
    Used by Docker HEALTHCHECK and load balancers.
    """
    loaded  = predictor is not None and predictor.is_loaded
    version = predictor.model_version if predictor else 'none'
    n_feat  = (
        len(predictor._prep.feature_cols)
        if predictor and predictor._prep
        else 0
    )
    return HealthCheckResponse(
        status='ok' if loaded else 'degraded',
        model_loaded=loaded,
        model_version=version,
        uptime_seconds=round(time.time() - _start_time, 1),
        n_features=n_feat,
    )


# ── POST /predict ──────────────────────────────────────
@app.post(
    '/predict',
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    tags=['Prediction'],
    summary='Predict RUL for a single engine',
    responses={
        200: {'description': 'Prediction returned successfully'},
        422: {'description': 'Invalid sensor data'},
        503: {'description': 'Model not available'},
    },
)
async def predict_single(reading: SensorReading):
    """
    Submit the latest sensor snapshot for one engine.
    Returns predicted RUL and health status.

    **Typical use case:** SCADA system pushes readings
    after every cycle; API responds within < 100 ms.
    """
    pred = require_predictor()
    try:
        result = pred.predict_one(reading.to_dict())
        return PredictionResponse(
            unit_number=result['unit_number'],
            time_in_cycles=result['time_in_cycles'],
            predicted_rul=result['predicted_rul'],
            health_status=result['status'],
            health_pct=result['health_pct'],
            alert_message=result.get('alert_message'),
            model_version=result['model_version'],
        )
    except Exception as exc:
        logger.exception('Single prediction failed')
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f'Prediction error: {str(exc)}',
        )


# ── POST /predict/batch ────────────────────────────────
@app.post(
    '/predict/batch',
    response_model=BatchPredictionResponse,
    status_code=status.HTTP_200_OK,
    tags=['Prediction'],
    summary='Predict RUL for up to 500 engines in one call',
    responses={
        200: {'description': 'Batch predictions returned successfully'},
        422: {'description': 'One or more readings failed validation'},
        503: {'description': 'Model not available'},
    },
)
async def predict_batch(payload: BatchSensorReading):
    """
    Submit up to **500** engine snapshots in one HTTP call.
    Returns per-engine predictions plus fleet-level summary KPIs.

    **Typical use case:** Nightly batch job scoring all plant
    equipment from the previous shift's historian export.
    """
    pred = require_predictor()
    try:
        sensor_dicts = [r.to_dict() for r in payload.readings]
        results      = pred.predict_batch(sensor_dicts)
        summary      = pred.get_fleet_summary(results)

        predictions = [
            PredictionResponse(
                unit_number=r['unit_number'],
                time_in_cycles=r['time_in_cycles'],
                predicted_rul=r['predicted_rul'],
                health_status=r['status'],
                health_pct=r['health_pct'],
                alert_message=r.get('alert_message'),
                model_version=r['model_version'],
            )
            for r in results
        ]

        return BatchPredictionResponse(
            predictions=predictions,
            total=summary['total'],
            critical_count=summary['critical'],
            warning_count=summary['warning'],
            healthy_count=summary['healthy'],
            avg_rul=summary['avg_rul'],
            min_rul=summary['min_rul'],
        )
    except Exception as exc:
        logger.exception('Batch prediction failed')
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f'Batch prediction error: {str(exc)}',
        )


# ══════════════════════════════════════════════════════
# GLOBAL EXCEPTION HANDLER
# ══════════════════════════════════════════════════════

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Catch any unhandled exception and return a clean JSON error."""
    logger.exception(
        f'Unhandled error on {request.method} {request.url.path}'
    )
    return JSONResponse(
        status_code=500,
        content={
            'detail':    'Internal server error',
            'path':      str(request.url.path),
            'timestamp': datetime.now(timezone.utc).isoformat(),
        },
    )