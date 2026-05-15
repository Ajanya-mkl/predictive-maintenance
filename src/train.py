"""
train.py — Model training, evaluation, and serialisation

Usage (from project root):
    python src/train.py

Outputs:
    models/best_model.pkl
    models/scaler.pkl
    models/feature_meta.json
"""

import os
import sys
import json
import time
import logging
import argparse
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics  import mean_squared_error, mean_absolute_error, r2_score

# Allow imports from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.preprocess import Preprocessor
from src.utils      import (
    nasa_score, rmse, print_metrics,
    engine_level_split, evaluate_all_models,
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
)
logger = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────
DATA_DIR  = os.getenv('DATA_DIR',  'Data/processed')
MODEL_DIR = os.getenv('MODEL_DIR', 'models')
TRAIN_CSV = os.path.join(DATA_DIR, 'processed_train_FD004.csv')
TEST_CSV  = os.path.join(DATA_DIR, 'processed_test_FD004.csv')
RUL_CSV   = os.path.join(DATA_DIR, 'processed_test_RUL_FD004.csv')


# ── Model registry ─────────────────────────────────────
def get_models(use_xgb: bool = True) -> dict:
    """
    Return a dict of {name: unfitted model}.
    XGBoost is optional — falls back to GradientBoosting.
    """
    models = {
        'RandomForest': RandomForestRegressor(
            n_estimators=200, max_depth=12,
            min_samples_leaf=4,
            random_state=42, n_jobs=-1,
        ),
        'GradientBoosting': GradientBoostingRegressor(
            n_estimators=200, max_depth=5,
            learning_rate=0.05, subsample=0.8,
            random_state=42,
        ),
    }

    if use_xgb:
        try:
            import xgboost as xgb
            models['XGBoost'] = xgb.XGBRegressor(
                n_estimators=300, max_depth=6,
                learning_rate=0.05, subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1, reg_lambda=1.0,
                random_state=42, n_jobs=-1, verbosity=0,
            )
            logger.info('XGBoost included in training')
        except ImportError:
            logger.warning('XGBoost not installed — skipping')

    return models


# ── Main training function ─────────────────────────────
def train(args) -> None:

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)

    # ── 1. Load raw data ───────────────────────────────
    logger.info('Loading data...')
    train_df = pd.read_csv(TRAIN_CSV)
    test_df  = pd.read_csv(TEST_CSV)
    rul_df   = pd.read_csv(RUL_CSV)
    logger.info(f'  Train: {train_df.shape}  '
                f'Test: {test_df.shape}')

    # ── 2. Preprocess ──────────────────────────────────
    logger.info('Preprocessing...')
    prep     = Preprocessor(
        scaler_path=os.path.join(MODEL_DIR, 'scaler.pkl'),
        meta_path  =os.path.join(MODEL_DIR, 'feature_meta.json'),
    )
    train_fe = prep.fit_transform(train_df,  fit=True)
    test_fe  = prep.fit_transform(test_df,   fit=False)
    prep.save()

    # Save processed datasets
    train_fe.to_csv('Data/processed/train_features.csv', index=False)
    test_fe.to_csv( 'Data/processed/test_features.csv',  index=False)
    logger.info('Processed CSVs saved')

    FEATURE_COLS = prep.feature_cols
    TARGET_COL   = prep.target_col
    MAX_RUL      = prep.max_rul

    # ── 3. Engine-level train / val split ──────────────
    logger.info('Splitting data by engine...')
    X_tr, y_tr, X_val, y_val = engine_level_split(
        train_fe, FEATURE_COLS, TARGET_COL, val_frac=0.2
    )
    logger.info(f'  Train rows: {len(X_tr):,}  '
                f'Val rows: {len(X_val):,}')

    # ── 4. Train all models ────────────────────────────
    logger.info('Training models...')
    models  = get_models(use_xgb=not args.no_xgb)
    results = {}

    for name, model in models.items():
        logger.info(f'  Fitting {name}...')
        t0 = time.time()
        model.fit(X_tr, y_tr)
        elapsed = round(time.time() - t0, 1)

        preds = np.clip(model.predict(X_val), 0, MAX_RUL)
        results[name] = {
            'model':   model,
            'preds':   preds,
            'rmse':    rmse(y_val, preds),
            'mae':     mean_absolute_error(y_val, preds),
            'r2':      r2_score(y_val, preds),
            'nasa':    nasa_score(y_val, preds),
            'time_s':  elapsed,
        }
        logger.info(
            f'  {name:20s} RMSE={results[name]["rmse"]:.3f}  '
            f'R²={results[name]["r2"]:.4f}  '
            f'NASA={results[name]["nasa"]:.0f}  '
            f'({elapsed}s)'
        )

    # ── 5. Select best model ───────────────────────────
    best_name  = min(results, key=lambda k: results[k]['rmse'])
    best_model = results[best_name]['model']
    logger.info(f'Best model: {best_name}  '
                f'(RMSE={results[best_name]["rmse"]:.3f})')

    # ── 6. Evaluate on official test set ───────────────
    logger.info('Evaluating on test set...')
    test_last  = prep.get_last_per_unit(test_fe)
    test_last  = test_last.merge(
        rul_df[['unit_number', 'RUL']], on='unit_number', how='left'
    )
    X_test     = test_last[FEATURE_COLS].values
    y_test     = test_last['RUL'].values
    test_preds = np.clip(best_model.predict(X_test), 0, MAX_RUL)

    test_rmse  = rmse(y_test, test_preds)
    test_mae   = mean_absolute_error(y_test, test_preds)
    test_nasa  = nasa_score(y_test, test_preds)
    logger.info(
        f'Test  RMSE={test_rmse:.3f}  '
        f'MAE={test_mae:.3f}  '
        f'NASA={test_nasa:.0f}'
    )

    # ── 7. Save best model + metadata ─────────────────
    model_path = os.path.join(MODEL_DIR, 'best_model.pkl')
    joblib.dump(best_model, model_path)
    logger.info(f'Model saved → {model_path}')

    # Update feature_meta with training results
    meta_path = os.path.join(MODEL_DIR, 'feature_meta.json')
    with open(meta_path) as f:
        meta = json.load(f)

    meta.update({
        'best_model':  best_name,
        'val_rmse':    round(results[best_name]['rmse'], 4),
        'val_mae':     round(results[best_name]['mae'],  4),
        'val_r2':      round(results[best_name]['r2'],   4),
        'val_nasa':    round(results[best_name]['nasa'], 1),
        'test_rmse':   round(test_rmse, 4),
        'test_mae':    round(test_mae,  4),
        'test_nasa':   round(test_nasa, 1),
        'all_models': {
            k: {
                'val_rmse': round(v['rmse'], 4),
                'val_mae':  round(v['mae'],  4),
                'val_r2':   round(v['r2'],   4),
                'val_nasa': round(v['nasa'], 1),
                'time_s':   v['time_s'],
            }
            for k, v in results.items()
        }
    })

    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)
    logger.info(f'Metadata updated → {meta_path}')

    # ── 8. Final summary ───────────────────────────────
    print('\n' + '='*50)
    print('  TRAINING COMPLETE')
    print('='*50)
    print(f'  Best model  : {best_name}')
    print(f'  Val  RMSE   : {results[best_name]["rmse"]:.3f}')
    print(f'  Val  MAE    : {results[best_name]["mae"]:.3f}')
    print(f'  Val  R²     : {results[best_name]["r2"]:.4f}')
    print(f'  Test RMSE   : {test_rmse:.3f}')
    print(f'  Test NASA   : {test_nasa:.0f}')
    print('='*50)
    print(f'  Saved:  {model_path}')
    print(f'          {os.path.join(MODEL_DIR, "scaler.pkl")}')
    print(f'          {meta_path}')
    print('='*50)


# ── CLI entry point ────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Train predictive maintenance RUL model'
    )
    parser.add_argument(
        '--no-xgb', action='store_true',
        help='Skip XGBoost (use if not installed)'
    )
    args = parser.parse_args()
    train(args)