"""
predict.py — Inference logic (single engine and batch)

Usage:
    # Single prediction
    from src.predict import RULPredictor
    predictor = RULPredictor()
    result    = predictor.predict_one(sensor_dict)

    # Batch prediction from CSV
    results = predictor.predict_dataframe(test_df)
"""

import os
import sys
import json
import logging
import numpy as np
import pandas as pd
import joblib
from typing import List, Dict, Any, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.preprocess import Preprocessor
from src.utils      import nasa_score, rmse

logger = logging.getLogger(__name__)

# ── Thresholds (override via env vars) ────────────────
CRIT_THRESH = int(os.getenv('CRIT_THRESH', '30'))
WARN_THRESH = int(os.getenv('WARN_THRESH', '60'))
MAX_RUL     = float(os.getenv('MAX_RUL',   '125'))


# ── Health classification ──────────────────────────────
def classify_health(rul: float) -> Dict[str, Any]:
    """
    Map a predicted RUL value to a health status dict.

    Returns
    -------
    {
        'status':        'CRITICAL' | 'WARNING' | 'HEALTHY',
        'health_pct':    float  0–100,
        'alert_message': str | None,
        'color':         str  (for dashboard use),
    }
    """
    rul = float(rul)
    health_pct = round(min(100.0, rul / MAX_RUL * 100), 1)

    if rul <= CRIT_THRESH:
        return {
            'status':        'CRITICAL',
            'health_pct':    health_pct,
            'alert_message': (
                f'IMMEDIATE MAINTENANCE REQUIRED — '
                f'RUL = {rul:.1f} cycles (≤ {CRIT_THRESH})'
            ),
            'color': '#f85149',
        }
    elif rul <= WARN_THRESH:
        return {
            'status':        'WARNING',
            'health_pct':    health_pct,
            'alert_message': (
                f'Schedule inspection — '
                f'RUL = {rul:.1f} cycles (≤ {WARN_THRESH})'
            ),
            'color': '#e3b341',
        }
    return {
        'status':        'HEALTHY',
        'health_pct':    health_pct,
        'alert_message': None,
        'color':         '#3fb950',
    }


# ── Predictor class ────────────────────────────────────
class RULPredictor:
    """
    Wraps the trained model + preprocessor for inference.

    Parameters
    ----------
    model_path  : path to best_model.pkl
    scaler_path : path to scaler.pkl
    meta_path   : path to feature_meta.json
    """

    def __init__(
        self,
        model_path:  str = 'models/best_model.pkl',
        scaler_path: str = 'models/scaler.pkl',
        meta_path:   str = 'models/feature_meta.json',
    ):
        self.model_path  = model_path
        self.scaler_path = scaler_path
        self.meta_path   = meta_path
        self._model      = None
        self._prep       = None
        self._meta       = {}
        self._load()

    # ── Loading ───────────────────────────────────────
    def _load(self) -> None:
        """Load model, scaler, and metadata."""
        # Load model
        if os.path.exists(self.model_path):
            self._model = joblib.load(self.model_path)
            logger.info(f'Model loaded: {self.model_path}')
        else:
            logger.warning(
                f'Model not found at {self.model_path}. '
                'Predictions will use fallback heuristic.'
            )

        # Load preprocessor with saved scaler
        self._prep = Preprocessor(
            scaler_path=self.scaler_path,
            meta_path=self.meta_path,
        )
        if os.path.exists(self.scaler_path):
            self._prep.load(self.scaler_path)

        # Load metadata
        if os.path.exists(self.meta_path):
            with open(self.meta_path) as f:
                self._meta = json.load(f)
            # Sync feature cols from saved metadata
            if 'feature_cols' in self._meta:
                self._prep.feature_cols = self._meta['feature_cols']

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model_version(self) -> str:
        return self._meta.get('best_model', 'unknown')

    # ── Single prediction (dict input) ────────────────
    def predict_one(self, sensor_dict: dict) -> Dict[str, Any]:
        """
        Predict RUL for a single engine snapshot.

        Parameters
        ----------
        sensor_dict : dict with keys unit_number, time_in_cycles,
                      op_setting_1/2/3, sensor_1 … sensor_21

        Returns
        -------
        {
            'unit_number':    int,
            'time_in_cycles': int,
            'predicted_rul':  float,
            'model_version':  str,
            **classify_health(predicted_rul),
        }
        """
        if self._model is not None:
            X   = self._prep.transform_single(sensor_dict)
            rul = float(np.clip(
                self._model.predict(X)[0], 0, MAX_RUL
            ))
        else:
            rul = self._fallback(sensor_dict)

        result = {
            'unit_number':    sensor_dict.get('unit_number', -1),
            'time_in_cycles': sensor_dict.get('time_in_cycles', -1),
            'predicted_rul':  round(rul, 1),
            'model_version':  self.model_version,
        }
        result.update(classify_health(rul))
        return result

    # ── Batch prediction (list of dicts) ──────────────
    def predict_batch(
        self,
        sensor_list: List[dict],
    ) -> List[Dict[str, Any]]:
        """
        Predict RUL for a list of engine snapshots.
        Processes all in one model call for efficiency.

        Parameters
        ----------
        sensor_list : list of sensor dicts (same as predict_one)

        Returns
        -------
        List of result dicts, one per input.
        """
        if self._model is not None:
            X    = np.vstack([
                self._prep.transform_single(s)
                for s in sensor_list
            ])
            ruls = np.clip(
                self._model.predict(X), 0, MAX_RUL
            ).tolist()
        else:
            ruls = [self._fallback(s) for s in sensor_list]

        results = []
        for sensor_dict, rul in zip(sensor_list, ruls):
            r = {
                'unit_number':    sensor_dict.get('unit_number', -1),
                'time_in_cycles': sensor_dict.get('time_in_cycles', -1),
                'predicted_rul':  round(float(rul), 1),
                'model_version':  self.model_version,
            }
            r.update(classify_health(rul))
            results.append(r)

        return results

    # ── DataFrame prediction ───────────────────────────
    def predict_dataframe(
        self,
        df:          pd.DataFrame,
        true_rul_col: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Run inference on a preprocessed DataFrame.
        Optionally computes error metrics if true RUL is provided.

        Parameters
        ----------
        df           : preprocessed DataFrame (features already scaled)
        true_rul_col : column name of true RUL (for metric computation)

        Returns
        -------
        DataFrame with added columns:
            predicted_rul, status, health_pct, alert_message
        """
        feat_cols = self._prep.feature_cols
        X         = df[feat_cols].values

        if self._model is not None:
            preds = np.clip(
                self._model.predict(X), 0, MAX_RUL
            )
        else:
            preds = np.array([
                self._fallback(row.to_dict())
                for _, row in df.iterrows()
            ])

        out = df.copy()
        out['predicted_rul'] = preds.round(1)
        health_info = [classify_health(p) for p in preds]
        out['status']        = [h['status']        for h in health_info]
        out['health_pct']    = [h['health_pct']     for h in health_info]
        out['alert_message'] = [h['alert_message']  for h in health_info]

        if true_rul_col and true_rul_col in df.columns:
            y_true = df[true_rul_col].values
            out['error']     = (preds - y_true).round(2)
            out['abs_error'] = np.abs(preds - y_true).round(2)
            logger.info(
                f'Metrics on DataFrame — '
                f'RMSE={rmse(y_true, preds):.3f}  '
                f'NASA={nasa_score(y_true, preds):.0f}'
            )

        return out

    def get_fleet_summary(
        self,
        results: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Aggregate a list of predict_batch results into fleet KPIs.

        Returns
        -------
        {
            'total': int,
            'critical': int,
            'warning': int,
            'healthy': int,
            'avg_rul': float,
            'min_rul': float,
            'critical_units': list[int],
        }
        """
        statuses = [r['status']        for r in results]
        ruls     = [r['predicted_rul'] for r in results]
        return {
            'total':          len(results),
            'critical':       statuses.count('CRITICAL'),
            'warning':        statuses.count('WARNING'),
            'healthy':        statuses.count('HEALTHY'),
            'avg_rul':        round(float(np.mean(ruls)), 1),
            'min_rul':        round(float(np.min(ruls)),  1),
            'critical_units': [
                r['unit_number']
                for r in results
                if r['status'] == 'CRITICAL'
            ],
        }

    # ── Fallback heuristic (no model file) ────────────
    @staticmethod
    def _fallback(sensor_dict: dict) -> float:
        """
        Rule-based RUL estimate when no model is loaded.
        Uses sensor_2 deviation from healthy baseline.
        Only for demo / smoke testing.
        """
        degradation = max(0.0, (sensor_dict.get('sensor_2', 549) - 540) / 60)
        return round(float(MAX_RUL * (1 - min(degradation, 1))), 1)