"""
preprocess.py — Data cleaning & feature engineering pipeline
Handles both training (fit+transform) and inference (transform only).

Usage:
    from src.preprocess import Preprocessor
    
    prep  = Preprocessor()
    X_tr  = prep.fit_transform(train_df, fit=True)
    X_te  = prep.fit_transform(test_df,  fit=False)
    prep.save('../models/scaler.pkl')
"""

import os
import json
import logging
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler
from typing import List, Tuple, Optional

logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────
MAX_RUL          = 125          # piecewise-linear RUL clip
NEAR_ZERO_THRESH = 1.0          # variance threshold for sensor drop
WINDOW_SIZES     = [5, 10]      # rolling mean window sizes

# Sensors dropped due to near-zero variance in FD004
DROP_SENSORS = [
    'sensor_1', 'sensor_5',  'sensor_6',
    'sensor_10','sensor_16', 'sensor_18', 'sensor_19',
]

# Sensors kept after dropping
KEEP_SENSORS = [
    'sensor_2',  'sensor_3',  'sensor_4',  'sensor_7',
    'sensor_8',  'sensor_9',  'sensor_11', 'sensor_12',
    'sensor_13', 'sensor_14', 'sensor_15', 'sensor_17',
    'sensor_20', 'sensor_21',
]

OP_COLS = ['op_setting_1', 'op_setting_2', 'op_setting_3']


class Preprocessor:
    """
    Full preprocessing pipeline for CMAPSS FD004.

    Steps
    -----
    1. Sort by unit → cycle
    2. Drop near-zero variance sensors
    3. Clip RUL at MAX_RUL  (training only)
    4. Add rolling window features (per engine, no leakage)
    5. MinMax scale all features
    """

    def __init__(
        self,
        drop_sensors: List[str]  = DROP_SENSORS,
        keep_sensors: List[str]  = KEEP_SENSORS,
        window_sizes: List[int]  = WINDOW_SIZES,
        max_rul:      int        = MAX_RUL,
        scaler_path:  str        = '../models/scaler.pkl',
        meta_path:    str        = '../models/feature_meta.json',
    ):
        self.drop_sensors = drop_sensors
        self.keep_sensors = keep_sensors
        self.window_sizes = window_sizes
        self.max_rul      = max_rul
        self.scaler_path  = scaler_path
        self.meta_path    = meta_path
        self.scaler       = MinMaxScaler()
        self._fitted      = False

        # Build full feature list
        roll_cols          = self._roll_col_names()
        self.feature_cols  = OP_COLS + keep_sensors + roll_cols
        self.target_col    = 'RUL'

    # ── Public ───────────────────────────────────────────
    def fit_transform(
        self,
        df:  pd.DataFrame,
        fit: bool = True,
    ) -> pd.DataFrame:
        """
        Preprocess a DataFrame.

        Parameters
        ----------
        df  : raw DataFrame (must contain unit_number,
              time_in_cycles, sensors, op_settings, RUL)
        fit : True  → fit scaler on this data (training)
              False → use already-fitted scaler (inference/test)

        Returns
        -------
        Preprocessed DataFrame with FEATURE_COLS + RUL.
        """
        df = df.copy()

        # 1. Sort
        df = df.sort_values(
            ['unit_number', 'time_in_cycles']
        ).reset_index(drop=True)
        logger.info(f'Sorted data: {df.shape}')

        # 2. Drop low-variance sensors
        cols_to_drop = [c for c in self.drop_sensors if c in df.columns]
        df = df.drop(columns=cols_to_drop)
        logger.info(f'Dropped {len(cols_to_drop)} sensors')

        # 3. Clip RUL (training only)
        if self.target_col in df.columns:
            df[self.target_col] = df[self.target_col].clip(
                upper=self.max_rul
            )
            logger.info(f'RUL clipped at {self.max_rul}')

        # 4. Rolling features
        df = self._add_rolling_features(df)
        logger.info(f'Added rolling features: {self._roll_col_names()}')

        # 5. Scale
        if fit:
            df[self.feature_cols] = self.scaler.fit_transform(
                df[self.feature_cols]
            )
            self._fitted = True
            logger.info('Scaler fitted and applied')
        else:
            if not self._fitted:
                raise RuntimeError(
                    'Scaler not fitted. Call fit_transform(fit=True) first '
                    'or load a saved scaler with load().'
                )
            df[self.feature_cols] = self.scaler.transform(
                df[self.feature_cols]
            )
            logger.info('Scaler applied (transform only)')

        return df

    def transform_single(
        self,
        sensor_dict: dict,
    ) -> np.ndarray:
        """
        Transform a single inference-time sensor reading (dict → array).
        No rolling features (single snapshot); used by FastAPI.

        Parameters
        ----------
        sensor_dict : dict with keys matching FEATURE_COLS raw sensors

        Returns
        -------
        Scaled numpy array of shape (1, n_base_features)
        """
        if not self._fitted:
            raise RuntimeError('Scaler not fitted. Call load() first.')

        # Base features only (no rolling for single snapshot)
        base_cols = OP_COLS + self.keep_sensors
        row = {col: sensor_dict.get(col, 0.0) for col in base_cols}
        X   = pd.DataFrame([row], columns=base_cols)

        # Use only the base-feature portion of the scaler
        # (rolling features default to 0 for single-point inference)
        roll_cols = self._roll_col_names()
        roll_zeros = pd.DataFrame(
            np.zeros((1, len(roll_cols))), columns=roll_cols
        )
        X_full = pd.concat([X, roll_zeros], axis=1)[self.feature_cols]
        return self.scaler.transform(X_full)

    def get_last_per_unit(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Return the last (most recent) row per engine unit.
        Used for test-set evaluation and batch inference.
        """
        return (
            df.sort_values('time_in_cycles')
              .groupby('unit_number')
              .last()
              .reset_index()
        )

    def save(self, path: Optional[str] = None) -> None:
        """Persist scaler + feature metadata."""
        scaler_path = path or self.scaler_path
        os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
        joblib.dump(self.scaler, scaler_path)
        logger.info(f'Scaler saved → {scaler_path}')

        meta = {
            'feature_cols': self.feature_cols,
            'target_col':   self.target_col,
            'max_rul':      self.max_rul,
            'drop_sensors': self.drop_sensors,
            'keep_sensors': self.keep_sensors,
            'window_sizes': self.window_sizes,
            'n_features':   len(self.feature_cols),
        }
        with open(self.meta_path, 'w') as f:
            json.dump(meta, f, indent=2)
        logger.info(f'Metadata saved → {self.meta_path}')

    def load(self, path: Optional[str] = None) -> None:
        """Load a previously saved scaler."""
        scaler_path = path or self.scaler_path
        self.scaler  = joblib.load(scaler_path)
        self._fitted = True
        logger.info(f'Scaler loaded from {scaler_path}')

    # ── Private ───────────────────────────────────────────
    def _add_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add rolling mean features per sensor per engine.
        Grouped by unit_number so cycles never bleed across engines.
        min_periods=1 handles the first few cycles of each engine.
        """
        for w in self.window_sizes:
            for s in self.keep_sensors:
                if s in df.columns:
                    df[f'{s}_roll{w}'] = (
                        df.groupby('unit_number')[s]
                          .transform(
                              lambda x, w=w: x.rolling(
                                  w, min_periods=1
                              ).mean()
                          )
                    )
        return df

    def _roll_col_names(self) -> List[str]:
        """Return ordered list of rolling feature column names."""
        return [
            f'{s}_roll{w}'
            for w in self.window_sizes
            for s in self.keep_sensors
        ]