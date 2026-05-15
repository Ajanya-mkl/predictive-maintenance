"""
utils.py — Shared helper functions

Covers:
  - Evaluation metrics (RMSE, MAE, NASA Score)
  - Engine-level train/val split
  - Pretty-print helpers
  - Model comparison table
"""

import logging
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Any

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════
# EVALUATION METRICS
# ══════════════════════════════════════════════════════

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((np.array(y_pred) - np.array(y_true)) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(np.array(y_pred) - np.array(y_true))))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """R² coefficient of determination."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    ss_res = np.sum((y_pred - y_true) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0


def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    NASA CMAPSS asymmetric scoring function.

    Penalises late predictions (over-estimating RUL) much harder
    than early predictions, because predicting more life remaining
    than actually exists is operationally dangerous.

    Score contribution per engine:
      error < 0  (early pred) → exp(-error / 13) - 1
      error ≥ 0  (late  pred) → exp( error / 10) - 1

    Lower total score is better.
    """
    errors = np.array(y_pred) - np.array(y_true)
    scores = np.where(
        errors < 0,
        np.exp(-errors / 13) - 1,
        np.exp( errors / 10) - 1,
    )
    return float(np.sum(scores))


def score_within_n_cycles(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n: int = 20,
) -> float:
    """
    Fraction of predictions within ±n cycles of the true RUL.
    E.g. score_within_n_cycles(y, p, 20) → 0.87 means
    87% of predictions are within 20 cycles.
    """
    return float(np.mean(np.abs(np.array(y_pred) - np.array(y_true)) <= n))


def all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """
    Compute all metrics in one call.

    Returns
    -------
    {
        'rmse': float,
        'mae':  float,
        'r2':   float,
        'nasa': float,
        'within_20_pct': float,
        'within_30_pct': float,
    }
    """
    return {
        'rmse':          round(rmse(y_true, y_pred), 4),
        'mae':           round(mae(y_true,  y_pred), 4),
        'r2':            round(r2(y_true,   y_pred), 4),
        'nasa':          round(nasa_score(y_true, y_pred), 1),
        'within_20_pct': round(score_within_n_cycles(y_true, y_pred, 20) * 100, 1),
        'within_30_pct': round(score_within_n_cycles(y_true, y_pred, 30) * 100, 1),
    }


# ══════════════════════════════════════════════════════
# TRAIN / VALIDATION SPLIT
# ══════════════════════════════════════════════════════

def engine_level_split(
    df:           pd.DataFrame,
    feature_cols: List[str],
    target_col:   str,
    val_frac:     float = 0.2,
    random_state: int   = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split by ENGINE unit, not by row.

    Why engine-level?
    -----------------
    Row-level splits leak temporal information — early cycles of
    an engine end up in train while later cycles (from the same
    engine) end up in validation. This inflates val performance
    because the model has seen the engine's early health state.

    Engine-level split keeps all cycles of each engine
    in exactly one of {train, val}.

    Parameters
    ----------
    df           : preprocessed DataFrame (already scaled)
    feature_cols : list of feature column names
    target_col   : name of RUL column
    val_frac     : fraction of engines for validation (default 0.2)
    random_state : reproducibility seed

    Returns
    -------
    X_tr, y_tr, X_val, y_val  (numpy arrays)
    """
    units     = df['unit_number'].unique()
    rng       = np.random.default_rng(random_state)
    val_units = rng.choice(
        units,
        size=max(1, int(val_frac * len(units))),
        replace=False,
    )

    train_mask = ~df['unit_number'].isin(val_units)
    val_mask   =  df['unit_number'].isin(val_units)

    X_tr  = df.loc[train_mask, feature_cols].values
    y_tr  = df.loc[train_mask, target_col].values
    X_val = df.loc[val_mask,   feature_cols].values
    y_val = df.loc[val_mask,   target_col].values

    logger.info(
        f'Engine-level split — '
        f'train: {train_mask.sum():,} rows ({len(units)-len(val_units)} engines)  '
        f'val: {val_mask.sum():,} rows ({len(val_units)} engines)'
    )
    return X_tr, y_tr, X_val, y_val


# ══════════════════════════════════════════════════════
# DISPLAY HELPERS
# ══════════════════════════════════════════════════════

def print_metrics(
    name:   str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """Print a formatted metrics row and return the metrics dict."""
    m = all_metrics(y_true, y_pred)
    print(
        f'{name:25s}  '
        f'RMSE={m["rmse"]:.3f}  '
        f'MAE={m["mae"]:.3f}  '
        f'R²={m["r2"]:.4f}  '
        f'NASA={m["nasa"]:.0f}  '
        f'±20cyc={m["within_20_pct"]:.1f}%'
    )
    return m


def evaluate_all_models(
    results: Dict[str, Dict],
    y_true:  np.ndarray,
) -> None:
    """
    Print a comparison table for all trained models.

    Parameters
    ----------
    results : dict of {model_name: {'preds': array, ...}}
    y_true  : ground truth RUL array
    """
    print('\n' + '─' * 72)
    print(f'{"Model":25s}  {"RMSE":>7}  {"MAE":>7}  '
          f'{"R²":>7}  {"NASA":>9}  {"±20cyc":>7}')
    print('─' * 72)
    for name, res in results.items():
        m = all_metrics(y_true, res['preds'])
        marker = ' ◄ best' if name == min(
            results, key=lambda k: all_metrics(y_true, results[k]['preds'])['rmse']
        ) else ''
        print(
            f'{name:25s}  '
            f'{m["rmse"]:7.3f}  '
            f'{m["mae"]:7.3f}  '
            f'{m["r2"]:7.4f}  '
            f'{m["nasa"]:9.0f}  '
            f'{m["within_20_pct"]:6.1f}%'
            f'{marker}'
        )
    print('─' * 72 + '\n')


def zone_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    crit:   int = 30,
    warn:   int = 60,
) -> Dict[str, float]:
    """
    Compute per-zone classification accuracy.

    Zones: CRITICAL (≤crit), WARNING (crit < x ≤ warn), HEALTHY (>warn)

    Returns
    -------
    {
        'critical_recall': float,
        'warning_recall':  float,
        'healthy_recall':  float,
        'overall_acc':     float,
    }
    """
    def zone(r):
        if r <= crit:   return 0   # CRITICAL
        elif r <= warn: return 1   # WARNING
        else:           return 2   # HEALTHY

    true_z = np.array([zone(r) for r in y_true])
    pred_z = np.array([zone(r) for r in y_pred])
    correct = (true_z == pred_z)

    results = {'overall_acc': round(float(correct.mean()) * 100, 1)}
    for idx, label in [(0, 'critical'), (1, 'warning'), (2, 'healthy')]:
        mask = (true_z == idx)
        if mask.sum() > 0:
            recall = float(correct[mask].mean()) * 100
        else:
            recall = 0.0
        results[f'{label}_recall'] = round(recall, 1)

    return results


def format_rul_report(
    unit_id:   int,
    cycles:    int,
    pred_rul:  float,
    true_rul:  float = None,
    threshold: int   = 30,
) -> str:
    """
    Return a one-line human-readable RUL report string.

    Example output:
        Unit 042 | Cycles: 189 | Pred RUL: 23.4 | CRITICAL ⚠
    """
    status = (
        'CRITICAL ⚠' if pred_rul <= threshold else
        'WARNING  !'  if pred_rul <= 60 else
        'HEALTHY  ✓'
    )
    base = (
        f'Unit {unit_id:03d} | '
        f'Cycles: {cycles:>4} | '
        f'Pred RUL: {pred_rul:>6.1f} | '
        f'{status}'
    )
    if true_rul is not None:
        error = pred_rul - true_rul
        base += f' | True RUL: {true_rul:>6.1f} | Error: {error:+.1f}'
    return base