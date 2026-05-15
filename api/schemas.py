"""
schemas.py — Pydantic v2 request / response models
Matches CMAPSS FD004 feature structure exactly.

All 21 sensors + 3 operational settings are validated
on every incoming request before the model ever sees them.
"""

from __future__ import annotations
from pydantic   import BaseModel, Field, field_validator, model_validator
from typing     import Optional, List
from enum       import Enum


# ══════════════════════════════════════════════════════
# ENUMS
# ══════════════════════════════════════════════════════

class HealthStatus(str, Enum):
    HEALTHY  = "HEALTHY"
    WARNING  = "WARNING"
    CRITICAL = "CRITICAL"


# ══════════════════════════════════════════════════════
# REQUEST SCHEMAS
# ══════════════════════════════════════════════════════

class SensorReading(BaseModel):
    """
    One cycle snapshot for a single engine unit.
    All 21 sensors + 3 operational settings + metadata.

    Sensor descriptions follow the NASA CMAPSS physical mapping:
    https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/
    """

    # ── Metadata ──────────────────────────────────────
    unit_number:    int   = Field(
        ..., ge=1,
        description="Engine unit identifier (≥ 1)",
        examples=[1]
    )
    time_in_cycles: int   = Field(
        ..., ge=1,
        description="Number of operational cycles so far",
        examples=[150]
    )

    # ── Operational settings ──────────────────────────
    op_setting_1: float = Field(
        ...,
        description="Altitude / flight condition",
        examples=[42.0049]
    )
    op_setting_2: float = Field(
        ...,
        description="Throttle resolver angle",
        examples=[0.84]
    )
    op_setting_3: float = Field(
        ...,
        description="Flight regime (one of 60 / 100)",
        examples=[100.0]
    )

    # ── Sensor readings ───────────────────────────────
    sensor_1:  float = Field(..., description="Total temperature — fan inlet (°R)",          examples=[518.67])
    sensor_2:  float = Field(..., description="Total temperature — LPC outlet (°R)",         examples=[549.68])
    sensor_3:  float = Field(..., description="Total temperature — HPC outlet (°R)",         examples=[1408.75])
    sensor_4:  float = Field(..., description="Total temperature — LPT outlet (°R)",         examples=[1112.93])
    sensor_5:  float = Field(..., description="Pressure — fan inlet (psia)",                 examples=[5.48])
    sensor_6:  float = Field(..., description="Total pressure — fan inlet (psia)",           examples=[21.61])
    sensor_7:  float = Field(..., description="Total pressure — bypass duct (psia)",         examples=[137.36])
    sensor_8:  float = Field(..., description="Total pressure — HPC outlet (psia)",          examples=[2211.35])
    sensor_9:  float = Field(..., description="Physical fan speed (rpm)",                    examples=[8374.49])
    sensor_10: float = Field(..., description="Physical core speed (rpm)",                   examples=[1.30])
    sensor_11: float = Field(..., description="Engine pressure ratio",                       examples=[41.69])
    sensor_12: float = Field(..., description="Static pressure — HPC outlet (psia)",         examples=[129.78])
    sensor_13: float = Field(..., description="Fuel flow ratio corrected (pps/psi)",         examples=[2387.72])
    sensor_14: float = Field(..., description="Corrected fan speed (rpm)",                   examples=[8048.56])
    sensor_15: float = Field(..., description="Corrected core speed (rpm)",                  examples=[9.3461])
    sensor_16: float = Field(..., description="Bypass ratio",                                examples=[0.02])
    sensor_17: float = Field(..., description="Bleed enthalpy",                              examples=[334.00])
    sensor_18: float = Field(..., description="Required fan speed",                          examples=[2223.00])
    sensor_19: float = Field(..., description="Required fan conversion speed",               examples=[100.00])
    sensor_20: float = Field(..., description="High-pressure turbines cool air flow",        examples=[14.73])
    sensor_21: float = Field(..., description="Low-pressure turbines cool air flow",         examples=[8.8071])

    # ── Validators ────────────────────────────────────
    @field_validator('op_setting_3')
    @classmethod
    def validate_op_setting_3(cls, v: float) -> float:
        """FD004 uses only 60 or 100 as flight regime values."""
        if v not in (60.0, 100.0):
            raise ValueError(
                f'op_setting_3 must be 60.0 or 100.0, got {v}'
            )
        return v

    @field_validator(
        'sensor_1',  'sensor_2',  'sensor_3',  'sensor_4',
        'sensor_5',  'sensor_6',  'sensor_7',  'sensor_8',
        'sensor_9',  'sensor_10', 'sensor_11', 'sensor_12',
        'sensor_13', 'sensor_14', 'sensor_15', 'sensor_16',
        'sensor_17', 'sensor_18', 'sensor_19', 'sensor_20',
        'sensor_21',
    )
    @classmethod
    def validate_sensor_finite(cls, v: float) -> float:
        """Reject NaN / Inf — sensors must be real finite numbers."""
        import math
        if not math.isfinite(v):
            raise ValueError(
                f'Sensor value must be a finite number, got {v}'
            )
        return v

    def to_dict(self) -> dict:
        """Return a plain dict for passing into the preprocessor."""
        return self.model_dump()

    model_config = {
        "json_schema_extra": {
            "example": {
                "unit_number":    1,
                "time_in_cycles": 150,
                "op_setting_1":   42.0049,
                "op_setting_2":   0.84,
                "op_setting_3":   100.0,
                "sensor_1":  518.67,  "sensor_2":  549.68,
                "sensor_3":  1408.75, "sensor_4":  1112.93,
                "sensor_5":  5.48,    "sensor_6":  21.61,
                "sensor_7":  137.36,  "sensor_8":  2211.35,
                "sensor_9":  8374.49, "sensor_10": 1.30,
                "sensor_11": 41.69,   "sensor_12": 129.78,
                "sensor_13": 2387.72, "sensor_14": 8048.56,
                "sensor_15": 9.3461,  "sensor_16": 0.02,
                "sensor_17": 334.00,  "sensor_18": 2223.00,
                "sensor_19": 100.00,  "sensor_20": 14.73,
                "sensor_21": 8.8071,
            }
        }
    }


class BatchSensorReading(BaseModel):
    """Up to 500 engine snapshots in a single request."""

    readings: List[SensorReading] = Field(
        ...,
        min_length=1,
        max_length=500,
        description="List of sensor readings (1 – 500 per request)",
    )

    @model_validator(mode='after')
    def check_unique_units(self) -> 'BatchSensorReading':
        """
        Warn (don't reject) if the same unit_number appears
        multiple times — caller may be sending multiple cycles
        for the same engine intentionally.
        """
        units = [r.unit_number for r in self.readings]
        if len(units) != len(set(units)):
            import warnings
            warnings.warn(
                'Batch contains duplicate unit_number values. '
                'Each reading is predicted independently.',
                stacklevel=2,
            )
        return self


# ══════════════════════════════════════════════════════
# RESPONSE SCHEMAS
# ══════════════════════════════════════════════════════

class PredictionResponse(BaseModel):
    """RUL prediction result for a single engine."""

    unit_number:    int
    time_in_cycles: int

    predicted_rul:  float = Field(
        ...,
        description="Remaining useful life in cycles (0 – 125)"
    )
    health_status:  HealthStatus = Field(
        ...,
        description="HEALTHY > 60 · WARNING 30–60 · CRITICAL ≤ 30"
    )
    health_pct:     float = Field(
        ..., ge=0, le=100,
        description="Health index as percentage (0 = failed, 100 = new)"
    )
    alert_message:  Optional[str] = Field(
        None,
        description="Human-readable alert string (None if HEALTHY)"
    )
    model_version:  str = Field(
        ...,
        description="Name of the model that produced this prediction"
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "unit_number":    1,
                "time_in_cycles": 150,
                "predicted_rul":  87.4,
                "health_status":  "HEALTHY",
                "health_pct":     69.9,
                "alert_message":  None,
                "model_version":  "XGBoost",
            }
        }
    }


class BatchPredictionResponse(BaseModel):
    """Predictions for all engines in a batch request."""

    predictions:    List[PredictionResponse]
    total:          int = Field(..., description="Total engines in batch")
    critical_count: int = Field(..., description="Engines with RUL ≤ 30")
    warning_count:  int = Field(..., description="Engines with RUL 31–60")
    healthy_count:  int = Field(..., description="Engines with RUL > 60")
    avg_rul:        float = Field(..., description="Fleet average predicted RUL")
    min_rul:        float = Field(..., description="Lowest predicted RUL in fleet")

    model_config = {
        "json_schema_extra": {
            "example": {
                "predictions":    [],
                "total":          3,
                "critical_count": 1,
                "warning_count":  1,
                "healthy_count":  1,
                "avg_rul":        58.2,
                "min_rul":        18.5,
            }
        }
    }


class HealthCheckResponse(BaseModel):
    """Service and model health status."""

    status:         str   = Field(..., description="'ok' or 'degraded'")
    model_loaded:   bool  = Field(..., description="True if model .pkl is loaded")
    model_version:  str   = Field(..., description="Best model name from training")
    uptime_seconds: float = Field(..., description="Seconds since service start")
    n_features:     int   = Field(
        0,
        description="Number of input features the model expects"
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "status":         "ok",
                "model_loaded":   True,
                "model_version":  "XGBoost",
                "uptime_seconds": 142.7,
                "n_features":     45,
            }
        }
    }


class ErrorResponse(BaseModel):
    """Standard error envelope returned on 4xx / 5xx."""

    detail:    str
    path:      Optional[str] = None
    timestamp: Optional[str] = None

    model_config = {
        "json_schema_extra": {
            "example": {
                "detail":    "sensor_1: value must be a finite number",
                "path":      "/predict",
                "timestamp": "2025-05-11T10:32:00Z",
            }
        }
    }