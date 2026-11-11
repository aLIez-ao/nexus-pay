"""Contrato de datos explícito y versionado (entrada de la API y del modelo).

Si se cambia de dataset, este archivo se actualiza junto con `configs/default.yaml`
y se incrementa SCHEMA_VERSION; los artefactos con otra versión se rechazan al cargar.
"""
from __future__ import annotations

from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "1"

TerminalType = Literal["pos", "atm", "online", "contactless"]
Country = Literal["MX", "US", "OTHER"]

TERMINAL_TYPES = get_args(TerminalType)
COUNTRIES = get_args(Country)

NUMERIC_FEATURES = (
    "amount",
    "elapsed_seconds",
    "n_tx_24h",
    "avg_amount_30d",
    "distance_from_home_km",
    "hour_of_day",
)
CATEGORICAL_FEATURES = ("terminal_type", "country")
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


class Transaction(BaseModel):
    """Una transacción a evaluar. No se aceptan campos desconocidos."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "amount": 1250.50,
                "elapsed_seconds": 42.0,
                "n_tx_24h": 6,
                "avg_amount_30d": 310.0,
                "distance_from_home_km": 820.0,
                "hour_of_day": 3,
                "terminal_type": "online",
                "country": "OTHER",
            }
        },
    )

    amount: float = Field(gt=0, le=10_000_000, description="Monto de la transacción")
    elapsed_seconds: float = Field(ge=0, description="Segundos desde la transacción previa de la misma tarjeta")
    n_tx_24h: int = Field(ge=0, le=10_000, description="Transacciones de la tarjeta en las últimas 24 h")
    avg_amount_30d: float = Field(gt=0, le=10_000_000, description="Monto promedio de la tarjeta en 30 días")
    distance_from_home_km: float = Field(ge=0, le=20_100, description="Distancia al domicilio registrado")
    hour_of_day: int = Field(ge=0, le=23, description="Hora local de la transacción")
    terminal_type: TerminalType
    country: Country


class PredictionResponse(BaseModel):
    fraud_probability: float = Field(ge=0, le=1, description="Puntaje de riesgo estimado; no es una certeza")
    decision: Literal["legitimate", "review"]
    model_version: str
