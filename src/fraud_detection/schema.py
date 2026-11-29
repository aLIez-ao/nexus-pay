"""Contrato de datos explícito y versionado (entrada de la API y del modelo).

Si se cambia de dataset, este archivo se actualiza junto con `configs/default.yaml`
y se incrementa SCHEMA_VERSION; los artefactos con otra versión se rechazan al cargar.
"""
from __future__ import annotations

from typing import Annotated, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, create_model

SCHEMA_VERSION = "2"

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

# Cota amplia para entradas sin un rango de negocio propio: evita desbordar float32 en el modelo.
MAX_ABS_VALUE = 1e12


class Transaction(BaseModel):
    """Una transacción a evaluar. No se aceptan campos desconocidos."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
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

    amount: float = Field(gt=0, le=10_000_000, allow_inf_nan=False, description="Monto de la transacción")
    elapsed_seconds: float = Field(
        ge=0,
        le=MAX_ABS_VALUE,
        allow_inf_nan=False,
        description="Segundos desde la transacción previa de la misma tarjeta",
    )
    n_tx_24h: int = Field(ge=0, le=10_000, description="Transacciones de la tarjeta en las últimas 24 h")
    avg_amount_30d: float = Field(
        gt=0, le=10_000_000, allow_inf_nan=False, description="Monto promedio de la tarjeta en 30 días"
    )
    distance_from_home_km: float = Field(
        ge=0, le=20_100, allow_inf_nan=False, description="Distancia al domicilio registrado"
    )
    hour_of_day: int = Field(ge=0, le=23, description="Hora local de la transacción")
    terminal_type: TerminalType
    country: Country


def build_request_model(feature_spec: dict, with_id: bool = False) -> type[BaseModel]:
    """Build the API request schema from the feature contract stored in an artifact.

    Con `with_id`, acepta un `transaction_id` opcional para confirmar después el fraude con /feedback.
    """
    numeric = list(feature_spec.get("numeric", []))
    categorical = list(feature_spec.get("categorical", []))
    columns = list(feature_spec.get("columns", []))
    expected = numeric + categorical
    if not expected or columns != expected or len(expected) != len(set(expected)):
        raise ValueError("El manifiesto contiene un esquema de características inválido")
    if columns == list(FEATURE_COLUMNS) and not with_id:
        return Transaction

    # log1p no está definido para x <= -1; validate_frame exige lo mismo (>= 0) al entrenar.
    non_negative = set(feature_spec.get("log_transform", []))
    fields = {}
    for name in numeric:
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError(f"Nombre de característica no válido para la API: {name!r}")
        fields[name] = (
            float | None,
            Field(
                ...,
                ge=0 if name in non_negative else -MAX_ABS_VALUE,
                le=MAX_ABS_VALUE,
                allow_inf_nan=False,
                description="Valor numérico; null se imputa",
            ),
        )
    for name in categorical:
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError(f"Nombre de característica no válido para la API: {name!r}")
        fields[name] = (str | None, Field(..., description="Categoría; null se imputa"))
    if with_id:
        if "transaction_id" in fields:
            raise ValueError("transaction_id está reservado para el historial")
        fields["transaction_id"] = (
            int | Annotated[str, StringConstraints(min_length=1, max_length=64)] | None,
            Field(None, description="Identificador para confirmar el fraude después; si falta, se genera"),
        )
    return create_model(
        "TransactionRequest",
        __config__=ConfigDict(extra="forbid", strict=True),
        **fields,
    )


class PredictionResponse(BaseModel):
    fraud_probability: float = Field(ge=0, le=1, description="Puntaje de riesgo estimado; no es una certeza")
    decision: Literal["legitimate", "review"]
    model_version: str
    out_of_range: list[str] = Field(
        default_factory=list, description="Campos fuera de lo visto al entrenar; si hay alguno, la decisión es review"
    )
    transaction_id: str | None = Field(None, description="Identificador para /feedback (sólo con historial)")


class Feedback(BaseModel):
    """Confirmación posterior del banco: fraude (contracargo) o legítima."""

    model_config = ConfigDict(extra="forbid", strict=True)

    transaction_id: int | Annotated[str, StringConstraints(min_length=1, max_length=64)]
    is_fraud: bool
