"""API REST de inferencia (FastAPI). El artefacto se carga una sola vez al iniciar."""
from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from . import __version__
from .artifacts import load_artifact
from .schema import PredictionResponse, Transaction, build_request_model

logger = logging.getLogger("nexus_pay.api")

DEFAULT_ARTIFACT_DIR = "artifacts/latest"


def create_app(artifact_dir: str | Path | None = None) -> FastAPI:
    path = Path(artifact_dir or os.environ.get("NEXUSPAY_ARTIFACT_DIR", DEFAULT_ARTIFACT_DIR))
    request_model = Transaction
    try:
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        request_model = build_request_model(manifest.get("features", {}))
    except Exception:  # noqa: BLE001 - /health y /predict reportan servicio no disponible
        pass

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = None
        try:
            app.state.predictor = load_artifact(path)
            logger.info("Artefacto cargado (versión %s)", app.state.predictor.version)
        except Exception as exc:  # noqa: BLE001 - se informa por /health sin filtrar detalles
            logger.error("No se pudo cargar el artefacto: %s", type(exc).__name__)
        yield

    app = FastAPI(
        title="Nexus Pay: detección de fraude",
        version=__version__,
        description="Prototipo académico. No autoriza ni rechaza pagos reales.",
        lifespan=lifespan,
    )

    @app.exception_handler(RequestValidationError)
    async def validation_handler(_: Request, exc: RequestValidationError):
        # Mensajes legibles; no se devuelve el valor recibido.
        detail = [
            {"field": ".".join(str(p) for p in e["loc"] if p != "body") or "body", "message": e["msg"]}
            for e in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": detail})

    @app.exception_handler(Exception)
    async def unhandled_handler(_: Request, exc: Exception):
        logger.error("Error no controlado: %s", type(exc).__name__)  # sin payload ni traza al cliente
        return JSONResponse(status_code=500, content={"detail": "Error interno del servidor"})

    @app.get("/health")
    def health(request: Request):
        predictor = request.app.state.predictor
        if predictor is None:
            return JSONResponse(status_code=503, content={"status": "unavailable"})
        return {"status": "ok", "model_version": predictor.version}

    @app.post(
        "/predict",
        response_model=PredictionResponse,
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {"application/json": {"schema": request_model.model_json_schema()}},
            }
        },
    )
    async def predict(request: Request):
        predictor = request.app.state.predictor
        if predictor is None:
            return JSONResponse(status_code=503, content={"detail": "Modelo no disponible"})
        try:
            payload = await request.json()
        except ValueError:
            return JSONResponse(
                status_code=422,
                content={"detail": [{"field": "body", "message": "JSON inválido"}]},
            )
        try:
            tx = request_model.model_validate(payload)
        except ValidationError as exc:
            detail = [
                {
                    "field": ".".join(str(part) for part in error["loc"]) or "body",
                    "message": error["msg"],
                }
                for error in exc.errors()
            ]
            return JSONResponse(status_code=422, content={"detail": detail})
        df = pd.DataFrame([tx.model_dump()])
        probability = float(predictor.predict_proba(df)[0])
        return PredictionResponse(
            fraud_probability=probability,
            decision=predictor.decide(probability),
            model_version=predictor.version,
        )

    return app
