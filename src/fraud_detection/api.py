"""API REST de inferencia (FastAPI). El artefacto se carga una sola vez al iniciar."""
from __future__ import annotations

import hmac
import json
import logging
import os
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from . import __version__
from .artifacts import load_artifact
from .history import HistoryStore
from .schema import Feedback, PredictionResponse, Transaction, build_request_model

logger = logging.getLogger("nexus_pay.api")

DEFAULT_ARTIFACT_DIR = "artifacts/latest"
MAX_BODY_BYTES = 256 * 1024


class BodyTooLarge(Exception):
    pass


async def _read_body(request: Request) -> bytes:
    """Lee el cuerpo sin acumular más de MAX_BODY_BYTES, aunque falte o mienta Content-Length."""
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BODY_BYTES:
            raise BodyTooLarge
    return bytes(body)


def _problem(status: int, field: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"detail": [{"field": field, "message": message}]})


def create_app(artifact_dir: str | Path | None = None) -> FastAPI:
    path = Path(artifact_dir or os.environ.get("NEXUSPAY_ARTIFACT_DIR", DEFAULT_ARTIFACT_DIR))
    api_key = os.environ.get("NEXUSPAY_API_KEY", "")
    request_model = Transaction
    schema_ok = False
    try:
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        request_model = build_request_model(manifest.get("features", {}), with_id=bool(manifest.get("history")))
        schema_ok = True
    except Exception as exc:  # noqa: BLE001 - /health y /predict reportan servicio no disponible
        logger.error("No se pudo construir el esquema: %s", type(exc).__name__)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = None
        app.state.history = None
        # Sin esquema válido no se sirve el modelo: /health no debe decir "ok" si /predict no puede responder.
        if schema_ok:
            try:
                predictor = load_artifact(path)
                if predictor.history:
                    # La base de trabajo vive fuera del artefacto, que puede ser de sólo lectura.
                    folder = Path(os.environ.get("NEXUSPAY_HISTORY_DIR") or path)
                    name = "history-" + re.sub(r"[^A-Za-z0-9._-]", "_", predictor.version) + ".sqlite"
                    app.state.history = HistoryStore.open(folder / name, predictor.history, path / predictor.history["seed"])
                app.state.predictor = predictor
                logger.info("Artefacto cargado (versión %s)", predictor.version)
            except Exception as exc:  # noqa: BLE001 - se informa por /health sin filtrar detalles
                logger.error("No se pudo cargar el artefacto: %s", type(exc).__name__)
        yield

    app = FastAPI(
        title="Nexus Pay: detección de fraude",
        version=__version__,
        description="Prototipo académico. No autoriza ni rechaza pagos reales.",
        lifespan=lifespan,
    )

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

    def _authorized(request: Request) -> bool:
        return not api_key or hmac.compare_digest(
            request.headers.get("x-api-key", "").encode("utf-8"), api_key.encode("utf-8")
        )

    async def _payload(request: Request, model):
        """Devuelve el modelo validado o una respuesta de error."""
        try:
            payload = json.loads(await _read_body(request))
        except BodyTooLarge:
            return _problem(413, "body", "Cuerpo demasiado grande")
        except (ValueError, RecursionError):
            return _problem(422, "body", "JSON inválido")
        try:
            return model.model_validate(payload)
        except ValidationError as exc:
            detail = [
                {"field": ".".join(str(part) for part in error["loc"]) or "body", "message": error["msg"]}
                for error in exc.errors()
            ]
            return JSONResponse(status_code=422, content={"detail": detail})

    @app.post(
        "/predict",
        response_model=PredictionResponse,
        response_model_exclude_none=True,
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {"application/json": {"schema": request_model.model_json_schema()}},
            },
            "parameters": [
                {
                    "name": "X-API-Key",
                    "in": "header",
                    "required": bool(api_key),
                    "schema": {"type": "string"},
                    "description": "Obligatoria si el servidor define NEXUSPAY_API_KEY",
                }
            ],
        },
    )
    async def predict(request: Request):
        if not _authorized(request):
            return JSONResponse(status_code=401, content={"detail": "Llave de API ausente o inválida"})
        predictor = request.app.state.predictor
        if predictor is None:
            return JSONResponse(status_code=503, content={"detail": "Modelo no disponible"})
        tx = await _payload(request, request_model)
        if isinstance(tx, JSONResponse):
            return tx
        if request.app.state.history is not None:
            time_column = request.app.state.predictor.history["time_column"]
            if getattr(tx, time_column) is None:
                return _problem(422, time_column, "Se requiere un valor temporal para usar el historial")
        # La inferencia usa CPU: fuera del event loop para no bloquear /health ni otras peticiones.
        return await run_in_threadpool(_score, predictor, tx.model_dump(), request.app.state.history)

    @app.post(
        "/feedback",
        openapi_extra={
            "requestBody": {"required": True, "content": {"application/json": {"schema": Feedback.model_json_schema()}}}
        },
    )
    async def feedback(request: Request):
        """Confirma si una transacción evaluada fue fraude; cuenta para el cliente tras la demora del modelo."""
        if not _authorized(request):
            return JSONResponse(status_code=401, content={"detail": "Llave de API ausente o inválida"})
        if request.app.state.predictor is None:
            return JSONResponse(status_code=503, content={"detail": "Modelo no disponible"})
        store = request.app.state.history
        if store is None:
            return JSONResponse(status_code=409, content={"detail": "El modelo servido no usa historial"})
        fb = await _payload(request, Feedback)
        if isinstance(fb, JSONResponse):
            return fb
        found = await run_in_threadpool(store.label, str(fb.transaction_id), fb.is_fraud)
        if not found:
            return _problem(404, "transaction_id", "Transacción desconocida: primero debe pasar por /predict")
        return {"transaction_id": str(fb.transaction_id), "is_fraud": fb.is_fraud}

    return app


def _score(predictor, values: dict, store: HistoryStore | None = None) -> PredictionResponse:
    tx_id = values.pop("transaction_id", None)
    frame = pd.DataFrame([values])
    if store is not None:
        keys = predictor.history_keys(frame).iloc[0].to_dict()
        t = values.get(predictor.history["time_column"])
        frame = frame.assign(**store.features(keys, t))
    probability = float(predictor.predict_proba(frame)[0])
    if store is not None:
        tx_id = str(tx_id) if tx_id is not None else uuid.uuid4().hex
        if t is not None:  # sin tiempo no puede contar para transacciones futuras
            store.record(tx_id, t, keys)
    out_of_range = predictor.out_of_range(values)
    # Fuera de lo visto al entrenar el puntaje no es confiable: decide una persona.
    decision = "review" if out_of_range else predictor.decide(probability)
    return PredictionResponse(
        fraud_probability=probability,
        decision=decision,
        model_version=predictor.version,
        out_of_range=out_of_range,
        transaction_id=tx_id if store is not None else None,
    )
