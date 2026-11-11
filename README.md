# nexus-pay

Prototipo académico y reproducible de **detección de fraude financiero**: recibe una transacción, calcula su
probabilidad de fraude con una red neuronal (MLP) y devuelve una decisión mediante una API REST.

Se construyó a partir de [`docs/propuesta_proyecto.md`](docs/propuesta_proyecto.md) y [`PLAN_DESARROLLO.md`](PLAN_DESARROLLO.md).

> **Alcance:** no autoriza ni rechaza pagos reales y no usa datos reales. Por defecto entrena con datos
> **sintéticos**, por lo que las métricas sólo demuestran que el flujo funciona. Ver [`data/README.md`](data/README.md).

## Requisitos
Python 3.10 o superior. Versiones verificadas en [`requirements.lock`](requirements.lock).

## Inicio rápido

```bash
python -m venv .venv && source .venv/bin/activate
make install            # o: pip install -r requirements.lock && pip install -e . --no-deps

make data               # genera/valida datos y escribe particiones train/val/test en data/processed/
make train              # línea base + MLP, umbral, evaluación, artefacto en artifacts/latest y reports/
make test               # pruebas automatizadas
make benchmark          # latencia p50/p95 -> reports/latency.json
make serve              # API en http://127.0.0.1:8000  (documentación en /docs)
```

Sin `make`, los comandos equivalentes son `nexus-prepare`, `nexus-train`, `nexus-benchmark` y
`NEXUSPAY_ARTIFACT_DIR=artifacts/latest uvicorn fraud_detection.api:create_app --factory`.

## Qué hace cada etapa

1. **Datos** (`data.py`): carga, validación, perfilado y partición **temporal** (el futuro nunca entra en entrenamiento).
2. **Preprocesamiento** (`features.py`): imputación, `log1p` en variables de cola larga, escalado y one-hot; se ajusta
   sólo con entrenamiento y viaja dentro del artefacto.
3. **Modelos** (`model.py`, `train.py`): regresión logística ponderada (línea base) y MLP con Dropout, entropía cruzada
   con ponderación de clase y parada temprana. Ambos usan los mismos cortes.
4. **Calibración y umbral** (`calibration.py`, `evaluate.py`): Platt y umbral elegidos **sólo con validación**
   (`min_recall` o `cost`); la prueba se evalúa una vez con el umbral congelado.
5. **Artefacto** (`artifacts.py`): `artifacts/latest/` con preprocesador, pesos, calibrador, umbral y `manifest.json`
   (versión, semilla, librerías, métricas). Al cargar se valida el esquema y se avisa si cambian las librerías.
6. **API** (`api.py`): carga el artefacto una vez al iniciar.

## API

`POST /predict`

```bash
curl -s http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{
  "amount": 1250.50, "elapsed_seconds": 42.0, "n_tx_24h": 6, "avg_amount_30d": 310.0,
  "distance_from_home_km": 820.0, "hour_of_day": 3, "terminal_type": "online", "country": "OTHER"
}'
```

```json
{"fraud_probability": 0.9999, "decision": "review", "model_version": "0.1.0"}
```

`decision` es `review` si la probabilidad alcanza el umbral guardado en el artefacto, y `legitimate` en otro caso.
`fraud_probability` es un riesgo estimado, no una certeza.

Entradas inválidas (campo ausente, tipo o rango incorrecto, categoría desconocida, campos extra) devuelven `422` con
`{"detail": [{"field": ..., "message": ...}]}` sin repetir el valor recibido. `GET /health` devuelve `200` si el modelo
está cargado y `503` si no. Los errores inesperados devuelven `500` genérico y no se registran los datos de la solicitud.

## Configuración
Todo lo que influye en los resultados está en [`configs/default.yaml`](configs/default.yaml): semilla, datos, partición,
características, hiperparámetros, política de umbral y parámetros del benchmark. Los costos y el recall objetivo son
**marcadores de posición** hasta acordarlos (plan, sección 11).

## Estructura

```
configs/default.yaml     configuración
src/fraud_detection/     data, features, model, calibration, train, evaluate, artifacts, api, benchmark, schema
tests/                   pruebas de transformaciones, particiones, umbral, artefacto y contrato de la API
reports/                 model_card.md (versionado) + métricas, figuras y latencia generadas
data/                    README con la fuente y el diccionario; datos ignorados por Git
```

## Decisiones tomadas (plan, sección 11)

| Decisión | Elección en v0.1.0 |
|---|---|
| Dataset | Sintético reproducible; pendiente elegir uno público y documentar su licencia |
| Framework | PyTorch |
| Partición | Temporal 70/15/15 |
| Objetivo de umbral | Recall ≥ 0.80 en validación (provisional) |
| Respuesta | `legitimate` / `review`; no hay bloqueo automático |
| Desbalance | `pos_weight` + calibración; SMOTE descartado (ver model card) |

Pendiente del equipo: dataset real y licencia, costo relativo de errores, entorno donde se medirá la latencia final.

## Latencia
`make benchmark` mide con calentamiento: inferencia directa (lotes de 1, 32 y 256) y una petición completa
`POST /predict` mediante cliente ASGI (incluye validación y serialización, **no** red). Registra máquina, hilos y versiones
en `reports/latency.json`. Las cifras dependen del equipo; no son una promesa de latencia productiva.

## Limitaciones
- Datos sintéticos por defecto; ningún resultado equivale a desempeño real.
- Sin autenticación, límites de tasa, monitoreo de deriva ni reentrenamiento.
- El contrato de la API es fijo para las columnas de `schema.py`; cambiar de dataset requiere actualizarlo.
