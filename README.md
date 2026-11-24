# nexus-pay

Prototipo académico y reproducible de **detección de fraude financiero**: recibe una transacción, calcula su
probabilidad de fraude con una red neuronal (MLP) y devuelve una decisión mediante una API REST.

Se construyó a partir de la [propuesta](doc/01_proyecto/01_propuesta_proyecto.md) y el [plan de desarrollo](doc/01_proyecto/03_plan_desarrollo.md). La [documentación organizada](doc/00_indice.md) incluye arquitectura, guía del código, manuales, matriz de requisitos y reportes.

> **Alcance:** no autoriza ni rechaza pagos reales y no usa datos reales. Por defecto entrena con datos
> **sintéticos**, por lo que las métricas sólo demuestran que el flujo funciona. Ver [`data/README.md`](data/README.md).

## Requisitos
Para el entorno fijado, usa Python 3.13; `requirements.lock` corresponde a esa versión. `pyproject.toml` declara Python 3.10 o superior, pero las otras versiones no están verificadas con el lock actual. Con Docker, la imagen usa Python 3.13.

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

## Docker

Con Docker Desktop/Docker Engine y Compose v2 activos, la forma más corta de construir y levantar el prototipo es:

```powershell
docker compose up --build -d
docker compose ps
```

Compose entrena el modelo sintético antes de iniciar la API. Consulta `http://127.0.0.1:8000/docs`; artefactos y reportes quedan en `artifacts/` y `reports/`. Para detenerlo: `docker compose down`. El puerto sólo se publica en loopback por defecto. Revisa el [manual Docker](doc/04_manuales/02_manual_docker.md) antes de exponerlo en otra interfaz.

Para usar el conjunto real elegido, descarga y acepta manualmente las reglas de [IEEE-CIS/Vesta](https://www.kaggle.com/competitions/ieee-fraud-detection/data), coloca `train_transaction.csv` y `train_identity.csv` en `data/raw/` y usa `docker compose -f compose.yaml -f compose.ieee-cis.yaml up --build -d`. El CSV no forma parte de la imagen ni del repositorio. La configuración, unión de tablas y columnas seleccionadas están explicadas en [`data/README.md`](data/README.md).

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

El esquema de `/predict` depende del artefacto cargado. Con IEEE-CIS incluye las variables seleccionadas del dataset;
varias son features derivadas de Vesta y tendrían que venir de un servicio de preparación upstream. La API no las
calcula a partir de datos crudos de tarjeta.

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
reports/                 model_card.md (manual, versionado) + model_card_generated.md, métricas, figuras y latencia generadas
data/                    README con la fuente y el diccionario; datos ignorados por Git
```

## Decisiones tomadas (plan, sección 11)

| Decisión | Elección en v0.1.0 |
|---|---|
| Dataset | IEEE-CIS/Vesta elegido; el CSV requiere descarga y aceptación manual de las reglas. La configuración por defecto sigue siendo sintética para demos. |
| Framework | PyTorch |
| Partición | Temporal 70/15/15 |
| Objetivo de umbral | Recall ≥ 0.80 en validación (provisional) |
| Respuesta | `legitimate` / `review`; no hay bloqueo automático |
| Desbalance | `pos_weight` + calibración; SMOTE descartado (ver model card) |

Pendiente del equipo: descargar los archivos IEEE-CIS, acordar el costo relativo de errores y definir el entorno donde se medirá la latencia final.

## Latencia
`make benchmark` mide con calentamiento: inferencia directa (lotes de 1, 32 y 256) y una petición completa
`POST /predict` mediante cliente ASGI (incluye validación y serialización, **no** red). Registra máquina, hilos y versiones
en `reports/latency.json`. Las cifras dependen del equipo; no son una promesa de latencia productiva.

## Limitaciones
- Datos sintéticos por defecto; ningún resultado equivale a desempeño real.
- Sin autenticación, límites de tasa, monitoreo de deriva ni reentrenamiento.
- El contrato de la API se obtiene del manifiesto del modelo; cada dataset necesita su propia configuración y entrenamiento.
