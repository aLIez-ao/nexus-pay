# nexus-pay

Prototipo académico y reproducible de **detección de fraude financiero**: recibe una transacción, calcula su
probabilidad de fraude con un modelo calibrado y devuelve una decisión mediante una API REST. La configuración
sintética sirve una red neuronal MLP; IEEE-CIS puede servir árboles potenciados y variables históricas.

Se construyó a partir de la [propuesta](doc/01_proyecto/01_propuesta_proyecto.md) y el [plan de desarrollo](doc/01_proyecto/03_plan_desarrollo.md). La [documentación organizada](doc/00_indice.md) incluye arquitectura, guía del código, manuales, matriz de requisitos y reportes.

> **Alcance:** no autoriza ni rechaza pagos reales. La configuración predeterminada entrena con datos **sintéticos**;
> IEEE-CIS/Vesta tiene una configuración separada; consulta el [resumen de resultados](doc/05_reportes/04_resultados_ieee_cis.md).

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

Compose entrena el modelo sintético si aún no existe un artefacto utilizable de esa versión y luego inicia la API. Consulta `http://127.0.0.1:8000/docs`; artefactos y reportes quedan en `artifacts/` y `reports/`. Para detenerlo: `docker compose down`. El puerto sólo se publica en loopback por defecto. Revisa el [manual Docker](doc/04_manuales/02_manual_docker.md) antes de exponerlo en otra interfaz.

Para usar el conjunto real elegido, descarga y acepta manualmente las reglas de [IEEE-CIS/Vesta](https://www.kaggle.com/competitions/ieee-fraud-detection/data), coloca `train_transaction.csv` y `train_identity.csv` en `data/raw/` y usa `docker compose -f compose.yaml -f compose.ieee-cis.yaml up --build -d`. El CSV no forma parte de la imagen ni del repositorio. La configuración, unión de tablas y columnas seleccionadas están explicadas en [`data/README.md`](data/README.md).

## Qué hace cada etapa

1. **Datos** (`data.py`): carga, validación, perfilado y partición **temporal** (el futuro nunca entra en entrenamiento).
2. **Preprocesamiento** (`features.py`): imputación, `log1p` en variables de cola larga, escalado y one-hot; se ajusta
   sólo con entrenamiento y viaja dentro del artefacto.
3. **Modelos** (`model.py`, `tree.py`, `train.py`): regresión logística ponderada y MLP como comparación; con IEEE-CIS,
   también árboles potenciados con variables de transacción, grupos e historial retrasado.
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
{"fraud_probability": 0.9999, "decision": "review", "model_version": "0.1.0", "out_of_range": []}
```

`decision` es `review` si la probabilidad alcanza el umbral guardado en el artefacto, y `legitimate` en otro caso.
`fraud_probability` es un riesgo estimado, no una certeza. `out_of_range` lista los campos numéricos muy lejos de lo
visto al entrenar; si hay alguno, la decisión es `review` aunque el puntaje sea bajo.

Si el servidor define `NEXUSPAY_API_KEY`, `/predict` exige la cabecera `X-API-Key` (`401` si falta o no coincide). Sin esa
variable no hay autenticación. Los cuerpos de más de 256 KB devuelven `413`. Los tipos son estrictos: `"6"` no es un número.

El esquema de `/predict` depende del artefacto cargado. Con IEEE-CIS incluye las variables seleccionadas del dataset;
varias son features derivadas de Vesta y tendrían que venir de un servicio de preparación upstream. La API no las
calcula a partir de datos crudos de tarjeta.

### Historial de fraudes confirmados (IEEE-CIS)

El modelo IEEE-CIS usa, para cada cliente aproximado (`card1` + `addr1` + día − `D1`), su correo y su tarjeta, cuántas
transacciones previas tuvo y cuántas resultaron fraude. Un fraude sólo cuenta **30 días después** de ocurrido, como un
contracargo que tarda en confirmarse. Al entrenar se calcula con las etiquetas del dataset; en la API, con una base
SQLite que se inicia con esas transacciones (`history.sqlite` del artefacto) y se copia a `NEXUSPAY_HISTORY_DIR` (en
Docker, el volumen `history`) para no escribir en el artefacto.

- `/predict` acepta un `transaction_id` opcional (si falta, se genera), lo devuelve y guarda la transacción como no
  confirmada.
- `POST /feedback` con `{"transaction_id": "...", "is_fraud": true}` marca el resultado confirmado por el banco
  (`404` si el identificador no pasó por `/predict`; `409` si el modelo no usa historial). Exige la misma llave de API.
- Las transacciones sin confirmar cuentan como legítimas. Un cliente nuevo no tiene historial y recibe el mismo trato
  que la primera transacción de un cliente al entrenar.

En los datos de Vesta, después de un contracargo también se etiquetan como fraude otras transacciones ligadas a la
misma cuenta, correo o dirección; por eso la mejora medida puede ser mayor que la que se obtendría en un banco real.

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
| Dataset | IEEE-CIS/Vesta para el análisis real; los archivos locales no se versionan. La configuración predeterminada sigue siendo sintética para demos. |
| Modelos | PyTorch MLP, regresión logística y árboles potenciados de scikit-learn para IEEE-CIS |
| Partición | Temporal 70/15/15 |
| Objetivo de umbral | Recall en validación: ≥ 0.80 con datos sintéticos (provisional); ≥ 0.50 con IEEE-CIS, para limitar las alertas |
| Respuesta | `legitimate` / `review`; no hay bloqueo automático |
| Desbalance | `pos_weight` + calibración; SMOTE descartado (ver model card) |

Pendiente del equipo: confirmar la versión y hash de los CSV, acordar el costo relativo de errores y definir el entorno donde se medirá la latencia final.

## Latencia
`make benchmark` mide con calentamiento: inferencia directa (lotes de 1, 32 y 256) y una petición completa
`POST /predict` mediante cliente ASGI (incluye validación y serialización, **no** red). Registra máquina, hilos y versiones
en `reports/latency.json`. Las cifras dependen del equipo; no son una promesa de latencia productiva.

## Limitaciones
- Datos sintéticos por defecto; ningún resultado equivale a desempeño real.
- La llave de API es opcional. Sin TLS, límites de tasa, monitoreo de deriva ni reentrenamiento automático.
- El historial depende de que el banco envíe los fraudes confirmados a `/feedback`; sin ellos, el modelo pierde esa ventaja.
- Los artefactos usan pickle (`joblib`): cargar sólo los generados por este proyecto.
- El contrato de la API se obtiene del manifiesto del modelo; cada dataset necesita su propia configuración y entrenamiento.
