# Manual de usuario

## Qué hace el prototipo

El sistema estima un puntaje de riesgo para una transacción y responde `legitimate` o `review`. En su configuración inicial genera datos sintéticos. No procesa pagos reales ni debe usarse para bloquear operaciones financieras.

## Ejecutar localmente

Requisitos: Python 3.13 para el entorno fijado en `requirements.lock`, pip y Make. `pyproject.toml` declara Python 3.10+, pero el lock actual fue verificado con 3.13; otras versiones no están verificadas.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.lock
python -m pip install --no-deps .
nexus-prepare --config configs/default.yaml
nexus-train --config configs/default.yaml
$env:NEXUSPAY_ARTIFACT_DIR = 'artifacts/latest'
uvicorn fraud_detection.api:create_app --factory --host 127.0.0.1 --port 8000
```

En una consola separada, medir la latencia:

```powershell
nexus-benchmark --config configs/default.yaml
```

## Consultar el servicio

Abrir `http://127.0.0.1:8000/docs` para explorar la documentación OpenAPI o enviar un JSON a `POST /predict`:

```json
{
  "amount": 1250.5,
  "elapsed_seconds": 42,
  "n_tx_24h": 6,
  "avg_amount_30d": 310,
  "distance_from_home_km": 820,
  "hour_of_day": 3,
  "terminal_type": "online",
  "country": "OTHER"
}
```

Ejemplo de respuesta:

```json
{
  "fraud_probability": 0.07,
  "decision": "legitimate",
  "model_version": "0.1.0"
}
```

La probabilidad es un puntaje estimado, no una certeza. La decisión se calcula con el umbral guardado junto al modelo. `GET /health` devuelve 200 cuando el artefacto está cargado y 503 si no está disponible. Peticiones con tipo, rango, campo o categoría inválidos reciben 422.

## Cambiar la fuente de datos

Antes de usar un CSV, revisar `data/README.md`, actualizar `configs/default.yaml` y verificar que la etiqueta, timestamp y características estén disponibles al momento de inferencia. Actualizar `schema.py` y su versión si cambia el contrato. No incluir datos personales, credenciales ni conjuntos con licencias incompatibles en el repositorio o la imagen.

## Resultados y límites

El entrenamiento escribe métricas, figuras y una model card en `reports/`, y el artefacto en `artifacts/latest/`. Las salidas locales están ignoradas por Git de acuerdo con la configuración actual. Las métricas sintéticas no son una estimación del desempeño bancario. La latencia debe volver a medirse en el hardware de entrega.
