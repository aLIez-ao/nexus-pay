# Arquitectura y flujo de Nexus Pay

## Vista general

El proyecto se ejecuta en dos etapas: entrenamiento y servicio de inferencia. El entrenamiento prepara datos y transforma características, entrena una línea base y una MLP, y puede añadir árboles potenciados con IEEE-CIS. Calibra probabilidades, selecciona un umbral con tramos temporales de validación y guarda un artefacto. La API carga ese artefacto al arrancar y reutiliza las mismas transformaciones para cada solicitud.

```mermaid
flowchart LR
  A[CSV autorizado o generador sintético] --> B[Validación y perfilado]
  B --> C[Partición temporal train / validation / test]
  C --> D[Preprocesador ajustado con train]
  D --> E[Regresión logística y MLP]
  D --> T[Árboles potenciados opcionales]
  D --> H[Historial de fraude retrasado opcional]
  E --> F[Calibración y umbral con validation]
  T --> F
  H --> T
  F --> G[Evaluación final en test]
  F --> A1[Artefacto: modelo, calibrador, umbral, manifiesto]
  H --> A1
  A1 --> I[FastAPI: /predict, /feedback y /health]
  I --> J[Probabilidad, decisión y versión]
```

## Entrenamiento

1. `configs/default.yaml` determina la semilla, fuente, columnas, partición, hiperparámetros, política del umbral y rutas.
2. `data.py` carga el generador sintético o CSV; valida columnas y etiqueta; perfila datos y divide temporal o estratificadamente.
3. `features.py` construye transformadores de imputación, `log1p`, escalado y codificación one-hot. `train.py` ajusta el preprocesador sólo con train y transforma validation/test sin volverlo a ajustar.
4. `train.py` ejecuta la regresión logística ponderada y el MLP; si la configuración incluye `tree`, añade árboles potenciados.
5. `history.py` calcula, con demora configurable, el historial que ya se habría conocido para cada transacción.
6. `calibration.py` ajusta Platt con scores de validación. `evaluate.py` calcula las métricas y el umbral sobre tramos de validation; después calcula resultados finales sobre test.
7. `artifacts.py` escribe preprocesador, modelo, calibrador, umbral y `manifest.json`; para el modelo con historial incluye una base semilla. `train.py` genera métricas, figuras y el informe.

## Inferencia

1. `api.py` crea la aplicación FastAPI. Su ciclo de vida intenta cargar el artefacto una sola vez.
2. Pydantic valida el JSON contra `Transaction`, que procede de `schema.py`. Se rechazan campos adicionales y categorías no permitidas.
3. Si el modelo usa historial, `HistoryStore` consulta SQLite y añade conteos previos que superaron la demora de confirmación.
4. `Predictor` en `artifacts.py` selecciona columnas, transforma y llama al modelo guardado; la probabilidad calibrada se compara con el umbral para producir `legitimate` o `review`.
5. `/health` informa si el artefacto está listo; `/predict` devuelve puntaje, decisión, versión y advertencias de rango; `/feedback` registra resultados confirmados.

## Persistencia y reproducibilidad

El directorio `artifacts/latest/` es la unidad de despliegue. `manifest.json` conserva versión del modelo, esquema, configuración del umbral, características, librerías y métricas. El código de inferencia rechaza un artefacto cuyo esquema no coincida con el contrato actual. Los directorios de artefactos, datos y reportes de ejecución se excluyen del contexto Docker para evitar incluir datos y binarios locales en la imagen.

## Limitación de operación

Compose comprueba si existe un artefacto válido de la versión configurada; si falta, entrena y luego inicia la API. El overlay `compose.ieee-cis.yaml` selecciona la configuración real, monta los datos locales y sirve el artefacto IEEE-CIS. La llave de API es opcional; el servicio carece de TLS, control de tasa, monitoreo de deriva y gestión de secretos, por lo que sigue siendo una demostración y no una arquitectura de producción.
