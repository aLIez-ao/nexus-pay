# Arquitectura y flujo de Nexus Pay

## Vista general

El proyecto se ejecuta en dos etapas: entrenamiento y servicio de inferencia. El entrenamiento prepara datos y transforma características, entrena una línea base y un MLP, calibra probabilidades, selecciona un umbral con validación y guarda un artefacto. La API carga ese artefacto al arrancar y reutiliza las mismas transformaciones para cada solicitud.

```mermaid
flowchart LR
  A[CSV autorizado o generador sintético] --> B[Validación y perfilado]
  B --> C[Partición temporal train / validation / test]
  C --> D[Preprocesador ajustado con train]
  D --> E[Regresión logística y MLP]
  E --> F[Calibración y umbral con validation]
  F --> G[Evaluación final en test]
  F --> H[Artefacto: preprocesador, pesos, calibrador, umbral, manifiesto]
  H --> I[FastAPI: /predict y /health]
  I --> J[Probabilidad, decisión y versión]
```

## Entrenamiento

1. `configs/default.yaml` determina la semilla, fuente, columnas, partición, hiperparámetros, política del umbral y rutas.
2. `data.py` carga el generador sintético o CSV; valida columnas y etiqueta; perfila datos y divide temporal o estratificadamente.
3. `features.py` construye transformadores de imputación, `log1p`, escalado y codificación one-hot. `train.py` ajusta el preprocesador sólo con train y transforma validation/test sin volverlo a ajustar.
4. `train.py` ejecuta la regresión logística ponderada y el MLP en las mismas particiones.
5. `calibration.py` ajusta Platt con scores de validación. `evaluate.py` calcula las métricas y el umbral configurado sobre validation; después calcula resultados finales sobre test.
6. `artifacts.py` escribe preprocesador, pesos del MLP, calibrador y `manifest.json`. `train.py` genera métricas, figuras y el informe.

## Inferencia

1. `api.py` crea la aplicación FastAPI. Su ciclo de vida intenta cargar el artefacto una sola vez.
2. Pydantic valida el JSON contra `Transaction`, que procede de `schema.py`. Se rechazan campos adicionales y categorías no permitidas.
3. `Predictor` en `artifacts.py` selecciona las columnas, aplica el preprocesador y llama al MLP.
4. La probabilidad se calibra y se compara con el umbral guardado para producir `legitimate` o `review`.
5. `/health` informa si el artefacto está listo. `/predict` devuelve puntaje, decisión y versión.

## Persistencia y reproducibilidad

El directorio `artifacts/latest/` es la unidad de despliegue. `manifest.json` conserva versión del modelo, esquema, configuración del umbral, características, librerías y métricas. El código de inferencia rechaza un artefacto cuyo esquema no coincida con el contrato actual. Los directorios de artefactos, datos y reportes de ejecución se excluyen del contexto Docker para evitar incluir datos y binarios locales en la imagen.

## Limitación de operación

Compose ejecuta primero el entrenamiento sintético por defecto y luego inicia la API. El overlay `compose.ieee-cis.yaml` selecciona la configuración real, monta los datos locales y sirve el artefacto IEEE-CIS. Es una demostración reproducible, no una arquitectura de producción. El servicio carece de autenticación, TLS, control de tasa, monitoreo de deriva, almacenamiento externo de artefactos y administración de secretos.
