# Guía del código

Esta guía explica qué hace cada módulo de `src/fraud_detection/` y cómo se compone el sistema. Los nombres reflejan el código actual; la configuración predeterminada usa datos sintéticos.

## Módulos

| Archivo | Responsabilidad | Entrada y salida principales |
|---|---|---|
| `__init__.py` | Declara la versión del paquete | `__version__`, usada por la API y artefactos. |
| `config.py` | Lee configuración YAML | Devuelve el diccionario de `configs/default.yaml`. Comprueba que la raíz sea un mapa YAML; no valida aún todo el esquema de configuración. |
| `schema.py` | Define el contrato de características y la petición HTTP | `Transaction` valida el contrato sintético conocido; `build_request_model` genera el contrato desde el manifiesto para otros datasets; `PredictionResponse` valida la salida; `SCHEMA_VERSION` invalida artefactos incompatibles. |
| `data.py` | Genera o carga datos, une tablas opcionales, valida columnas, perfila y divide | Produce DataFrames de train, validation y test. Para IEEE-CIS hace un `left join` uno a uno de transacciones e identidad mediante `TransactionID`. La partición temporal conserva juntos los registros con el mismo instante; la alternativa estratificada usa `train_test_split`. |
| `features.py` | Define preprocesamiento reproducible | Construye `ColumnTransformer`: imputación mediana, logaritmo opcional, StandardScaler, imputación categórica y one-hot. `handle_unknown="ignore"` tolera categorías no vistas por el codificador. |
| `model.py` | Define y entrena la red neuronal | `MLP` apila capas lineales, ReLU y Dropout, y produce un logit. `train_mlp` usa `BCEWithLogitsLoss`, `pos_weight`, Adam, lotes aleatorios y parada temprana según PR-AUC de validation. `predict_proba` aplica sigmoide por lotes. |
| `tree.py` | Construye variables tabulares y el modelo de árboles | `TreeFeatures` codifica categorías con vocabulario de entrenamiento y calcula calendario, frecuencias y estadísticas de grupos. `build_tree` crea `HistGradientBoostingClassifier` para configuraciones que lo habilitan. |
| `history.py` | Calcula historial de fraude con demora | Construye claves de clientes aproximados y genera conteos/tasas con transacciones etiquetadas que ya habrían superado el plazo de confirmación. En servicio consulta y actualiza SQLite. |
| `calibration.py` | Ajusta calibración de Platt | Convierte scores a logits y ajusta una regresión logística con las etiquetas recibidas; `predict` devuelve probabilidades recalibradas. |
| `evaluate.py` | Calcula métricas, escoge el umbral y crea figuras | Reporta PR-AUC, ROC-AUC, Brier, precisión, recall, F1, matriz de confusión y tasa de alertas. `select_threshold` implementa `min_recall` y `cost`. |
| `train.py` | Orquesta el entrenamiento completo | Carga datos, divide temporalmente, entrena la línea base y MLP, añade árboles si están configurados, separa los usos de validation, calibra, fija umbrales, evalúa, guarda artefacto y escribe informes. Es el comando `nexus-train`. |
| `artifacts.py` | Empaqueta y carga el modelo para inferencia | Serializa preprocesador/calibrador con joblib, el modelo elegido y metadatos JSON. Valida manifiesto y esquema. `Predictor` conecta transformación, puntaje, control de rango y decisión. |
| `api.py` | Expone inferencia HTTP | `create_app` define `/health`, `/predict` y `/feedback`; lee el contrato del manifiesto, limita el cuerpo, valida tipos, aplica una llave opcional y usa SQLite para el historial. Errores de entrada se responden como 4xx sin devolver los valores enviados. |
| `benchmark.py` | Mide latencia | Mide inferencia por lotes y una petición ASGI completa; escribe p50/p95/p99 en `reports/latency.json`. No mide tráfico por red real. |

## Flujo entre archivos

```text
config.py -> data.py -> features.py -> model.py
                               train.py -> calibration.py
                               train.py -> evaluate.py
                               train.py -> artifacts.py
                               train.py -> reports/
artifacts.py -> api.py -> schema.py
api.py -> benchmark.py
```

`train.py` es el punto de composición de la fase de aprendizaje; `api.py` compone la fase de servicio; `artifacts.py` es el puente entre ambas. La configuración y el contrato de API deben cambiar coordinadamente si se cambia el dataset o sus columnas.

## Detalles importantes del modelo

- La última capa devuelve un logit, no una probabilidad. `BCEWithLogitsLoss` combina internamente sigmoide y entropía cruzada para mejorar estabilidad numérica durante el entrenamiento.
- `pos_weight` aumenta el costo de ejemplos positivos durante la pérdida. No crea ejemplos sintéticos. Por eso esta versión no instala ni usa SMOTE.
- La selección de época, calibración y umbral usan validation; las cifras de test se calculan al final. Reutilizar la misma validación para varias decisiones puede sobreajustar el umbral; véase la matriz de cumplimiento.
- La configuración `configs/ieee_cis.yaml` selecciona una muestra de columnas tabulares de Vesta; no expone identificadores de tarjeta ni `TransactionID` en la API. `TransactionDT` sólo ordena las particiones.
- La regresión logística es una referencia cuantitativa. Que el MLP obtenga mejor PR-AUC en datos sintéticos no demuestra que sea mejor sobre un dataset real.

## Archivos de soporte

- `configs/default.yaml`: parámetros editables sin cambiar código.
- `pyproject.toml`: paquete, dependencias declaradas y comandos instalables.
- `requirements.lock`: versiones fijadas para el entorno verificado.
- `tests/`: pruebas unitarias y de contrato existentes; ejecutar `make test` cuando se solicite validación.
- `Dockerfile`, `compose.yaml`, `.dockerignore`: construcción de imagen, ejecución encadenada de entrenamiento/API y exclusiones del contexto.
