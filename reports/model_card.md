# Model card: nexus-pay v0.1.0

## Propósito
Prototipo académico que estima la probabilidad de que una transacción sea fraudulenta y devuelve una
decisión (`legitimate` / `review`). **No autoriza ni rechaza pagos reales.**

## Modelo
- MLP (PyTorch): capas densas con ReLU y Dropout, salida de un nodo (sigmoide al inferir).
- Pérdida: entropía cruzada binaria con ponderación de la clase positiva (`pos_weight`); optimizador Adam;
  parada temprana sobre PR-AUC de validación.
- Línea base: regresión logística con `class_weight="balanced"`, sobre las mismas particiones.
- Calibración de Platt ajustada sólo con validación. El puntaje es un **indicador de riesgo estimado**, no una certeza.
- Se descartó SMOTE en esta versión: el conjunto mezcla variables categóricas y es temporal, y la ponderación de
  clases evita crear transacciones sintéticas. Puede reevaluarse dentro de entrenamiento si hay un dataset real.

## Datos
Sintéticos y reproducibles (ver `data/README.md`). Partición temporal 70/15/15; preprocesamiento ajustado sólo con
entrenamiento.

## Uso previsto y límites
- Prueba de concepto y material de estudio.
- Las métricas con datos sintéticos **no son evidencia de desempeño real**.
- Umbral por defecto: recall mínimo 0.80 en validación; es un marcador de posición hasta acordar el costo real de
  falsos negativos y falsos positivos.
- Sin monitoreo de deriva, reentrenamiento, autenticación, límites de tasa ni controles de cumplimiento.
- Un fraude con patrón distinto al generado no será detectado; no se debe prometer detección total.

## Resultados
Se generan en cada entrenamiento: `reports/results.md`, `reports/metrics.json`, `reports/latency.json` y
`reports/figures/`.
