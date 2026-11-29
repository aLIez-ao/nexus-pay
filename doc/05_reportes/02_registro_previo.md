# Registro del avance inicial

Este documento conserva las decisiones y resultados reportados en la primera entrega del prototipo. No sustituye una
reproducción de esos experimentos.

## Alcance inicial

- Se implementaron carga y preparación de datos, regresión logística de referencia, una red neuronal MLP, evaluación,
  selección de umbral, almacenamiento de artefactos y una API FastAPI.
- Se usaron datos sintéticos reproducibles: 200 000 transacciones y una tasa aproximada de fraude de 0.5 %.
- Se eligió PyTorch para el MLP y ponderación de clases para tratar el desbalance. No se aplicó sobremuestreo antes de
  separar las particiones.
- La respuesta de la API clasifica como `legitimate` o `review`; no bloquea pagos.
- El umbral inicial buscó recall de al menos 0.80 en validación. Se dejó como provisional hasta acordar los costos de
  errores y la capacidad operativa de revisión.

## Resultados históricos reportados

Los valores siguientes corresponden a la ejecución sintética de la primera entrega y no son evidencia de desempeño
con IEEE-CIS/Vesta ni con transacciones bancarias reales:

- PR-AUC en prueba: 0.836 para el MLP y 0.695 para la regresión logística.
- Con recall aproximado de 0.83, el MLP marcó 0.73 % de las transacciones, con 95 falsos positivos y 26 fraudes no
  detectados.
- Latencia reportada sin red: 5.7 ms p50 / 7.3 ms p95 para inferencia directa y 8.0 ms p50 / 11 ms p95 para una
  petición completa a `/predict`.

La ejecución original también registró 32 pruebas aprobadas y una comprobación de API con servidor. Esos resultados
pertenecen a aquella entrega; este documento no afirma que se hayan repetido en el entorno actual.

## Decisiones posteriores

Se eligió IEEE-CIS/Vesta como fuente objetivo. La configuración y el cargador están en el repositorio; para evaluar el
conjunto real, el equipo debe descargar `train_transaction.csv` y `train_identity.csv` desde Kaggle y aceptar sus
reglas. Aún deben acordarse los costos relativos de falsos negativos y falsos positivos, además del entorno donde se
medirá la latencia definitiva.
