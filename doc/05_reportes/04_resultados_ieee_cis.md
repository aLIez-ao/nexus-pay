# Resultados registrados: IEEE-CIS/Vesta

## Procedencia del conjunto

La configuración local usa los archivos `train_transaction.csv` y `train_identity.csv` de la [competencia IEEE-CIS Fraud Detection en Kaggle](https://www.kaggle.com/competitions/ieee-fraud-detection/data). Su acceso está sujeto a las reglas de Kaggle. Los CSV no se incluyen en Git.

Hashes SHA-256 de los archivos locales usados en esta revisión:

| Archivo | SHA-256 |
|---|---|
| `train_transaction.csv` | `3a5c83ab6b3cc13dcabe5ffa9f522307fd5f7f7b6e6f6a60c32284ca6283d642` |
| `train_identity.csv` | `b63c725d8377be90a995268d97f347c17d456b95db45807adcf9f59cd603c37c` |

## Configuración evaluada

- Artefacto: `0.4.0-ieee-cis`, generado el 28 de noviembre de 2026 en hora local.
- División cronológica: 70 % entrenamiento, 15 % validación y 15 % prueba.
- Modelo servido: árboles potenciados por gradiente de scikit-learn, con variables de grupos e historial de fraude con demora de 30 días.
- Validation se dividió temporalmente para separar selección de época, calibración y umbral.
- Política de umbral: `min_recall`, objetivo provisional 0.50, costo FN/FP 100/1.

| Partición | Transacciones | Fraudes | Tasa |
|---|---:|---:|---:|
| Entrenamiento | 413,378 | 14,538 | 3.517 % |
| Validación | 88,581 | 3,042 | 3.434 % |
| Prueba | 88,581 | 3,083 | 3.480 % |

## Resultados de prueba

Los umbrales de cada modelo se fijaron con validation. Las cifras reflejan el clasificador y umbral; la regla de API que envía a revisión entradas fuera del rango de entrenamiento no está incluida.

| Modelo | PR-AUC | ROC-AUC | Precisión | Recall | F1 | Alertas | TP / FP / FN / TN |
|---|---:|---:|---:|---:|---:|---:|---|
| Regresión logística | 0.3480 | 0.8468 | 0.2262 | 0.5381 | 0.3185 | 8.28 % | 1,659 / 5,674 / 1,424 / 79,824 |
| MLP | 0.4164 | 0.8446 | 0.2526 | 0.5738 | 0.3507 | 7.91 % | 1,769 / 5,235 / 1,314 / 80,263 |
| Árboles potenciados | 0.6570 | 0.9349 | 0.8620 | 0.4742 | 0.6118 | 1.91 % | 1,462 / 234 / 1,621 / 85,264 |

## Interpretación y límites

- El modelo de árboles obtuvo la mayor PR-AUC y precisión, pero su recall de prueba fue 0.474, por debajo del objetivo provisional 0.50. El objetivo se alcanzó en validation, no en test.
- El conjunto de prueba se consultó al diagnosticar versiones previas y rangos; no debe presentarse como una evaluación final totalmente independiente.
- El resultado corresponde a una semilla. Las diferencias no incluyen la variación entre entrenamientos ni la dependencia entre operaciones del mismo cliente.
- Las etiquetas y variables de Vesta reflejan su propio proceso histórico. El historial puede aprovechar dependencias específicas de esas etiquetas y no asegura la misma mejora en un banco.
- En servicio, las transacciones sin feedback se cuentan como legítimas después de la demora configurada. La tasa y retraso del feedback afectan la validez de las variables históricas.
- Estos resultados describen datos históricos; no garantizan el desempeño sobre pagos actuales ni autorizan rechazar transacciones automáticamente.

Los archivos detallados de perfil, métricas y figuras se generan en `reports/ieee_cis/` y se mantienen fuera de Git junto con los datos.
