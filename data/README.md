# Datos

Los datos **no se versionan** (ver `.gitignore`). Esta carpeta sólo documenta de dónde vienen.

## Fuente actual: datos sintéticos

`configs/default.yaml` usa `data.source: synthetic`. El generador (`fraud_detection.data.generate_synthetic`)
crea 200 000 transacciones a lo largo de 30 días con ~0.5 % de fraude, de forma reproducible a partir de `seed`.
Sirve para ejercitar el flujo completo; **no representa fraude real**, así que ninguna métrica obtenida con él
debe presentarse como desempeño bancario.

## Diccionario de datos

| Campo | Tipo | Descripción |
|---|---|---|
| `timestamp` | float | Segundos desde el inicio del periodo; define el corte temporal (no es característica) |
| `amount` | float | Monto de la transacción |
| `elapsed_seconds` | float | Segundos desde la transacción previa de la misma tarjeta |
| `n_tx_24h` | int | Transacciones de la tarjeta en las últimas 24 h |
| `avg_amount_30d` | float | Monto promedio de la tarjeta en 30 días |
| `distance_from_home_km` | float | Distancia al domicilio registrado |
| `hour_of_day` | int 0-23 | Hora local |
| `terminal_type` | cat | `pos`, `atm`, `online`, `contactless` |
| `country` | cat | `MX`, `US`, `OTHER` |
| `is_fraud` | 0/1 | Etiqueta |

Una fila es una transacción. Todas las características están disponibles al momento de autorizar la operación.

## Usar un dataset público (pendiente de decidir)

El plan (sección 11) deja abierta la elección. Al elegirlo hay que registrar aquí **fuente, licencia, método de
acceso y limitaciones**, y después:

1. Descargar el CSV a `data/raw/` (ignorado por Git).
2. En `configs/default.yaml`: `data.source: csv`, `data.csv_path`, `label_column`, `time_column`
   (o `time_column: null` y `split.strategy: stratified` si no hay orden temporal) y las listas de `features`.
3. Actualizar `src/fraud_detection/schema.py` (contrato de la API) e incrementar `SCHEMA_VERSION`.
4. Revisar `reports/data_profile.json` buscando columnas que filtren la etiqueta o que no existan al inferir.

Los datasets públicos de tarjetas suelen anonimizar las variables (p. ej. componentes PCA); en ese caso el
contrato de la API serán esas columnas numéricas y las categorías de este proyecto desaparecen.
