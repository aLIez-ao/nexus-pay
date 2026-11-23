# Datos

Los datos **no se versionan** (ver `.gitignore`). Esta carpeta sólo documenta de dónde vienen.

## Modo de demostración: datos sintéticos

`configs/default.yaml` usa `data.source: synthetic`. El generador (`fraud_detection.data.generate_synthetic`)
crea 200 000 transacciones a lo largo de 30 días con ~0.5 % de fraude, de forma reproducible a partir de `seed`.
Sirve para ejercitar el flujo completo; **no representa fraude real**, así que ninguna métrica obtenida con él
debe presentarse como desempeño bancario. `configs/default.yaml` sigue usando esta fuente para que la demo Docker no
requiera aceptar términos de un dataset externo.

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

## Dataset real elegido: IEEE-CIS/Vesta

El conjunto corresponde a una competencia de detección de fraude organizada por IEEE-CIS y proporcionada por Vesta.
La descripción y los archivos se encuentran en la [página oficial de la competencia en Kaggle](https://www.kaggle.com/competitions/ieee-fraud-detection/data).
La licencia de acceso está sujeta a las reglas de la competencia. El usuario debe iniciar sesión y aceptar esas reglas
antes de descargar los archivos; este proyecto no automatiza esa aceptación ni redistribuye los datos.

Descarga los archivos de entrenamiento `train_transaction.csv` y `train_identity.csv` y colócalos en:

```text
data/raw/train_transaction.csv
data/raw/train_identity.csv
```

No uses los archivos `test_*` para evaluación: no contienen la etiqueta pública `isFraud`. La configuración
`configs/ieee_cis.yaml` une las dos tablas por `TransactionID`, conserva todas las filas de transacción y utiliza una
partición cronológica con `TransactionDT`.

Características incluidas en la configuración real:

- Numéricas: `TransactionAmt`, `dist1`, `dist2`, los grupos `C1`–`C14`, `D1`–`D15` y `V1`–`V339`.
- Categóricas: `ProductCD`, `card4`, `card6`, dominios de correo `P_emaildomain`/`R_emaildomain`, `M1`–`M9` y `DeviceType` de la tabla de identidad.
- Etiqueta: `isFraud`.
- Tiempo para ordenar las particiones: `TransactionDT`; no se usa como feature del modelo.

El endpoint generado para este artefacto espera las features seleccionadas, incluidas columnas derivadas de Vesta
(`C*`, `D*`, `V*`). Para una integración real, un servicio de features upstream tendría que calcularlas; esta API no
reconstruye esas variables a partir de datos crudos de tarjeta.

Para entrenar con este conjunto:

1. Colocar ambos CSV bajo `data/raw/` (los datos están excluidos de Git).
2. Ejecutar `nexus-prepare --config configs/ieee_cis.yaml` y revisar el perfil y el conteo de fraudes por partición.
3. Ejecutar `nexus-train --config configs/ieee_cis.yaml`.
4. Para Docker, seguir `doc/04_manuales/02_manual_docker.md`; Compose monta `data/` en modo de sólo lectura.
5. El manifiesto del artefacto define el esquema de `/predict`; la API exige los campos configurados y acepta `null`
   para valores faltantes que el preprocesador pueda imputar.

## Limitaciones de interpretación

Muchas características son anonimizadas o derivadas por Vesta y sus nombres no explican su significado de negocio.
El conjunto es histórico y sus reglas de competencia condicionan su acceso. Los resultados no garantizan desempeño
en transacciones actuales ni en producción. Documenta el hash/versión de los archivos y la licencia efectiva al
preparar el informe académico.
