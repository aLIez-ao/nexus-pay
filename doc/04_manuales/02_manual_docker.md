# Manual de despliegue con Docker

## Requisitos

- Docker Desktop con el motor Linux iniciado o Docker Engine en Linux.
- Docker Compose v2.
- Espacio en disco para la imagen de PyTorch y sus dependencias.

La primera ejecución descarga la imagen base y las dependencias fijadas. Luego entrena un modelo sintético, guarda el artefacto y levanta la API.

## Iniciar el sistema

Desde la raíz del repositorio:

```powershell
docker compose up --build -d
docker compose ps
docker compose logs -f api
```

Compose construye `nexus-pay:local`, ejecuta `model-trainer` y sólo después inicia `api`. El entrenamiento predeterminado crea el modelo sintético bajo `artifacts/latest/`; los reportes aparecen en `reports/`.

## Usar IEEE-CIS/Vesta

Descarga manualmente `train_transaction.csv` y `train_identity.csv` desde la [competencia oficial de Kaggle](https://www.kaggle.com/competitions/ieee-fraud-detection/data) después de aceptar sus reglas. Colócalos en `data/raw/` y ejecuta Compose con la configuración específica:

```powershell
docker compose -f compose.yaml -f compose.ieee-cis.yaml up --build -d
docker compose -f compose.yaml -f compose.ieee-cis.yaml ps
```

Esta configuración monta los CSV del host en sólo lectura, une las tablas mediante `TransactionID`, entrena con
`TransactionDT` para mantener el orden temporal y publica el artefacto en `artifacts/ieee_cis/`. Revisa primero
`data/README.md` para conocer las columnas seleccionadas y las restricciones de los archivos. La primera construcción
y entrenamiento con el conjunto completo puede tardar y consumir bastante memoria. El contrato de `/predict` contiene
las features seleccionadas de Vesta; no es un formulario de datos crudos ni calcula las features derivadas por sí mismo.

La API se publica en `127.0.0.1:8000` por defecto. Comprobar el servicio:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

La documentación interactiva está en `http://127.0.0.1:8000/docs`.

## Probar una predicción en PowerShell

```powershell
$body = @{
  amount = 1250.5
  elapsed_seconds = 42
  n_tx_24h = 6
  avg_amount_30d = 310
  distance_from_home_km = 820
  hour_of_day = 3
  terminal_type = 'online'
  country = 'OTHER'
} | ConvertTo-Json

Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType 'application/json' -Body $body
```

## Confirmar un fraude

El modelo IEEE-CIS guarda cada transacción evaluada y aprende de los fraudes confirmados de cada cliente (cuentan 30 días
después). Para confirmar uno, usa el `transaction_id` que devolvió `/predict`:

```powershell
$fb = @{ transaction_id = '2987000'; is_fraud = $true } | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/feedback -Method Post -ContentType 'application/json' -Body $fb
```

La base de historial vive en el volumen `history` de Docker. `docker compose down` la conserva; `docker compose down -v`
la borra y la API vuelve a iniciarla con la copia del artefacto.

## Entrenar de nuevo

Después de cambiar configuración o código del modelo:

```powershell
docker compose run --rm model-trainer nexus-train --config /app/configs/default.yaml
docker compose restart api
```

`docker compose up` no vuelve a entrenar si ya hay un artefacto utilizable de la misma `model_version`; por eso el comando anterior indica el entrenamiento explícitamente.

Con IEEE-CIS/Vesta, conserva el archivo overlay para que el entrenamiento y la API usen el mismo artefacto:

```powershell
docker compose -f compose.yaml -f compose.ieee-cis.yaml run --rm model-trainer nexus-train --config /app/configs/ieee_cis.yaml
docker compose -f compose.yaml -f compose.ieee-cis.yaml restart api
```

La API lee el artefacto al iniciar; por eso hay que reiniciarla para cargar el artefacto nuevo. Si se cambia `configs/default.yaml`, reconstruir antes de entrenar:

```powershell
docker compose build
docker compose run --rm model-trainer nexus-train --config /app/configs/default.yaml
docker compose restart api
```

Para entrenar con un CSV local, ajusta `data.source`, `data.csv_path`, etiqueta, timestamp y características en `configs/default.yaml`. El archivo debe existir dentro del contenedor; agrega un montaje de sólo lectura como `./data:/app/data:ro` al servicio `model-trainer` y usa una ruta de contenedor, por ejemplo `/app/data/transactions.csv`. El esquema de la API también debe corresponder con las características elegidas. El archivo de datos no se copia a la imagen.

## Detener y limpiar contenedores

```powershell
docker compose down
```

Los montajes guardan el modelo y los reportes en el directorio del proyecto. `docker compose down` no los elimina.

## Publicar en una red

La configuración limita el puerto a loopback. Para exponerlo en una red controlada, configurar `NEXUSPAY_BIND_ADDRESS=0.0.0.0` en un archivo `.env` local y recrear el servicio. No exponer esta API directamente a Internet: el prototipo sólo ofrece una llave opcional (`NEXUSPAY_API_KEY`) y no implementa TLS, límites de tasa ni controles de producción.

## Diagnóstico

- `api` no inicia: revisar `docker compose logs model-trainer`; la API depende de que el entrenamiento finalice correctamente.
- `/health` devuelve 503: comprobar que existen `artifacts/latest/manifest.json`, `model.pt`, `preprocessor.joblib` y `calibrator.joblib`.
- Puerto ocupado: cambiar el puerto host en `compose.yaml` y volver a crear el servicio.
- No se puede conectar al daemon: iniciar Docker Desktop/Docker Engine y repetir los comandos.
- La imagen no contiene datos locales: `.dockerignore` excluye los datos, artefactos y reportes. Compose monta el artefacto y reportes en tiempo de ejecución.
