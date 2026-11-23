# Reporte de avance y auditoría

**Fecha:** 23 de noviembre de 2026
**Alcance:** revisión del repositorio, requisitos académicos y preparación para Docker.

## Estado observado

El repositorio ya contiene un flujo funcional de prototipo: generación/carga de datos, transformación de variables, regresión logística de referencia, MLP, calibración, selección de umbral, reportes, artefacto versionado y API FastAPI. Los resultados disponibles se generaron con datos sintéticos, por lo que sólo muestran que el flujo puede ejecutarse; no prueban desempeño sobre fraude real.

## Cambios realizados en este avance

- Se agregaron `Dockerfile`, `.dockerignore` y `compose.yaml`. Compose entrena el modelo sintético y luego inicia la API, conserva artefactos/reportes en el espacio del proyecto y verifica disponibilidad con `/health`.
- Se reorganizó la documentación en carpetas numeradas: proyecto, requisitos, arquitectura, manuales y reportes. Se conservaron los dos documentos académicos fuente.
- Se creó un manual Docker y un manual de usuario, además de una explicación archivo por archivo del código y del flujo de interacción.
- Se preparó la matriz de requisitos con brechas frente a la rúbrica y a la plantilla IEEE.
- Tras la elección de IEEE-CIS/Vesta, se añadió `configs/ieee_cis.yaml`, lectura selectiva de columnas, unión uno a uno por `TransactionID`, corte temporal que mantiene juntos los eventos con igual `TransactionDT`, contrato API/OpenAPI desde el manifiesto y el overlay `compose.ieee-cis.yaml`. Sólo `TransactionAmt` usa `log1p`; los CSV siguen pendientes de descarga manual.
- Se creó el commit de código `1346daf` (`Add Docker Compose deployment`) sólo con `Dockerfile`, `.dockerignore` y `compose.yaml`. Los cambios de `doc/`, README y `.gitignore` se dejaron fuera del commit.
- Se creó el commit de código `971fce5` (`Add IEEE-CIS dataset pipeline`) con el cargador, la configuración IEEE-CIS y el contrato dinámico de API. Se excluyeron documentación, README, `.gitignore` y la modificación preexistente de `configs/default.yaml`.
- Durante este trabajo apareció una modificación de una línea en `configs/default.yaml`; no la hice ni la incluí en el commit, y la conservé intacta.

## Verificación realizada

- `docker compose config --quiet` y la configuración combinada IEEE-CIS: correctas; Compose resolvió servicios, comandos, dependencias, montajes, puerto y healthcheck.
- `python -m compileall -q src/fraud_detection`: correcto. No se ejecutaron pruebas unitarias.
- `git diff --cached --check`: correcto antes del commit `971fce5`.
- Enlaces Markdown relativos del README y de `doc/`: comprobados y resueltos.
- No fue posible construir o iniciar la imagen: el cliente Docker existe, pero el daemon no estaba activo (`dockerDesktopLinuxEngine` no disponible en esta sesión).
- Los archivos Kaggle todavía no están en `data/raw/`; no se ejecutó entrenamiento real ni benchmark con IEEE-CIS. El Python del host tampoco tiene PyYAML, así que no pude ejecutar el cargador del YAML aquí.
- La rúbrica PDF se revisó en sus dos páginas. El DOCX IEEE se inspeccionó por extracción de texto; la renderización visual no estuvo disponible porque el entorno no encontró `soffice.exe`.

## Hallazgos principales

1. La selección de época, calibración y umbral se apoya en la misma partición de validación; conviene reservar datos para calibración/umbral o generar scores fuera de muestra.
2. La validación de tipos, infinitos, unión y valores negativos en columnas `log1p` quedó implementada; falta contrastar distribuciones y nulos con los CSV reales.
3. El entrenamiento comprueba ambas clases en cada partición; aún hay que confirmar que el corte temporal tenga suficientes fraudes por segmento.
4. El análisis académico actual es parcial y depende de datos sintéticos; la comparación reportada no puede interpretarse como capacidad real antifraude.
5. No hay artículo final con referencias/citas ni presentación final en los archivos inspeccionados.

La evidencia y los criterios detallados están en la [matriz de cumplimiento](../02_requisitos/04_matriz_cumplimiento.md).
