# Trabajo pendiente y ruta de desarrollo

Este plan prioriza las brechas encontradas en la auditoría. Las tareas no implican que el prototipo esté listo para producción.

## Prioridad 1: validar el despliegue Docker

- Iniciar Docker Desktop o Docker Engine.
- Ejecutar `docker compose up --build -d` y confirmar que el entrenamiento termina y la API queda saludable.
- Enviar una predicción válida y otra inválida, revisar los logs y confirmar que artefactos y reportes persisten en el host.
- Registrar tamaño de imagen, tiempo de construcción y latencia de API dentro del contenedor.

## Prioridad 2: cerrar el método de evaluación

- Descargar `train_transaction.csv` y `train_identity.csv` de IEEE-CIS/Vesta después de aceptar las reglas Kaggle; registrar versión/hash y limitaciones.
- Determinar si la partición debe ser temporal, por usuario/tarjeta o estratificada; evitar que eventos relacionados crucen los cortes.
- Validar tipos, rangos, infinitos, nulos y valores para `log1p`; asegurar suficientes fraudes y no fraudes en cada partición.
- Separar selección de época, calibración y elección del umbral o usar predicciones temporales fuera de muestra.
- Acordar costo de falsos negativos/falsos positivos, recall objetivo y carga tolerable de revisión.
- Reentrenar, evaluar una única vez en test y actualizar la model card con conjunto, versión, configuración, intervalo/variabilidad si aplica y limitaciones.

## Prioridad 3: producir entregables académicos

- Redactar el artículo en Word usando la plantilla IEEE: resumen de máximo 150 palabras, palabras clave, introducción, método, resultados, análisis, conclusiones y referencias.
- Incorporar citas en texto, bibliografía verificable y pies de figuras/tablas. Resolver con el docente la diferencia entre el estilo numerado IEEE de la plantilla y la guía APA enlazada por la rúbrica.
- Revisar ortografía, coherencia, tablas/figuras y exportar PDF con fuentes incrustadas.
- Preparar presentación de 10 minutos más 5 minutos de preguntas, con una demo o video de respaldo. Ensayar sin leer y asignar transiciones entre expositores.

## Prioridad 4: calidad operativa

- Probar Docker en Windows y Linux, además de un flujo de arranque sin artefacto previo.
- Añadir validación semántica de configuración y escritura atómica/versionada del artefacto.
- Medir carga y latencia en la máquina destino. El benchmark ASGI no mide el tiempo de red ni la latencia bajo concurrencia.
- Para cualquier integración real: diseñar autenticación, TLS, límites, logs protegidos, monitoreo de deriva, control de versiones y proceso de revisión humana.

## Registro de commits de código

| Commit | Alcance | Documentación |
|---|---|---|
| `1346daf` | Dockerfile, Compose y exclusiones del contexto de imagen | `doc/` y README quedaron fuera del commit. |
| `971fce5` | Cargador IEEE-CIS/Vesta, configuración, contrato dinámico API y overlay Compose | Código/configuración solamente; `doc/`, README y `.gitignore` quedaron fuera. |

Los cambios de documentación de este avance permanecen en el árbol de trabajo sin commit, igual que el cambio preexistente en `.gitignore`.
