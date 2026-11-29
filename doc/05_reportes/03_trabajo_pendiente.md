# Trabajo pendiente

El proyecto ya contiene configuración, datos locales, modelo, API y borradores académicos. Las tareas siguientes cierran reproducibilidad y entrega; los resultados no validan una integración bancaria.

## Prioridad 1: reproducir y cerrar evaluación

- Registrar licencia aceptada, versión y hash de `train_transaction.csv` y `train_identity.csv`; mantener los archivos fuera de Git.
- Repetir la preparación y el entrenamiento de IEEE-CIS con la configuración seleccionada y guardar la salida de forma identificable.
- Conciliar métricas del artefacto vigente con el Word/PDF que se elija. No usar las versiones antiguas de métricas como resultado final.
- Explicar que el recall de prueba registrado (0.474) quedó por debajo del objetivo provisional (0.50), revisar el umbral y documentar costos y volumen de revisión con el equipo.
- Cuantificar el efecto de feedback tardío y de transacciones sin etiqueta, que actualmente se tratan como legítimas después de la demora.
- Reportar variabilidad entre semillas o intervalos que contemplen agrupación por cliente, además de las limitaciones por haber inspeccionado la prueba en iteraciones previas.

## Prioridad 2: validar despliegue

- Construir y levantar Docker en el entorno destino; confirmar que el entrenador reutiliza o crea el artefacto correcto y que la API queda saludable.
- Verificar `/predict` con datos válidos, campos temporales ausentes, valores extremos y cuerpos inválidos.
- Probar `/feedback` con llave ausente/incorrecta/correcta, ID desconocido y confirmación válida; revisar persistencia de SQLite tras reiniciar.
- Medir latencia, consumo de memoria y permisos de los volúmenes en la máquina destino.

## Prioridad 3: cerrar artículo y exposición

- Elegir entre los tres borradores en `../06_articulo/` y verificar que métodos, cifras, umbrales y figuras correspondan a la ejecución final.
- Renderizar el Word a PDF, revisar visualmente dos columnas, resumen, palabras clave, tablas, figuras, pies y referencias.
- Verificar fuentes primarias y DOI cuando existan; confirmar con el docente el estilo IEEE/APA requerido.
- Preparar una exposición de 10 minutos y reservar cinco minutos para preguntas; ensayar con la demo como respaldo.

## Prioridad 4: operación responsable

- Acordar autenticación obligatoria, TLS, límites de tasa y manejo de llaves antes de exponer la API fuera de loopback.
- Definir retención, control de acceso y auditoría del historial de transacciones y feedback.
- Añadir monitoreo de deriva, revisión humana, rollback del artefacto y proceso de reentrenamiento antes de cualquier uso operativo.

## Criterios de cierre

- Artículo y métricas coinciden con la configuración/artefacto entregados.
- Docker funciona desde un arranque limpio y los endpoints se validan en el entorno final.
- Documentación indica datos, versión, limitaciones, costos, umbral y responsable del feedback.

## Registro de avances

Cada avance de código, despliegue, documentación y limpieza del registro quedó en un commit local independiente. La lista vigente se consulta con `git log --oneline`.
