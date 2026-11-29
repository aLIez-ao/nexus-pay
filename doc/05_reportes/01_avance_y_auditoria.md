# Revisión del proyecto y avance

**Fecha:** 28 de noviembre de 2026
**Alcance:** código, configuración IEEE-CIS/Vesta, despliegue Docker, documentación y artefactos locales.

## Estado observado

El repositorio tiene dos flujos: una demostración sintética con regresión logística y MLP, y una configuración IEEE-CIS/Vesta que sirve árboles potenciados con historial de fraude retrasado. Los CSV están presentes sólo en el entorno local y no se versionan. Los artefactos y reportes ignorados registran una ejecución IEEE-CIS `0.4.0-ieee-cis` sobre 590,540 transacciones.

## Resultado IEEE-CIS registrado

La partición temporal reportada contiene 413,378 filas de entrenamiento, 88,581 de validación y 88,581 de prueba. El modelo servido es `HistGradientBoostingClassifier` con calibración de Platt e historial de 30 días. En prueba se reportan PR-AUC 0.657, ROC-AUC 0.935, precisión 0.862, recall 0.474 y tasa de alertas 1.91 %. El recall de prueba queda bajo el objetivo provisional de 0.50, por lo que ese objetivo no se alcanzó fuera de validación.

Estos resultados son del conjunto histórico y una sola configuración/semilla. Los registros también documentan consultas previas a prueba durante versiones anteriores; la prueba no debe presentarse como una estimación totalmente independiente. El efecto del historial puede estar amplificado por las reglas de etiquetado de Vesta. En servicio, las transacciones sin feedback se cuentan como legítimas después de la demora configurada.

## Cambios de esta revisión

- Se quitó el registro conversacional y la ruta local de una máquina del reporte; quedó como resumen factual del avance inicial.
- Se normalizó el registro histórico y se revisaron las propiedades y el texto extraíble de los tres Word/PDF.
- Se documentaron los módulos `tree.py` e `history.py`, la autenticación opcional, `/feedback`, los controles de rango y el flujo Docker con reutilización de artefactos.
- Se corrigió el caso de una solicitud con tiempo nulo cuando el modelo requiere historial; también se incluye la columna temporal en el control de rango.
- Se encontraron tres borradores Word/PDF del artículo. La matriz ahora los marca como borradores que requieren revisión, no como entrega final.

## Comprobaciones

- `python -m compileall -q src/fraud_detection`: correcto.
- `docker compose config --quiet` y el overlay IEEE-CIS: correctos.
- No se ejecutó la suite automatizada durante esta revisión.
- No se construyó ni levantó la imagen Docker en este avance.
- El contenido de `data/raw/`, `artifacts/` y `reports/` se inspeccionó localmente; esos archivos no forman parte de los commits.

## Pendientes principales

1. Resolver las referencias históricas de commits después de limpiar la historia local de rastros.
2. Reproducir el entrenamiento IEEE-CIS y confirmar el artículo elegido contra los reportes vigentes.
3. Acordar costos operativos y explicar por qué el recall de prueba quedó bajo el objetivo.
4. Construir y validar Docker con una predicción, un cuerpo inválido y el flujo `/feedback`.
5. Revisar el artículo final visualmente, validar referencias y registrar versión/hash de los CSV.
