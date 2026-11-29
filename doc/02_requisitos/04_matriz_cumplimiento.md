# Matriz de cumplimiento de requisitos

## Fuentes evaluadas

- [Rúbrica del proyecto final](01_rubrica_proyecto_final.pdf), Aprendizaje Automático, semestre 2027-1.
- [Plantilla IEEE](02_plantilla_ieee.docx), formato de artículo técnico en Word.
- [Requisitos del informe escrito](03_requisitos_del_informe.txt).
- [Propuesta del proyecto](../01_proyecto/01_propuesta_proyecto.md) y [plan de desarrollo](../01_proyecto/03_plan_desarrollo.md).

La matriz identifica evidencia actual y brechas. No asigna una calificación: ésta depende de la evaluación docente y de los entregables finales.

## Requisitos específicos del informe

| Requisito | Evidencia actual | Estado | Trabajo necesario |
|---|---|---|---|
| Describir el problema y su relevancia | La propuesta describe detección preventiva de fraude y su motivación. | Parcial | Escribir el contexto con fuentes verificables y delimitar el alcance académico. |
| Explicar herramientas y técnicas | El código usa Python, PyTorch, Scikit-learn, FastAPI, MLP y regresión logística. | Parcial | Justificar elecciones y explicar su función dentro del método. |
| Desafíos encontrados y solución aplicada | IEEE-CIS/Vesta está cargado localmente; hay particiones temporales, división de validation, árboles e historial con demora. | Parcial | Registrar versión/hash y condiciones de acceso; explicar el retraso de etiquetas, datos faltantes y el supuesto de tratar observaciones sin feedback como legítimas. |
| Presentar resultados obtenidos | El [resumen IEEE-CIS](../05_reportes/04_resultados_ieee_cis.md) recoge métricas, particiones y límites; los detalles locales están en `reports/ieee_cis/`. El artículo final no está en el árbol actual. | Parcial | Redactar el artículo a partir de esta corrida, describir máquina y reproducibilidad, e interpretar resultados sin extrapolarlos a pagos actuales. |
| Aportar evidencia visual o audiovisual | Hay figuras generadas y un benchmark; no hay una demostración audiovisual documentada. | Parcial | Seleccionar figuras legibles y preparar una demo o video de respaldo. |
| Conclusiones basadas en análisis y aplicación real | La model card advierte que el prototipo no es productivo. | Pendiente | Concluir sólo lo respaldado por los datos y describir condiciones para una aplicación real sin afirmar validación bancaria. |
| Proponer trabajo futuro | Existe una ruta de trabajo en `../05_reportes/03_trabajo_pendiente.md`. | Cubierto como plan | Resumirla en el informe final y priorizar mejoras justificadas por resultados. |

## Rúbrica de la asignatura

| Rubro y valor | Evidencia actual | Estado | Trabajo necesario |
|---|---|---|---|
| Uso de temas vistos, 4 puntos | Clasificación supervisada, MLP, regresión logística y árboles potenciados. Ver `model.py`, `tree.py` y `train.py`. | Cubierto técnicamente | Explicar conceptos, decisiones e interpretación en el artículo y presentación. |
| Análisis, razonamiento, trabajo futuro, interpretación y conclusiones, 3 puntos | Hay métricas y comparación real IEEE-CIS en `reports/ieee_cis/` y una model card; falta el artículo final. | Parcial | Analizar diferencias entre árboles con/sin historial, reconocer consultas previas a test, justificar umbral y supuestos, y redactar conclusiones y trabajo futuro. |
| Citas y referencias, 0.5 puntos | La matriz y la documentación incluyen enlaces al dataset; falta el artículo académico con citas en texto y bibliografía completa. | Pendiente | Añadir fuentes primarias para dataset, modelo, métricas y técnicas; verificar DOI y orden de cita. Confirmar si el docente prefiere numeración IEEE o APA. |
| Ortografía, 0.5 puntos | Hay documentación técnica dispersa y una referencia rota en el README original. | Parcial | Revisar ortografía y consistencia terminológica de los documentos finales; corregir todos los enlaces y hacer una revisión final en español. |
| Redacción, 0.5 puntos | README, propuesta y model card describen el prototipo; falta el documento académico final. | Parcial | Redactar con estructura lógica, métodos reproducibles, evidencia, resultados, limitaciones y conclusiones propias. |
| Exposición: máximo 10 minutos y 5 de preguntas, 0.5 puntos | No se encontró una presentación final en el repositorio. | Pendiente | Preparar guion de 10 minutos, reservar cinco minutos para preguntas y ensayar el tiempo. |
| Formato de presentación, 0.5 puntos | No se encontró una presentación final. | Pendiente | Diseñar diapositivas legibles, con gráficos explicativos y evidencia audiovisual o demo estable. |
| Claridad de la presentación, 0.5 puntos | No se encontró una presentación ni un guion de equipo. | Pendiente | Distribuir exposición, explicar sin leer y preparar respuestas sobre datos, métricas, umbral y limitaciones. |

## Requisitos de la plantilla IEEE

La plantilla describe un artículo técnico en Word con dos columnas, tipografía Times New Roman, jerarquía de títulos por numerales romanos y letras, resumen de hasta 150 palabras, palabras clave alfabéticas (máximo 10), figuras y tablas citadas en el texto, referencias numéricas entre corchetes por orden de aparición y entrega adicional en PDF con fuentes incrustadas.

**Estado:** no hay un artículo final Word/PDF en el árbol actual. Hay que redactarlo con la plantilla, revisar visualmente el formato, referencias, figuras, tablas y datos declarados. La documentación Markdown no sustituye la entrega final.

## Cumplimiento técnico de la propuesta

| Requisito técnico | Evidencia | Estado / observación |
|---|---|---|
| Pipeline de datos | `data.py`, `features.py`, `configs/default.yaml` | Disponible; la fuente predeterminada es sintética. |
| MLP, ReLU, Dropout y salida binaria | `model.py` | Implementado con salida logit y sigmoide al predecir; usa `BCEWithLogitsLoss`, forma numéricamente estable de la entropía binaria. |
| Desbalance | `pos_weight` y ponderación de clase; SMOTE no se usa | Implementado; se debe justificar esta elección en el artículo. |
| Métricas y gráficas | `evaluate.py`, archivos bajo `reports/ieee_cis/` | Implementado; métricas reales históricas para IEEE-CIS disponibles, con una semilla y limitaciones documentadas. |
| API REST | `api.py`, `schema.py` | Implementada con `/predict`, `/feedback` y `/health`; llave de API opcional. |
| Latencia | `benchmark.py`, `reports/latency.json` | Medida ASGI sin red en el entorno anterior; repetir en Docker y especificar hardware. |
| Despliegue Docker | `Dockerfile`, `compose.yaml` | Configuración creada; la sintaxis de Compose se valida, pero la imagen no pudo construirse porque el daemon de Docker no estaba activo. |

## Riesgos técnicos encontrados

1. La prueba IEEE-CIS se consultó al diagnosticar versiones previas y rangos; no es una muestra final totalmente independiente.
2. El modelo con historial trata las transacciones que no recibieron feedback como legítimas al madurar el plazo; en operación real debe medirse cuánto falta de feedback sesga las tasas.
3. El objetivo de recall y costos siguen siendo provisionales; acordarlos con quien opera la revisión manual.
4. La autenticación es opcional y no hay TLS, límites de tasa ni monitoreo de deriva; mantenerlo en loopback para uso académico.
