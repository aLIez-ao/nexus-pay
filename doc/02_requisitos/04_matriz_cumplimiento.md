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
| Desafíos encontrados y solución aplicada | Hay decisiones documentadas sobre desbalance, partición, umbral y generación sintética; ya se definió IEEE-CIS/Vesta como fuente objetivo. | Parcial | Descargar y procesar el conjunto real, narrar desafíos observados y aportar evidencia de las soluciones. |
| Presentar resultados obtenidos | Existen métricas, matrices de confusión y curvas sobre datos sintéticos. | Parcial | Entrenar con IEEE-CIS, indicar metodología/hardware y explicar resultados sin extrapolarlos a pagos actuales. |
| Aportar evidencia visual o audiovisual | Hay figuras generadas y un benchmark; no hay una demostración audiovisual documentada. | Parcial | Seleccionar figuras legibles y preparar una demo o video de respaldo. |
| Conclusiones basadas en análisis y aplicación real | La model card advierte que el prototipo no es productivo. | Pendiente | Concluir sólo lo respaldado por los datos y describir condiciones para una aplicación real sin afirmar validación bancaria. |
| Proponer trabajo futuro | Existe una ruta de trabajo en `../05_reportes/03_trabajo_pendiente.md`. | Cubierto como plan | Resumirla en el informe final y priorizar mejoras justificadas por resultados. |

## Rúbrica de la asignatura

| Rubro y valor | Evidencia actual | Estado | Trabajo necesario |
|---|---|---|---|
| Uso de temas vistos, 4 puntos | Clasificación supervisada, aprendizaje profundo y red neuronal MLP; regresión logística como línea base. Ver `src/fraud_detection/model.py` y `train.py`. | Cubierto técnicamente | Explicar los conceptos en el artículo y presentación, no limitarse a mostrar código. |
| Análisis, razonamiento, trabajo futuro, interpretación y conclusiones, 3 puntos | Se producen métricas, comparación entre modelos, matrices de confusión y advertencia de datos sintéticos en `reports/results.md`; existe una model card. IEEE-CIS/Vesta está elegido pero todavía no descargado. | Parcial | Procesar el conjunto autorizado; analizar errores y límites; justificar el umbral, comparar resultados con literatura y redactar conclusiones y trabajo futuro. |
| Citas y referencias, 0.5 puntos | La propuesta y los reportes actuales no constituyen un artículo con bibliografía citada en el texto. | Pendiente | Añadir fuentes primarias para dataset, modelo, métricas y técnicas; asegurar que cada cita tenga referencia y viceversa. Confirmar si el docente prefiere numeración IEEE o APA: la plantilla es IEEE y la rúbrica enlaza una guía APA. |
| Ortografía, 0.5 puntos | Hay documentación técnica dispersa y una referencia rota en el README original. | Parcial | Revisar ortografía y consistencia terminológica de los documentos finales; corregir todos los enlaces y hacer una revisión final en español. |
| Redacción, 0.5 puntos | README, propuesta y model card describen el prototipo; falta el documento académico final. | Parcial | Redactar con estructura lógica, métodos reproducibles, evidencia, resultados, limitaciones y conclusiones propias. |
| Exposición: máximo 10 minutos y 5 de preguntas, 0.5 puntos | No se encontró una presentación final en el repositorio. | Pendiente | Preparar guion de 10 minutos, reservar cinco minutos para preguntas y ensayar el tiempo. |
| Formato de presentación, 0.5 puntos | No se encontró una presentación final. | Pendiente | Diseñar diapositivas legibles, con gráficos explicativos y evidencia audiovisual o demo estable. |
| Claridad de la presentación, 0.5 puntos | No se encontró una presentación ni un guion de equipo. | Pendiente | Distribuir exposición, explicar sin leer y preparar respuestas sobre datos, métricas, umbral y limitaciones. |

## Requisitos de la plantilla IEEE

La plantilla describe un artículo técnico en Word con dos columnas, tipografía Times New Roman, jerarquía de títulos por numerales romanos y letras, resumen de hasta 150 palabras, palabras clave alfabéticas (máximo 10), figuras y tablas citadas en el texto, referencias numéricas entre corchetes por orden de aparición y entrega adicional en PDF con fuentes incrustadas.

**Estado:** pendiente de producir el artículo final en el formato solicitado. La documentación Markdown de este repositorio no sustituye el archivo Word ni su PDF.

## Cumplimiento técnico de la propuesta

| Requisito técnico | Evidencia | Estado / observación |
|---|---|---|
| Pipeline de datos | `data.py`, `features.py`, `configs/default.yaml` | Disponible; la fuente predeterminada es sintética. |
| MLP, ReLU, Dropout y salida binaria | `model.py` | Implementado con salida logit y sigmoide al predecir; usa `BCEWithLogitsLoss`, forma numéricamente estable de la entropía binaria. |
| Desbalance | `pos_weight` y ponderación de clase; SMOTE no se usa | Implementado; se debe justificar esta elección en el artículo. |
| Métricas y gráficas | `evaluate.py`, archivos bajo `reports/` | Implementado; las métricas existentes son sólo sintéticas; aún falta una corrida con IEEE-CIS. |
| API REST | `api.py`, `schema.py` | Implementada con `/predict` y `/health`. |
| Latencia | `benchmark.py`, `reports/latency.json` | Medida ASGI sin red en el entorno anterior; repetir en Docker y especificar hardware. |
| Despliegue Docker | `Dockerfile`, `compose.yaml` | Configuración creada; la sintaxis de Compose se valida, pero la imagen no pudo construirse porque el daemon de Docker no estaba activo. |

## Riesgos técnicos encontrados

1. En `train.py`, la validación participa en selección de época, calibración de Platt y selección de umbral. Como calibración y umbral usan las mismas observaciones, el umbral puede ser inestable; usar un corte temporal separado o predicciones fuera de muestra.
2. `validate_frame` comprueba columnas y etiqueta, pero no todos los tipos, valores finitos ni rangos de las variables numéricas de CSV; reforzar validación, en especial antes de `log1p`.
3. Sólo se exige un mínimo global de positivos. Revisar que cada partición temporal tenga suficientes positivos y negativos antes de calcular métricas.
4. Los datos sintéticos codifican patrones generados por el propio proyecto y no representan una distribución financiera real. No presentar el PR-AUC reportado como desempeño de producción.
5. Los costos de falsos positivos y negativos y el objetivo de recall están marcados como provisionales en `configs/default.yaml`.
