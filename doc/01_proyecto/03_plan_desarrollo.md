# Plan de desarrollo: motor de detección de fraude financiero

## 1. Propósito y alcance

Construir un prototipo académico reproducible que reciba una transacción, calcule su probabilidad de fraude y devuelva una decisión explicable a través de una API REST. El sistema debe cubrir el flujo completo de datos, entrenamiento, evaluación, publicación del artefacto y servicio de inferencia.

El prototipo no autorizará ni rechazará pagos reales. Para una integración bancaria real harían falta controles de seguridad, privacidad, disponibilidad, monitoreo y cumplimiento normativo que quedan fuera de esta primera entrega.

### Objetivos

- Comparar una red neuronal MLP con una línea base sencilla para comprobar si aporta valor.
- Tratar el desbalance de clases sin contaminar validación ni prueba.
- Elegir el umbral de decisión atendiendo tanto a la detección de fraude como a los falsos positivos.
- Servir inferencias con contrato JSON estable y medir su latencia.
- Entregar código, modelo, resultados y pasos de ejecución que otra persona pueda reproducir.

### Fuera de alcance

- Conectar con redes de pago, bancos o datos personales reales.
- Aprendizaje en línea o reentrenamiento automático en producción.
- Prometer detección de todos los fraudes o una latencia productiva sin medirla en el entorno objetivo.

## 2. Criterios de éxito

El proyecto se considera completo cuando:

1. Un comando documentado prepara los datos y genera conjuntos de entrenamiento, validación y prueba reproducibles.
2. El pipeline guarda junto al modelo todo el preprocesamiento necesario para que entrenamiento e inferencia apliquen las mismas transformaciones.
3. Se comparan al menos una línea base (regresión logística) y el MLP sobre los mismos cortes de datos.
4. El informe presenta PR-AUC, ROC-AUC, precisión, recall, F1, matriz de confusión y resultados para el umbral elegido. Se reporta además el porcentaje de transacciones marcadas como sospechosas.
5. La API valida entradas, devuelve una probabilidad y una decisión, y responde con errores claros ante datos inválidos.
6. Se mide la latencia de inferencia (p50 y p95), indicando máquina, tamaño de lote y si se incluye el tiempo de red.
7. El README permite instalar, entrenar, evaluar y levantar el servicio desde un entorno limpio.

Los valores objetivo de recall, falsos positivos y latencia deben definirse después de inspeccionar el dataset y acordar el costo relativo de cada tipo de error. No se fijan cifras arbitrarias antes de contar con esa información.

## 3. Decisiones técnicas iniciales

- **Lenguaje:** Python 3.10 o superior.
- **Modelo principal:** MLP de clasificación binaria con TensorFlow/Keras o PyTorch. Elegir uno al inicio y evitar mantener dos implementaciones.
- **Línea base:** regresión logística de Scikit-learn con ponderación de clases.
- **Datos:** comenzar con un conjunto público autorizado para uso académico, documentando fuente, licencia, campos y limitaciones. No subir datasets ni datos sensibles al repositorio.
- **Procesamiento:** Pandas y NumPy; Scikit-learn para particiones, métricas y transformaciones.
- **API:** FastAPI con Pydantic para el contrato y validación del JSON.
- **Artefacto:** guardar en una carpeta de ejecución local, fuera de Git si es grande; versionar el código, configuración, métricas y manifiesto del modelo.
- **Reproducibilidad:** fijar semillas, dependencias y configuración; registrar fecha, versión de datos, parámetros y umbral.

### Nota sobre el desbalance

SMOTE no se aplicará antes de dividir los datos ni sobre validación o prueba. Primero se crearán las particiones; cualquier remuestreo se ajustará únicamente dentro del conjunto de entrenamiento (idealmente dentro de cada fold de validación cruzada). Se comparará con `class_weight` o ponderación equivalente, ya que SMOTE puede ser inadecuado para variables categóricas o datos temporales. Si el dataset tiene orden temporal, la partición debe respetarlo y no usar una división aleatoria que permita aprender del futuro.

## 4. Flujo funcional

```text
Datos originales
    -> perfilado y validación
    -> partición sin fuga de información
    -> preprocesamiento ajustado con entrenamiento
    -> línea base y MLP
    -> selección de umbral en validación
    -> evaluación final en prueba
    -> artefacto versionado
    -> API /predict
    -> medición y documentación
```

La API debe cargar el artefacto una sola vez al iniciar. Cada solicitud valida el esquema, transforma las variables con el pipeline guardado y devuelve `fraud_probability`, `decision` y el `model_version`. La respuesta no debe presentar la probabilidad como certeza.

## 5. Fases de trabajo

### Fase 0 — Definición y preparación

**Actividades**

- Acordar qué significa una transacción fraudulenta, qué unidad representa una fila y qué decisión se espera del prototipo.
- Confirmar acceso y reglas de uso del dataset elegido IEEE-CIS/Vesta, disponibilidad de la etiqueta, diccionario de datos y posibles variables sensibles.
- Definir las métricas primarias y el costo operacional de falsos negativos frente a falsos positivos.
- Crear entorno, dependencias fijadas, estructura inicial y convenciones de configuración.

**Entregables**

- README inicial con alcance y requisitos.
- `data/README.md` con fuente e instrucciones, sin incluir los datos si su licencia o tamaño no lo permiten.
- Configuración reproducible y decisión documentada sobre framework.

**Aceptación**: otra persona puede preparar el entorno y sabe de dónde provienen los datos y qué representa cada campo.

### Fase 1 — Perfilado, limpieza y particiones

**Actividades**

- Revisar dimensiones, tipos, valores faltantes, duplicados, rangos, distribución de etiqueta y cardinalidad de categorías.
- Identificar columnas que filtren la etiqueta, identificadores sin valor predictivo o variables que no estarán disponibles al momento de inferencia.
- Definir partición train/validation/test. Si hay tiempo o secuencia de eventos, usar un corte temporal; si no, usar partición estratificada y documentar la limitación.
- Ajustar imputación, escalado y codificación sólo con train; guardar estas operaciones dentro de un pipeline.
- Registrar proporción de fraude en cada partición y comprobar que no se mezclan entidades o periodos cuando eso produciría fuga.

**Entregables**: análisis exploratorio reproducible, reporte de calidad, particiones/versiones y pipeline de preprocesamiento.

**Aceptación**: entrenamiento y evaluación no comparten información derivada de validación o prueba; la transformación se puede reutilizar en inferencia.

### Fase 2 — Línea base y experimento MLP

**Actividades**

- Crear una línea base de regresión logística ponderada para establecer una referencia interpretable.
- Entrenar un MLP inicialmente pequeño: entrada según variables procesadas, una o dos capas densas con ReLU, regularización moderada y salida sigmoide.
- Usar entropía cruzada binaria y Adam como configuración inicial; añadir parada temprana basada en validación.
- Comparar pesos de clase con remuestreo sólo si la estructura del dataset lo permite. Documentar por qué se conserva o descarta SMOTE.
- Controlar semillas, hiperparámetros y duración de entrenamiento; guardar curvas de aprendizaje.

**Entregables**: scripts/notebooks de entrenamiento reproducibles, configuración de experimentos y pesos del mejor modelo según criterio predefinido.

**Aceptación**: ambos modelos se evalúan con idénticas particiones y el informe deja claro el criterio para seleccionar el MLP.

### Fase 3 — Umbral, evaluación y análisis de errores

**Actividades**

- Calcular PR-AUC y ROC-AUC, junto con precisión, recall y F1. En clases muy desbalanceadas, destacar PR-AUC y la matriz de confusión.
- Seleccionar el umbral exclusivamente con validación, usando el objetivo acordado (por ejemplo, mínimo recall requerido con límite de falsos positivos, o costo ponderado).
- Congelar configuración y umbral, y ejecutar una evaluación final única sobre test.
- Examinar falsos negativos y falsos positivos por segmento disponible, sin exponer datos personales.
- Verificar calibración de probabilidades; si se calibra, ajustar el calibrador sólo con datos de validación apropiados.
- Registrar tasa de alertas para comunicar carga operativa aproximada.

**Entregables**: informe con métricas, curvas PR/ROC, matriz de confusión, análisis de errores, umbral elegido y limitaciones.

**Aceptación**: las cifras de prueba no se usan para volver a ajustar modelo o umbral; el informe identifica claramente datos y configuración usados.

### Fase 4 — Empaquetado del modelo y API

**Actividades**

- Guardar modelo, preprocesador, esquema de características, umbral y metadatos como una unidad versionada.
- Definir `POST /predict` con campos esperados, restricciones, ejemplos y formato de errores.
- Devolver probabilidad, decisión (`legitimate`/`review` o `fraud` según la política acordada) y versión del modelo.
- Añadir `GET /health` para disponibilidad y carga correcta del artefacto; evitar incluir datos sensibles en logs.
- Cargar artefactos al inicio, validar incompatibilidad de versiones y manejar excepciones sin filtrar detalles internos.
- Empaquetar la aplicación en una imagen Docker y definir Compose para ejecutar entrenamiento, persistir el artefacto y arrancar la API después de que el entrenamiento concluya.

**Entregables**: aplicación FastAPI, esquema de petición/respuesta, imagen Docker, `compose.yaml` y guía de ejecución local/contenedor.

**Aceptación**: una petición válida produce respuesta consistente con el pipeline offline; entradas ausentes o mal tipadas reciben error 4xx legible. Compose espera que el entrenamiento termine, conserva el artefacto y deja la API saludable.

### Fase 5 — Verificación, documentación y demostración

**Actividades**

- Preparar verificaciones automatizadas para transformaciones, contrato de API, carga del modelo, casos válidos e inválidos y coherencia básica de predicciones.
- Medir latencia p50/p95 con calentamiento y concurrencia declarada; separar inferencia de red cuando sea posible.
- Documentar decisiones, limitaciones, reproducibilidad, estructura, comandos, ejemplos JSON y resultados.
- Preparar una demostración con ejemplos sintéticos o anonimizados y gráficos generados desde las métricas.

**Entregables**: documentación final, reporte de desempeño y demo funcional.

**Aceptación**: el flujo completo puede repetirse desde los comandos documentados y la demo no depende de datos privados.

## 6. Estructura sugerida del repositorio

```text
.
├── README.md
├── Dockerfile
├── compose.yaml
├── pyproject.toml
├── requirements.lock
├── configs/
│   └── default.yaml
├── data/
│   └── README.md                # instrucciones y diccionario; datos ignorados por Git
├── notebooks/
│   └── 01_exploracion.ipynb
├── doc/
│   ├── 00_indice.md
│   ├── 01_proyecto/
│   ├── 02_requisitos/
│   ├── 03_arquitectura/
│   ├── 04_manuales/
│   └── 05_reportes/
├── src/
│   └── fraud_detection/
│       ├── data.py
│       ├── features.py
│       ├── model.py
│       ├── calibration.py
│       ├── evaluate.py
│       ├── train.py
│       ├── artifacts.py
│       ├── api.py
│       ├── schema.py
│       ├── config.py
│       └── benchmark.py
├── reports/
│   ├── figures/
│   └── model_card.md
└── tests/
    ├── test_features.py
    ├── test_api.py
    └── test_artifact.py
```

Los notebooks se reservan para exploración y comunicación. El flujo oficial de entrenamiento y evaluación debe residir en módulos ejecutables para facilitar su repetición. El directorio de datos crudos, secretos y artefactos pesados debe estar excluido de Git y del contexto de construcción de Docker. `doc/` agrupa los documentos del proyecto por tema y orden.

## 7. Contrato inicial de la API

La lista definitiva de características dependerá del dataset. El contrato se generará a partir de un esquema explícito y versionado; no se aceptarán columnas arbitrarias sin validación.

**Petición ilustrativa**

```json
{
  "amount": 1250.50,
  "elapsed_seconds": 42.0,
  "feature_a": 0.18,
  "feature_b": 3.0
}
```

**Respuesta ilustrativa**

```json
{
  "fraud_probability": 0.07,
  "decision": "legitimate",
  "model_version": "0.1.0"
}
```

Los nombres son ejemplos, no un esquema final. Se sustituirán por columnas reales y permitidas del dataset seleccionado. La decisión se derivará del umbral guardado en el artefacto.

## 8. Calendario sugerido

Plan de seis semanas de trabajo, ajustable al tamaño del equipo y al calendario académico:

| Semana | Enfoque | Hito |
|---|---|---|
| 1 | Alcance, dataset, entorno y esquema | Dataset y criterios acordados |
| 2 | Perfilado, calidad y particiones | Datos listos sin fuga conocida |
| 3 | Pipeline y línea base | Referencia cuantitativa reproducible |
| 4 | MLP y experimentos de desbalance | Modelo candidato y comparación |
| 5 | Umbral, evaluación y reporte | Resultados de prueba congelados |
| 6 | API, verificación, documentación y demo | Prototipo reproducible entregado |

## 9. Riesgos y mitigaciones

| Riesgo | Mitigación |
|---|---|
| Desbalance extremo produce accuracy engañosa | Priorizar PR-AUC, recall, precisión, matriz de confusión y tasa de alertas. |
| Fuga de información entre particiones | Separar antes de ajustar transformaciones o balanceo; respetar tiempo y grupos cuando corresponda. |
| SMOTE crea ejemplos no realistas | Comparar con pesos de clase y usar remuestreo sólo dentro de train/folds. |
| Umbral elegido no representa el costo real | Acordar el objetivo operacional y presentar curvas de compromiso; no tratar 0.5 como umbral automático. |
| Cambio de distribución o degradación | Documentar población de referencia y proponer monitoreo de métricas y reentrenamiento como trabajo futuro. |
| API tarda más de lo esperado | Medir en el hardware definido, cargar modelo una vez y optimizar sólo después de identificar el cuello de botella. |
| Privacidad o licencia del conjunto | Usar fuente autorizada, minimizar datos, omitir secretos y datos crudos del repositorio. |

## 10. Entregables finales

1. Código fuente del pipeline de datos, entrenamiento, evaluación y API.
2. Modelo empaquetado con preprocesamiento, umbral y metadatos de versión.
3. Informe de desempeño con métricas, matriz de confusión, curvas y latencia.
4. API REST funcional con documentación OpenAPI generada por FastAPI.
5. README con instalación, reproducción, ejecución de la API y ejemplos.
6. Registro de limitaciones, decisiones y riesgos del prototipo.

## 11. Decisiones y pendientes del equipo

Antes de comenzar el modelado, cerrar estas decisiones en el README o en `configs/default.yaml`:

- **Dataset elegido:** IEEE-CIS/Vesta. Falta descargar los CSV después de aceptar las reglas Kaggle y registrar la versión/hash de los archivos.
- Framework neuronal (TensorFlow/Keras o PyTorch).
- Partición aleatoria, temporal o por grupo, según la semántica de los datos.
- Métrica/objetivo primario y costo relativo de errores.
- Umbral y significado de la respuesta de revisión o bloqueo.
- Entorno donde se medirá latencia y recursos disponibles.
