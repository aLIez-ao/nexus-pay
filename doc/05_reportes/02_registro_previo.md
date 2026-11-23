Voy a construir el repositorio `nexus-pay` siguiendo tu plan de desarrollo y la propuesta. Primero reviso qué hay disponible en el entorno.

Ya están el esqueleto, la configuración, el esquema y el módulo de datos; sigo con preprocesamiento, modelo y evaluación.

El pipeline completo corre (23 s). Corrijo un aviso de PyTorch y escribo las pruebas.

32 pruebas pasan. Mido latencia y limpio una aserción sin sentido que dejé en una prueba.

Latencia ≈ 6 ms por inferencia, 8 ms por petición completa (p50). Ahora documentación, dependencias fijadas y una prueba con servidor real.

Construí `nexus-pay` siguiendo tu plan: el flujo completo corre de punta a punta, las 32 pruebas pasan y probé la API con un servidor real. El MLP quedó entrenado y guardado en `artifacts/latest`, dentro del zip.

**Qué incluye:** estructura del plan y el código en `src/fraud_detection/`, más pruebas, README, model card, `requirements.lock` y un `Makefile`.

**Decisiones que tomé, porque el plan las dejaba abiertas:**
- **Framework:** PyTorch, instalado en el entorno.
- **Datos:** los generé sintéticos y reproducibles (200 000 transacciones, ~0.5 % de fraude), porque no hay un dataset público elegido ni acceso para descargarlo. Para usar uno real hay que cambiar `configs/default.yaml` y `schema.py`; `data/README.md` explica cómo.
- **Desbalance:** descarté SMOTE y usé ponderación de clases. Así se cumple lo que pide tu plan: nada de remuestreo antes de particionar.
- **Respuesta de la API:** `legitimate` o `review`, sin bloqueo automático.
- **Umbral:** recall mínimo de 0.80 en validación. Es provisional; el plan dice que costos y objetivos se acuerdan después de ver el dataset.

**Resultados de esta ejecución (sobre datos sintéticos):**
- **Prueba (PR-AUC):** el MLP obtuvo 0.836 y la regresión logística 0.695, con las mismas particiones temporales.
- **Alertas (recall ≈ 0.83):** 0.73 % de transacciones marcadas en el MLP, 95 falsos positivos y 26 fraudes no detectados.
- **Latencia (sin red):** inferencia directa ≈ 5.7 ms p50 / 7.3 ms p95; una petición completa a `/predict` ≈ 8.0 ms p50 / 11 ms p95.

Estas cifras no valen como desempeño bancario: los datos los generé yo, y la propia salida del entrenamiento lo advierte. La latencia también depende de esta máquina, así que habría que medirla de nuevo en el entorno final.

**Para arrancar:** `make install`, `make train` (23 s) y `make serve`. La documentación interactiva queda en `/docs`.

**Decisión tomada:** se eligió IEEE-CIS/Vesta. La configuración y el cargador ya están preparados; para entrenar falta que el equipo descargue los CSV desde Kaggle y acepte sus reglas. También faltan acordar el costo relativo de falsos negativos y falsos positivos y decidir dónde medir la latencia definitiva. `README.md` lo lista.

Archivos en `carpeta de entrega`:
- nexus-pay.zip
