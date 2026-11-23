# Propuesta de Proyecto: Motor de Detección de Fraude Financiero en Tiempo Real

## 1. Resumen Ejecutivo
El presente proyecto tiene como objetivo el diseño, desarrollo e implementación de un modelo de Aprendizaje Automático basado en **Redes Neuronales** para la detección preventiva de transacciones bancarias fraudulentas en tiempo real. La solución analiza variables transaccionales y de comportamiento del usuario para clasificar de forma automatizada cada operación como legítima o sospechosa en milisegundos.

---

## 2. Justificación Técnica y del Negocio
* **Demanda de Mercado:** Uso masivo por parte de pasarelas de pago y entidades bancarias debido al crecimiento del comercio electrónico.
* **Complejidad del Problema:** Alto desbalance de datos (menos del 1% de las transacciones son fraudulentas) y necesidad de latencia ultrabaja en la inferencia.
* **Dificultad Estimada:** **8/10** (evaluado por la arquitectura de red, estrategia de balanceo de datos y optimización de umbrales de decisión en tiempo real).

---

## 3. Tecnologías y Herramientas a Utilizar

| Componente | Tecnología / Librería | Propósito |
| :--- | :--- | :--- |
| **Lenguaje Base** | Python 3.10+ | Entorno general de desarrollo y soporte del ecosistema de Data Science. |
| **Entorno de Red Neuronal** | TensorFlow / Keras o PyTorch | Diseño de la arquitectura de la red, entrenamiento y retropropagación. |
| **Procesamiento de Datos** | Pandas, NumPy | Manipulación, filtrado y transformación vectorial de conjuntos de datos. |
| **Preprocesamiento y Balanceo** | Scikit-Learn, Imbalanced-Learn | Escalado de variables (`StandardScaler`), división de datos y balanceo (`SMOTE`). |
| **Visualización y Métricas** | Matplotlib, Seaborn | Generación de matrices de confusión, curvas ROC-AUC y métricas de rendimiento. |

---

## 4. Arquitectura del Sistema y Flujo de Trabajo

### Paso 1: Ingesta y Limpieza de Datos
* Normalización de variables numéricas (montos, tiempo transcurrido).
* Codificación de datos categóricos (tipo de terminal, ubicación geográfica).
* Tratamiento del desbalance extremo de clases mediante la técnica **SMOTE** (Oversampling sintético) o ajuste del peso de clases (*class weights*) en la función de pérdida.

### Paso 2: Diseño de la Red Neuronal (Modelado)
* **Arquitectura:** Red Neuronal Perceptrón Multicapa (MLP) Deep Feedforward.
* **Capas de Entrada:** Variables explicativas (features) extraídas del historial y la transacción activa.
* **Capas Ocultas:** Capas densas con funciones de activación **ReLU** y regularización **Dropout** para evitar el sobreajuste (*overfitting*).
* **Capa de Salida:** Nodo único con activación **Sigmoide** para devolver una probabilidad continua en el rango $[0, 1]$.

### Paso 3: Entrenamiento y Optimización
* **Función de Pérdida (*Loss Function*):** Entropía cruzada binaria (*Binary Cross-Entropy*).
* **Optimizador:** Adam o RMSprop para el ajuste adaptativo de pesos durante la retropropagación.
* **Evaluación:** Evaluación continua del rendimiento utilizando la métrica **ROC-AUC**, **Recall** (sensibilidad para detectar el fraude) y **Precision** (para minimizar los falsos positivos que bloqueen a clientes legítimos).

### Paso 4: Despliegue e Inferencia en Tiempo Real
* Exposición del modelo entrenado a través de una API REST (utilizando FastAPI o Flask).
* Recibo del vector de la transacción en formato JSON, procesamiento e inferencia probabilística con tiempo de respuesta en milisegundos.

---

## 5. Entregables Esperados
1. **Pipeline de Datos:** Scripts automatizados para la extracción, limpieza y escalado de datos.
2. **Modelo Entrenado:** Archivo binario con los pesos óptimos de la red neuronal (`.h5` o `.onnx`).
3. **Informe de Desempeño:** Matriz de confusión, curvas de precisión/recall y análisis de latencia de la inferencia.
4. **API de Integración:** Endpoint funcional listo para recibir peticiones y responder con la categoría de la transacción.