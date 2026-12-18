# Guía de la Práctica 3: Deep Learning para Visión por Computador (fastai / PyTorch)

> **Qué es esta guía.** Es una guía de estudio y de trabajo para resolver la Práctica 3 **entendiendo lo que haces**. Para cada apartado verás: qué se pide, la teoría que hay detrás, el código de referencia y qué tienes que analizar y explicar. No sustituye a las plantillas: el código hay que pegarlo en su celda, ejecutarlo, comprobar que funciona en tu entorno y **explicar con tus palabras** los resultados que obtengas.
>
> **Material en el que se basa:** `P3.pdf` (presentación de la práctica), las plantillas `P3_Ejs1y2_template.ipynb`, `P3_Ej3_template.ipynb` y `P3_Ej4_template.ipynb`, la guía oficial `P3_HG.ipynb` y la teoría del tema 4 (`4.1.Intro_to_DeepLearning.pdf`).

---

## Índice

0. [Antes de empezar: normas, entrega y método de trabajo](#0-antes-de-empezar-normas-entrega-y-método-de-trabajo)
1. [Fundamentos teóricos](#1-fundamentos-teóricos)
2. [fastai en lo esencial](#2-fastai-en-lo-esencial)
3. [Utilidades comunes (pégalas al principio de cada notebook)](#3-utilidades-comunes)
4. [Ejercicio 1: BaseNet en CIFAR-100 (5 puntos)](#4-ejercicio-1-basenet-en-cifar-100-5-puntos)
5. [Ejercicio 2a: Mejoras sobre BaseNet (4 puntos)](#5-ejercicio-2a-mejoras-sobre-basenet-4-puntos)
6. [Ejercicio 2b: Filtros y mapas de activación (1 punto)](#6-ejercicio-2b-visualización-de-filtros-y-mapas-de-activación-1-punto)
7. [Ejercicio 3: ResNet50 y edad en radiografías (5 puntos)](#7-ejercicio-3-transfer-learning-con-resnet50-para-estimar-la-edad-5-puntos)
8. [Ejercicio 4A: DenseNet121 y Grad-CAM (2 puntos)](#8-ejercicio-4a-densenet121-y-grad-cam-2-puntos)
9. [Ejercicio 4B: Segmentación con U-Net (3 puntos)](#9-ejercicio-4b-segmentación-con-u-net-3-puntos)
10. [Errores típicos y checklist final](#10-errores-típicos-y-checklist-final)
11. [Referencias](#11-referencias)

---

## 0. Antes de empezar: normas, entrega y método de trabajo

### 0.1 Qué hay que entregar

| Notebook | Contenido | Puntos |
|---|---|---|
| `P3_Ejs1y2_template.ipynb` | Ej. 1 (BaseNet, CPU vs GPU, sin FC), Ej. 2a (mejoras), Ej. 2b (visualización) | 5 + 4 + 1 |
| `P3_Ej3_template.ipynb` | Ej. 3 (ResNet50, regresión de la edad, 3.1 a 3.6) | 5 |
| `P3_Ej4_template.ipynb` | Ej. 4A (DenseNet121 + Grad-CAM) y 4B (U-Net) | 2 + 3 |

- **Fecha límite:** 20 de diciembre de 2026, 23:59, en PRADO.
- **Solo ficheros `.ipynb`**, con código, resultados **y** análisis. Código sin explicación no puntúa.
- **Respeta la estructura** de las plantillas. Puedes añadir subsecciones dentro de cada apartado (por ejemplo, "1.3 Learner", "Experimento 2.4: BatchNorm").
- **Código comentado en celdas de código; análisis y discusión en celdas de texto.** Las respuestas se suelen poner en azul (`<font color='blue'>`), como en `Ejemplo_Otsu.ipynb`.
- **El notebook entregado no debe escribir ficheros** (ni en Drive ni en local): nada de `learn.save`, `learn.export`, `SaveModelCallback`, `df.to_csv`, etc. Durante el desarrollo puedes guardar checkpoints; antes de entregar, comenta esas líneas.
- **IA generativa (incluida esta guía):** está permitida, pero hay que **declarar** cómo se ha usado y con qué objetivo, y demostrar que entiendes todo lo que entregas. Añade una celda breve al principio de cada notebook explicando el uso.

### 0.2 Método de trabajo para cada apartado (lo que más puntúa)

Para cada experimento, escribe siempre estas cinco cosas:

1. **Qué** se hace (en una frase).
2. **Por qué**: la hipótesis o el motivo teórico ("añado BatchNorm porque estabiliza la distribución de las activaciones y permite usar learning rates mayores").
3. **Cómo**: el código, comentado.
4. **Resultado**: tabla y/o curvas (loss y métricas de entrenamiento y validación).
5. **Interpretación**: no te quedes en "ha mejorado un 5 %". Explica **por qué** crees que ha mejorado o empeorado, apoyándote en las curvas, en la teoría o en la literatura.

Cuando compares modelos, cambia **una sola cosa cada vez** (esto se llama *estudio de ablación*) y fija la semilla, para que la diferencia se deba al cambio y no al azar.

### 0.3 Uso responsable de Colab

- Activa la GPU: `Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU (T4 basta)`.
- Depura con pocas épocas o en CPU; usa la GPU para los entrenamientos de verdad.
- Desconecta el entorno cuando no lo uses (las unidades de cómputo se consumen aunque no ejecutes nada).
- Si cambias de tipo de entorno (por ejemplo a CPU), **las salidas de las celdas ya ejecutadas se conservan**, pero las variables se pierden: tendrás que volver a ejecutar las celdas de preparación.
- Si aparece `CUDA error: device-side assert triggered`, corrige la causa y **reinicia la sesión**: el contexto CUDA queda inservible aunque arregles el código.

---

## 1. Fundamentos teóricos

Esta sección resume la teoría que necesitas para justificar tus decisiones. Cada idea aparece después aplicada en los ejercicios.

### 1.1 Tensores y el bucle de entrenamiento

En PyTorch un batch de imágenes es un tensor de forma **`(B, C, H, W)`**: B imágenes, C canales (3 en RGB), alto H y ancho W. Las etiquetas de clasificación son un tensor `(B,)` de enteros (índices de clase), y la salida de la red son los **logits** `(B, n_clases)`.

Entrenar consiste en repetir, para cada mini-batch:

```python
model.train()               # activa Dropout y el modo "entrenamiento" de BatchNorm
optimizer.zero_grad()       # PyTorch ACUMULA gradientes: hay que ponerlos a cero
logits = model(x)           # forward: (B, C, H, W) -> (B, n_clases)
loss = loss_func(logits, y) # compara la predicción con la etiqueta real
loss.backward()             # backpropagation: calcula dL/dw para cada peso
optimizer.step()            # actualiza los pesos: w <- w - lr * (dirección del gradiente)
```

Y para evaluar:

```python
model.eval()                # desactiva Dropout; BatchNorm usa sus estadísticas acumuladas
with torch.no_grad():       # no se guarda el grafo: menos memoria y más rápido
    pred = model(x).argmax(dim=1)
```

Vocabulario:

- **Iteración**: una actualización de pesos (un mini-batch).
- **Época**: una pasada completa por el conjunto de entrenamiento. Iteraciones por época = N / batch size.
- **Batch size (bs)**: número de ejemplos con los que se estima el gradiente en cada iteración.

fastai hace todo esto por ti dentro de `Learner`, pero tienes que saber qué ocurre por debajo para entender los resultados.

### 1.2 La capa convolucional

Un **filtro** (kernel) de tamaño `F×F×C_in` se desliza sobre la entrada. En cada posición hace un producto escalar con la región que cubre y suma un sesgo (bias). El resultado es **un mapa de activación** (feature map). Una capa con `C_out` filtros produce `C_out` mapas, es decir, `C_out` canales de salida.

**Tamaño de salida** (por dimensión espacial):

$$
\text{Salida} = \left\lfloor \frac{N + 2P - F}{S} \right\rfloor + 1
$$

donde N es el tamaño de entrada, F el tamaño del filtro, P el padding y S el stride.

- Para **mantener el tamaño** con stride 1 (padding "same"): $P = (F-1)/2$. Con F=3, P=1; con F=7, P=3; con F=11, P=5.
- Sin padding (P=0), cada convolución "come" $F-1$ píxeles.

**Número de parámetros**:

$$
\text{Conv: } C_{out}\cdot(F\cdot F\cdot C_{in} + 1) \qquad\qquad \text{FC: } n_{out}\cdot(n_{in} + 1)
$$

El `+1` es el sesgo de cada filtro o de cada neurona. Las activaciones, el pooling y el flatten **no tienen parámetros**.

**Por qué las convoluciones tienen pocos parámetros:** el mismo filtro se reutiliza en todas las posiciones de la imagen (*weight sharing*). Una capa FC, en cambio, tiene un peso por cada par entrada-salida. Por eso las FC concentran la mayoría de los parámetros de una CNN clásica (la teoría lo avisa: *"they usually contain many parameters, so be careful!"*).

**Pocos parámetros no significa pocas operaciones.** Cada valor de salida de una convolución necesita $F\cdot F\cdot C_{in}$ multiplicaciones, y hay $H_{out}\cdot W_{out}\cdot C_{out}$ valores de salida. Las convoluciones suelen tener pocos parámetros pero la mayoría del cómputo. Esto importa al comparar CPU y GPU.

**Campo receptivo:** la región de la imagen de entrada que influye en una neurona. Crece con cada convolución y, sobre todo, con cada pooling o stride > 1. Por eso las capas profundas "ven" regiones grandes y codifican patrones más complejos y abstractos.

**Convolución 1×1:** no mira vecinos, solo mezcla canales. Es como aplicar la misma capa FC en cada píxel. Sirve para cambiar el número de canales con muy pocos parámetros (GoogLeNet, ResNet) y para construir redes totalmente convolucionales.

### 1.3 Pooling, Flatten, FC y Global Average Pooling

- **MaxPool2d(2) / AvgPool2d(2)**: ventana 2×2 con stride 2 (por defecto stride = tamaño del kernel). Divide la resolución entre 2. Max se queda con la respuesta más fuerte (detecta "si el patrón está"); Avg promedia (suaviza). Sin parámetros.
- **Flatten**: pasa de un volumen `(B, C, H, W)` a un vector `(B, C·H·W)` para poder usar capas FC.
- **Linear (FC)**: cada salida es una combinación lineal de **todas** las entradas.
- **Global Average Pooling (GAP)**, `nn.AdaptiveAvgPool2d(1)`: promedia cada canal entero, `(B, C, H, W) → (B, C, 1, 1)`. No tiene parámetros y **funciona con cualquier tamaño de entrada**, porque la salida siempre tiene C valores. Es la forma moderna de conectar la parte convolucional con el clasificador (ResNet, DenseNet).
- **AdaptiveConcatPool2d** (fastai): concatena avg-pool y max-pool global, `(B, C, H, W) → (B, 2C, 1, 1)`.

### 1.4 Funciones de activación

Sin funciones no lineales, una red profunda sería equivalente a una sola capa lineal.

| Activación | Fórmula | Rango | Derivada máx. | Problemas |
|---|---|---|---|---|
| Sigmoide | $\sigma(x) = \frac{1}{1+e^{-x}}$ | (0, 1) | 0.25 | Se satura (gradiente ≈ 0 para valores grandes en valor absoluto); salida no centrada en 0 |
| Tanh | $\tanh(x)$ | (-1, 1) | 1 | Se satura |
| ReLU | $\max(0, x)$ | [0, ∞) | 1 | Neuronas "muertas" si siempre reciben valores negativos (*dying ReLU*) |

**Desvanecimiento del gradiente (vanishing gradient):** en backpropagation el gradiente se multiplica por la derivada de cada activación. Con sigmoide, cada capa multiplica como mucho por 0.25 (y casi por 0 si está saturada), así que el gradiente llega muy pequeño a las primeras capas y estas apenas aprenden. ReLU tiene derivada 1 en la parte positiva y evita el problema. Por eso la teoría resume: *"Use the ReLU activation… don't use sigmoid"*.

**Softmax** convierte los logits $z$ en valores entre 0 y 1 que suman 1:

$$
p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

Se interpretan como probabilidades estimadas, aunque no tienen por qué estar bien **calibradas** (una red puede decir 90 % de confianza y acertar solo el 60 % de las veces).

### 1.5 Funciones de pérdida

La pérdida depende del tipo de problema y de cómo están codificadas las etiquetas (tabla de la guía `P3_HG`):

| Problema | Salida de la red | Etiquetas | Pérdida típica | En fastai |
|---|---|---|---|---|
| Clasificación multiclase | `(B, C)` logits | `(B,)` enteros | Entropía cruzada | `CrossEntropyLossFlat()` |
| Regresión | `(B, 1)` | `(B,)` reales | MSE, MAE, Huber | `MSELossFlat()`, `L1LossFlat()` |
| Segmentación semántica | `(B, C, H, W)` logits | `(B, H, W)` enteros | Entropía cruzada por píxel | `CrossEntropyLossFlat(axis=1)` |

**Entropía cruzada (cross-entropy):**

$$
L = -\sum_{i=1}^{K} y_i \ln(p_i) = -\ln(p_{\text{clase real}})
$$

Solo cuenta la probabilidad que la red asigna a la clase correcta. Un clasificador que reparte la probabilidad por igual entre K clases tiene $L = \ln K$: **ln(100) ≈ 4.61 en CIFAR-100**. Si tu loss se queda en torno a ese valor, la red no está aprendiendo nada.

**¿Por qué no se pone `nn.Softmax()` al final de la red?** `nn.CrossEntropyLoss` ya aplica internamente `LogSoftmax` + `NLLLoss`, y lo hace de forma numéricamente estable (con el truco *log-sum-exp*). Si añades Softmax en la red, se aplica **dos veces**: las salidas quedan comprimidas entre 0 y 1, el segundo softmax produce probabilidades casi uniformes y los gradientes se hacen muy pequeños. El entrenamiento se ralentiza o se estanca. La red debe devolver **logits**.

**`CrossEntropyLossFlat` frente a `nn.CrossEntropyLoss`:** calculan la misma pérdida. La versión de fastai además (1) aplana predicciones y etiquetas (útil en segmentación, con `axis=1`), (2) define `activation` (softmax), de modo que `get_preds` te devuelve probabilidades, y (3) define `decodes` (argmax), de modo que `predict` te devuelve la clase. Por eso es la opción natural en fastai.

**Regresión:**

- **MSE** $= \frac{1}{n}\sum (y-\hat y)^2$: penaliza mucho los errores grandes; es sensible a outliers; sus unidades son años².
- **MAE** $= \frac{1}{n}\sum |y-\hat y|$: más robusta a outliers; se interpreta directamente en años.
- **Huber**: cuadrática para errores pequeños y lineal para grandes; un compromiso entre ambas.

### 1.6 Optimización

- **SGD:** $w \leftarrow w - \eta\,\nabla L(w)$, con $\eta$ el learning rate.
- **SGD con momentum:** $v \leftarrow \beta v + \nabla L$, $w \leftarrow w - \eta v$. Acumula la dirección de los gradientes anteriores: acelera en direcciones consistentes y amortigua las oscilaciones. Lo típico es $\beta = 0.9$. Con $\beta = 0.1$ (lo que pide el Ej. 1) el momentum casi no influye: el paso efectivo es $\eta/(1-\beta) \approx 1.1\,\eta$.
- **Adam:** learning rate adaptativo por parámetro (momentum + RMSProp). **AdamW** desacopla el weight decay. **El optimizador por defecto de fastai es `Adam` con weight decay desacoplado de 0.01**, es decir, en la práctica AdamW.
- **Learning rate:** demasiado pequeño, aprende lentísimo; demasiado grande, la loss oscila o diverge. `learn.lr_find()` hace un entrenamiento corto subiendo el lr y dibuja la loss: se elige un valor en la zona de bajada pronunciada (la sugerencia `valley` es un buen punto de partida, no una verdad absoluta).
- **Política 1cycle (`fit_one_cycle`):** el lr sube desde `lr_max/div` hasta `lr_max` durante el primer tramo (calentamiento) y luego baja hasta casi cero; el momentum hace lo contrario. Permite usar lr altos sin divergir y converge más rápido (*super-convergence*, Leslie Smith). Es **un ciclo para todo el entrenamiento**, no uno por época.
- **Weight decay (wd):** penaliza los pesos grandes (regularización L2). Valores pequeños (1e-4 a 1e-2); si es demasiado grande, la red no consigue ajustar los datos.
- **Batch size:** batches pequeños dan gradientes más ruidosos (eso regulariza y suele generalizar mejor) pero más iteraciones por época; batches grandes aprovechan mejor la GPU pero hacen menos actualizaciones por época y suelen necesitar un lr mayor.

### 1.7 Generalización y regularización

**Sobreajuste (overfitting):** el modelo memoriza el entrenamiento y no generaliza. **Infraajuste (underfitting):** ni siquiera ajusta bien el entrenamiento. Mira siempre las curvas:

| Lo que ves en las curvas | Diagnóstico | Qué probar |
|---|---|---|
| Train y valid altas y planas (loss ≈ ln C) | No aprende | Revisa lr, activaciones, pérdida, etiquetas |
| Train y valid bajan juntas y siguen bajando | Infraajuste, le faltan épocas o capacidad | Más épocas, red más grande |
| Train baja y valid se estanca o sube | Sobreajuste | Data augmentation, dropout, wd, early stopping |
| Valid mejor que train | Puede ser normal | Dropout y augmentation solo actúan en train; la loss de train se promedia durante la época |

Técnicas que vas a usar:

- **Early stopping:** detiene el entrenamiento cuando la métrica monitorizada (por ejemplo `valid_loss`) no mejora durante `patience` épocas.
- **Data augmentation:** transformaciones aleatorias **solo en entrenamiento** (volteos, recortes, rotaciones pequeñas, cambios de brillo) que aumentan la diversidad. Deben respetar el problema: rotar mucho un "6" lo convierte en un "9"; voltear una radiografía de tórax pone el corazón en el lado contrario.
- **Batch Normalization:** normaliza cada canal con la media y la varianza del batch y luego aplica una escala $\gamma$ y un desplazamiento $\beta$ aprendidos:
  $\hat x = \frac{x - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}$, $y = \gamma \hat x + \beta$.
  En entrenamiento usa las estadísticas del batch y va acumulando medias móviles (`running_mean`, `running_var`); en evaluación usa esas medias móviles. Estabiliza y acelera el entrenamiento, permite lr mayores y regulariza un poco. Detalle: una convolución seguida de BN no necesita bias (`bias=False`), porque $\beta$ ya hace de sesgo.
- **Dropout(p):** durante el entrenamiento pone a cero cada activación con probabilidad p (PyTorch escala las que sobreviven por $1/(1-p)$: *inverted dropout*). En evaluación no hace nada. Obliga a la red a no depender de neuronas concretas. Se coloca normalmente en la cabecera FC, **nunca justo a la salida** (anularía clases al azar). `Dropout2d` anula canales enteros.
- **Label smoothing:** en lugar de pedir probabilidad 1 a la clase correcta, pide por ejemplo 0.9 y reparte el resto. Reduce la sobreconfianza.

### 1.8 Transfer learning y fine-tuning

Una CNN preentrenada (por ejemplo en ImageNet) se divide en:

- **Cuerpo (body / backbone):** las capas convolucionales. Extraen características: las primeras capas detectan bordes, colores y texturas (patrones genéricos); las profundas, partes de objetos (más específicas de la tarea original).
- **Cabecera (head):** pooling + capas FC que convierten las características en la salida del problema.

Estrategias, de menos a más pesos entrenados:

| Estrategia | Qué se entrena | Cuándo tiene sentido |
|---|---|---|
| Extractor de características | Solo la cabecera nueva; el cuerpo está congelado | Pocos datos, dominio parecido, poco cómputo |
| Fine-tuning | Primero la cabecera (cuerpo congelado) y luego toda la red con lr pequeño | Lo más habitual y lo que mejor suele funcionar |
| Desde cero (*from scratch*) | Toda la red con pesos aleatorios | Muchísimos datos o un dominio muy distinto |

Detalles que tienes que dominar:

- **¿Por qué se congela primero?** La cabecera nueva empieza con pesos aleatorios y produce gradientes grandes y "sin sentido". Si el cuerpo estuviera descongelado desde el principio, esos gradientes estropearían los pesos preentrenados.
- **Learning rates discriminativos** (`slice(lr_min, lr_max)`): lr pequeño en las primeras capas (características genéricas que queremos tocar poco) y mayor en las últimas y en la cabecera.
- **BatchNorm en un cuerpo congelado:** por defecto fastai deja entrenables los parámetros de BN aunque congele el resto (`train_bn=True`). Para un extractor de características "puro": `train_bn=False` (congela $\gamma$, $\beta$) y `cbs=BnFreeze` (impide que se actualicen `running_mean` y `running_var`).
- **Normalización:** un modelo preentrenado espera entradas normalizadas con las estadísticas con las que se entrenó (media y desviación de ImageNet). `vision_learner` añade `Normalize` automáticamente si `pretrained=True`.

### 1.9 Métricas

**Clasificación:**

- **Accuracy:** proporción de aciertos (clase con mayor logit = clase real).
- **Top-5 accuracy:** acierto si la clase real está entre las 5 más probables. Útil cuando hay muchas clases parecidas.
- **Precision, recall y F1** por clase: $F1 = 2\frac{P\cdot R}{P+R}$. **Macro-F1** promedia el F1 de cada clase con el mismo peso; **weighted-F1** pondera cada clase por su número de ejemplos.
- **Matriz de confusión:** filas = clase real, columnas = clase predicha. La diagonal son los aciertos; fuera de ella, qué clases se confunden con cuáles.

**Regresión:**

- **MSE**, **MAE** y **RMSE** (en las unidades de la variable: años).
- **R²** $= 1 - \frac{\sum (y-\hat y)^2}{\sum (y-\bar y)^2}$: proporción de la varianza explicada. Vale 1 si la predicción es perfecta, 0 si es igual que predecir siempre la media, y **puede ser negativo** si es peor que predecir la media.

**Segmentación** (lo verás en detalle en el Ej. 4B): IoU, Dice y distancia de Hausdorff.

---

## 2. fastai en lo esencial

### 2.1 `DataBlock`: las cuatro preguntas

Un `DataBlock` es una "receta" que describe cómo convertir tus ficheros en batches. Responde a cuatro preguntas (diapositivas de la práctica):

| Pregunta | Parámetro | Ejemplos |
|---|---|---|
| ¿Qué tipo de datos son la entrada y la salida? | `blocks` | `(ImageBlock, CategoryBlock)` clasificación; `(ImageBlock, RegressionBlock)` regresión; `(ImageBlock, MaskBlock(codes))` segmentación |
| ¿De dónde salen los ejemplos? | `get_items` | `get_image_files` (busca imágenes recursivamente en una carpeta) |
| ¿Cómo se separa la validación? | `splitter` | `RandomSplitter(valid_pct=0.2, seed=42)`, `IndexSplitter(idxs)`, `GrandparentSplitter()` |
| ¿De dónde salen las etiquetas? | `get_y` | `parent_label` (carpeta padre), una función tuya |

Y además las transformaciones:

- **`item_tfms`**: se aplican a **cada imagen por separado, en la CPU**, antes de formar el batch. Sirven sobre todo para que todas tengan el mismo tamaño (`Resize(224)`). Si no, aparece el error *"at least two tensors in the batch are not the same size"*.
- **`batch_tfms`**: se aplican al **batch entero en la GPU** (rápido): data augmentation (`aug_transforms(...)`) y normalización (`Normalize.from_stats(*imagenet_stats)`).
- Las transformaciones aleatorias (augmentation) **solo actúan en entrenamiento**; en validación y test fastai aplica la versión determinista (por ejemplo, un recorte central).

```python
dblock = DataBlock(
    blocks=(ImageBlock, CategoryBlock),               # entrada imagen, salida categoría
    get_items=get_image_files,                        # lista de rutas de imágenes
    get_y=parent_label,                               # etiqueta = nombre de la carpeta padre
    splitter=RandomSplitter(valid_pct=0.2, seed=42),  # 20 % validación, siempre la misma
    item_tfms=Resize(224),                            # mismo tamaño para todas (CPU)
    batch_tfms=[*aug_transforms(), Normalize.from_stats(*imagenet_stats)])  # GPU
dls = dblock.dataloaders(ruta_o_lista, bs=64)         # crea los DataLoaders de train y valid

# Comprobaciones que conviene hacer SIEMPRE
dls.show_batch(max_n=9)                               # ¿se ven bien las imágenes y etiquetas?
xb, yb = dls.one_batch()
print(xb.shape, yb.shape)                             # p. ej. (64, 3, 224, 224) y (64,)
print(len(dls.train_ds), len(dls.valid_ds), dls.c)    # tamaños y número de clases
# dblock.summary(ruta)                                # traza paso a paso cómo se construye una muestra
```

**Semilla:** `set_seed(42, reproducible=True)` fija las semillas de Python, NumPy y PyTorch. La semilla del `RandomSplitter` fija la partición; la de `set_seed` fija la inicialización de los pesos y el orden de los batches. Aun así puede haber pequeñas diferencias entre ejecuciones por la GPU (la teoría lo comenta: la aritmética en coma flotante no es asociativa).

### 2.2 `Learner`, `vision_learner` y `unet_learner`

```python
# Modelo propio (Ej. 1 y 2): tú defines la red
learn = Learner(dls, modelo, loss_func=CrossEntropyLossFlat(), opt_func=Adam, metrics=accuracy)

# Modelo preentrenado para clasificación o regresión (Ej. 3 y 4A)
learn = vision_learner(dls, resnet50, pretrained=True, custom_head=mi_cabecera,
                       loss_func=MSELossFlat(), metrics=[mae])

# Segmentación con U-Net (Ej. 4B)
learn = unet_learner(dls, resnet18, n_out=2, loss_func=CrossEntropyLossFlat(axis=1))
```

`vision_learner` corta la cabecera original del modelo (lo que hay a partir del último pooling), añade la tuya (o la de fastai por defecto), divide los parámetros en grupos para los lr discriminativos y, si `pretrained=True`, **congela el cuerpo**. Con `pretrained=False` todas las capas son entrenables.

### 2.3 Entrenar

| Llamada | Qué hace |
|---|---|
| `learn.fit(n, lr=...)` | n épocas con lr **constante** |
| `learn.fit_one_cycle(n, lr_max=...)` | n épocas con la política 1cycle |
| `learn.fine_tune(n, base_lr=..., freeze_epochs=k)` | k épocas con el cuerpo congelado (1cycle, `pct_start=0.99`), después descongela y entrena n épocas con 1cycle y lr discriminativos `slice(base_lr/200, base_lr/2)` |
| `learn.freeze()`, `learn.unfreeze()`, `learn.freeze_to(i)` | Congelar o descongelar grupos de parámetros |
| `learn.lr_find()` | Busca un learning rate razonable |

Si llamas varias veces a `fit`, **se continúa entrenando desde los pesos actuales**. Para empezar de cero crea un modelo y un `Learner` nuevos.

### 2.4 Callbacks útiles

```python
EarlyStoppingCallback(monitor='valid_loss', min_delta=0.0, patience=5)  # parada temprana
ShowGraphCallback()          # curvas de loss en directo (usa FixedShowGraphCallback de la plantilla)
SaveModelCallback()          # guarda el mejor modelo -> ESCRIBE FICHEROS: no en la entrega
BnFreeze                     # congela las estadísticas de BN de las capas no entrenables
MixUp(), CutMix()            # augmentation que mezcla imágenes (y sus etiquetas)
ShortEpochCallback(pct=0.1)  # entrena solo una fracción de la época (útil para medir tiempos)
```

Se pasan con `cbs=[...]` al crear el `Learner` (se quedan para siempre) o en la llamada a `fit` (solo para ese entrenamiento).

### 2.5 Evaluar e inferir

```python
preds, targs = learn.get_preds(dl=learn.dls.valid)       # probabilidades y etiquetas reales
test_dl = learn.dls.test_dl(files_test, with_labels=True) # aplica EXACTAMENTE el mismo preprocesado
preds, targs = learn.get_preds(dl=test_dl)
interp = ClassificationInterpretation.from_learner(learn, dl=test_dl)
interp.plot_confusion_matrix(); interp.most_confused(min_val=5); interp.plot_top_losses(9)
```

Usar `test_dl` es importante: garantiza que el test se normaliza con las mismas medias y desviaciones que el entrenamiento y que no se le aplica augmentation.

### 2.6 Trampas de fastai (vienen en las diapositivas, y cuestan puntos)

1. **Hiperparámetros ignorados en silencio.** Si pasas mal el optimizador (por ejemplo, asignando a `learn.opt_func` un `optim.SGD` de PyTorch ya instanciado, como en la diapositiva 68 de `P3.pdf`), fastai no avisa y entrena con su optimizador por defecto (Adam). Recuerda también que en el `SGD` de fastai el momentum se llama `mom` (con `momentum=` da error). **Comprueba siempre** los hiperparámetros reales:
   ```python
   learn.create_opt()
   print(learn.opt_func)
   print(learn.opt.hypers[0])   # lr, mom, wd... que se van a usar de verdad
   ```
2. **`summary()`, `get_preds()`, `validate()` y `show_results()` reinician el `Recorder`** (internamente lanzan los eventos de inicio y fin de entrenamiento). Si los llamas después de entrenar y antes de dibujar las curvas, pierdes el historial o se descuadran los nombres de las métricas. **Regla:** `summary()` antes de entrenar; las curvas, justo después de entrenar; la evaluación, al final. La clase `HistoryCallback` de la sección 3 evita el problema.
3. **`fine_tune` hace dos entrenamientos** y el `Recorder` solo guarda el último. Para dibujar las 15 épocas (5 + 10) necesitas guardar el historial de cada fase (`HistoryCallback`).
4. **Pérdida y número de salidas coherentes.** Etiquetas fuera de rango (por ejemplo píxeles con valor 255 sin `ignore_index`) o una salida con menos neuronas que clases producen `CUDA error: device-side assert triggered`.
5. **No escribas ficheros en la entrega** (`SaveModelCallback`, `learn.save`, `learn.export`).

Ayuda dentro del propio notebook: `doc(learn.fine_tune)` o `??learn.fine_tune`.

---

## 3. Utilidades comunes

Pega esta celda en cada notebook, justo después de las celdas de instalación y de las funciones auxiliares de la plantilla. Son funciones pequeñas que vas a usar en todos los ejercicios.

```python
import time, gc
import pandas as pd
from sklearn.metrics import (f1_score, accuracy_score, mean_squared_error,
                             mean_absolute_error, r2_score)

def count_params(model):
    "Devuelve (parámetros totales, parámetros entrenables)."
    total = sum(p.numel() for p in model.parameters())
    entrenables = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, entrenables

def desglose_parametros(model):
    "Tabla con los parámetros de cada capa 'hoja' (sin hijos) y su porcentaje sobre el total."
    filas = []
    for nombre, m in model.named_modules():
        if len(list(m.children())) > 0:          # solo capas hoja (Conv2d, Linear, BatchNorm...)
            continue
        n = sum(p.numel() for p in m.parameters(recurse=False))
        if n > 0:
            entrenable = all(p.requires_grad for p in m.parameters(recurse=False))
            filas.append(dict(capa=nombre, tipo=type(m).__name__, params=n, entrenable=entrenable))
    df = pd.DataFrame(filas)
    df['%'] = (100 * df.params / df.params.sum()).round(2)
    return df

class HistoryCallback(Callback):
    """Guarda el historial del Recorder al terminar cada fit.
    fine_tune() hace dos fits y el Recorder se reinicia en cada uno; con este callback
    se conservan todas las épocas. Pásalo en la llamada: learn.fine_tune(..., cbs=hist)."""
    order = 60                                   # se ejecuta después del Recorder
    def __init__(self):
        self.rows, self.n_fits = [], 0
    def after_fit(self):
        nombres = [n for n in self.recorder.metric_names[1:] if n != 'time']
        for valores in self.recorder.values:
            fila = {'epoca': len(self.rows), 'fase': self.n_fits}
            fila.update({n: float(v) for n, v in zip(nombres, valores)})
            self.rows.append(fila)
        self.n_fits += 1

def plot_history(hist, titulo=''):
    "Dibuja cada métrica (train y valid) a lo largo de TODAS las épocas guardadas por HistoryCallback."
    df = pd.DataFrame(hist.rows)
    columnas = [c for c in df.columns if c not in ('epoca', 'fase')]
    bases = list(dict.fromkeys(c.replace('train_', '').replace('valid_', '') for c in columnas))
    fig, axs = plt.subplots(1, len(bases), figsize=(5 * len(bases), 3.5))
    for ax, b in zip(np.atleast_1d(axs), bases):
        for split in ('train', 'valid'):
            col = f'{split}_{b}'
            if col not in df and split == 'valid' and b in df:
                col = b                          # sin train_metrics, las métricas no llevan prefijo
            if col in df:
                ax.plot(df['epoca'], df[col], marker='o', label=split)
        for e in df.loc[df.fase.diff() == 1, 'epoca']:
            ax.axvline(e - 0.5, color='gray', ls='--', lw=1)   # cambio de fase (congelado -> descongelado)
        ax.set_title(b); ax.set_xlabel('época'); ax.legend()
    fig.suptitle(titulo); plt.tight_layout(); plt.show()

def evaluar_clasificacion(learn, dl, nombre):
    "Métricas de clasificación calculadas a posteriori (no dependen del Recorder)."
    preds, targs = learn.get_preds(dl=dl)
    pred_idx = preds.argmax(dim=1)
    return dict(conjunto=nombre,
                accuracy=accuracy(preds, targs).item(),
                top5=top_k_accuracy(preds, targs, k=5).item(),
                f1_weighted=f1_score(targs, pred_idx, average='weighted'),
                f1_macro=f1_score(targs, pred_idx, average='macro'))

def evaluar_regresion(learn, dl, nombre):
    "MSE, MAE, RMSE y R² calculados a posteriori sobre todo el conjunto."
    preds, targs = learn.get_preds(dl=dl)
    y_pred, y_true = preds.float().view(-1).numpy(), targs.float().view(-1).numpy()
    mse = mean_squared_error(y_true, y_pred)
    return dict(conjunto=nombre, MSE=mse, RMSE=np.sqrt(mse),
                MAE=mean_absolute_error(y_true, y_pred), R2=r2_score(y_true, y_pred))

def liberar_memoria():
    "Libera la memoria de GPU que ya no está referenciada (evita 'CUDA out of memory' en Colab)."
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
```

**Por qué evaluar "a posteriori" con `get_preds`:** las métricas que fastai calcula durante el entrenamiento se promedian por batch y dependen del `Recorder` (que se reinicia, ver 2.6). Calculándolas tú sobre todas las predicciones obtienes valores exactos, para el conjunto que quieras (train, valid o test), y sin efectos secundarios.

**Nota sobre `liberar_memoria`:** la memoria solo se libera si no quedan referencias al objeto. Entre experimentos grandes haz en la celda `del learn` (y cualquier otra variable que apunte al modelo) y después llama a `liberar_memoria()`.
---

## 4. Ejercicio 1: BaseNet en CIFAR-100 (5 puntos)

### 4.1 Qué se pide

1. **Crear, entrenar y validar BaseNet** (4 puntos):
   - Implementar la arquitectura de la tabla y **calcular los valores marcados con `???`**, explicando el cálculo.
   - Explicar cada capa y las decisiones: ¿`CrossEntropyLoss()` o `CrossEntropyLossFlat()`? ¿Se pone `nn.Softmax()` al final? ¿Por qué?
   - **Desglosar el número de parámetros** capa a capa, verificarlo con `summary()` y dar el **porcentaje que corresponde a las FC**.
   - Entrenar **sin 1cycle**, con **SGD (lr=0.1, momentum=0.1)**, **early stopping** sobre la loss de validación con **paciencia 5**, **15 épocas**, **bs=64** y **normalización con las estadísticas de ImageNet**.
   - Evaluar: matriz de confusión en train, validación y test; accuracy en los tres; evolución de loss, accuracy, top-5 accuracy y F1 (weighted) en train y validación.
2. **Comparar CPU y GPU** (0.5 puntos), incluyendo batch size 1 y 256.
3. **Eliminar las capas FC** (0.5 puntos): BaseNet totalmente convolucional, número de pesos y rendimiento.

### 4.2 Los datos: CIFAR-100

60 000 imágenes RGB de 32×32 en 100 clases (500 de entrenamiento y 100 de test por clase). En disco la estructura es `train/<superclase>/<clase>/<imagen>.png`: **las 20 carpetas de primer nivel son superclases**, y la clase "fina" (la que hay que predecir) es la carpeta **padre** de cada imagen.

```python
set_seed(42, reproducible=True)   # inicialización de pesos y orden de batches reproducibles

CIFAR_100 = DataBlock(
    blocks=(ImageBlock, CategoryBlock),               # entrada: imagen RGB; salida: una de las 100 clases
    get_items=get_image_files,                        # todas las imágenes de train/<superclase>/<clase>/
    get_y=parent_label,                               # etiqueta = carpeta PADRE (clase fina, no la superclase)
    splitter=RandomSplitter(valid_pct=0.2, seed=42),  # 20 % de train para validación (10 000 imágenes)
    batch_tfms=Normalize.from_stats(*imagenet_stats)  # normalización con media y desviación de ImageNet
)
dls = CIFAR_100.dataloaders(path/'train', bs=64)      # batches de 64

dls.show_batch(max_n=12)
print('Entrenamiento:', len(dls.train_ds), '| Validación:', len(dls.valid_ds), '| Clases:', dls.c)
```

**Por qué cada decisión** (explícalo en una celda de texto):

- `parent_label` y no la carpeta "abuela": con la abuela estarías clasificando las 20 superclases.
- `RandomSplitter(valid_pct=0.2, seed=42)`: el enunciado pide el 20 % del entrenamiento para validación. La semilla hace que **todos los modelos de la práctica se comparen sobre las mismas imágenes de validación**.
- Sin `item_tfms`: todas las imágenes miden ya 32×32 (compruébalo), así que no hace falta `Resize`. En este apartado no se pide augmentation.
- `Normalize.from_stats(*imagenet_stats)`: resta a cada canal la media de ImageNet y divide por su desviación típica. Entradas centradas y con escala parecida facilitan la optimización. Se hace en `batch_tfms` (GPU).
- **El test (`path/'test'`) no entra en el `DataBlock`**: se usa solo al final con `dls.test_dl(...)`, para que no influya en ninguna decisión. Usar el test para elegir hiperparámetros sería hacer trampa (sobreajustar al test).

Comprobaciones útiles:

```python
xb, yb = dls.one_batch()
print(xb.shape, yb.shape)                  # (64, 3, 32, 32) y (64,): índices enteros de clase
files_test = get_image_files(path/'test')
test_dl = dls.test_dl(files_test, with_labels=True)   # mismo preprocesado que train/valid
print('Imágenes de test:', len(test_dl.dataset))
```

### 4.3 La arquitectura BaseNet y los `???`

La tabla del enunciado:

| Capa | Kernel | Entrada → Salida | Canales entrada → salida |
|---|---|---|---|
| Conv | 11×11 | 32×32 → 32×32 | 3 → 5 |
| Sigmoid | – | 32×32 → 32×32 | – |
| MaxPooling | 2×2 | 32×32 → 16×16 | – |
| Conv | 7×7 | 16×16 → 16×16 | **???** → 10 |
| Tanh | – | 16×16 → 16×16 | – |
| AvgPooling | 2×2 | 16×16 → 8×8 | – |
| Conv | 3×3 | 8×8 → 6×6 | **???** → 15 |
| Sigmoid | – | 6×6 → 6×6 | – |
| FC | – | **???** → 250 | – |
| ReLU | – | 250 → 250 | – |
| FC | – | 250 → 125 | – |
| ReLU | – | 125 → 125 | – |
| FC | – | 125 → **???** | – |

Cómo se razona cada incógnita (escríbelo así en tu notebook):

- **Canales de entrada de una conv = canales de salida de la capa convolucional anterior.** Las activaciones y el pooling no cambian el número de canales, solo el tamaño espacial o los valores.
- **Entrada de la primera FC = número de valores del volumen que llega** (después del `Flatten`): canales × alto × ancho de la salida de la última conv.
- **Salida de la última FC = número de clases** del problema (una neurona, un logit, por clase).
- **Padding**: la tabla dice que las dos primeras conv mantienen el tamaño, así que usa $P=(F-1)/2$. La tercera pasa de 8×8 a 6×6, así que no lleva padding ($8 - 3 + 1 = 6$).

```python
from torch import nn

def crear_BaseNet():
    "Devuelve una BaseNet NUEVA (pesos recién inicializados). Útil para repetir experimentos."
    return nn.Sequential(
        # Bloque 1: 3x32x32 -> 5x32x32 -> 5x16x16
        nn.Conv2d(3, 5, kernel_size=11, padding=5),   # padding (11-1)/2 = 5 mantiene 32x32
        nn.Sigmoid(),
        nn.MaxPool2d(2),                              # stride = 2 por defecto -> 16x16
        # Bloque 2: ... -> 10x16x16 -> 10x8x8
        nn.Conv2d(???, 10, kernel_size=7, padding=3), # <- completa: canales que llegan del bloque 1
        nn.Tanh(),
        nn.AvgPool2d(2),                              # 16x16 -> 8x8
        # Bloque 3: ... -> 15x6x6
        nn.Conv2d(???, 15, kernel_size=3),            # <- completa; sin padding: 8 - 3 + 1 = 6
        nn.Sigmoid(),
        # Clasificador
        nn.Flatten(),                                 # volumen 15x6x6 -> vector
        nn.Linear(???, 250),                          # <- completa: 15*6*6
        nn.ReLU(),
        nn.Linear(250, 125),
        nn.ReLU(),
        nn.Linear(125, ???),                          # <- completa: número de clases. SIN Softmax
    )

set_seed(42, reproducible=True)
BaseNet = crear_BaseNet()
```

> He dejado los `???` en el código para que los calcules tú con el razonamiento de arriba: es justo lo que hay que explicar en la celda de texto.

<details>
<summary>Valores para comprobar (ábrelo después de calcularlos)</summary>

- Conv2: 5 canales de entrada (los 5 filtros de Conv1).
- Conv3: 10 canales de entrada (los 10 filtros de Conv2).
- FC1: 15 · 6 · 6 = 540 entradas.
- FC3: 100 salidas (una por clase de CIFAR-100).

</details>

**Verifica las dimensiones** pasando un batch real capa a capa (así compruebas tu cálculo con evidencia):

```python
x = xb.cpu()                                     # el modelo aún está en CPU
print(f'{"Entrada":<12} -> {tuple(x.shape)}')
with torch.no_grad():
    for capa in BaseNet:
        x = capa(x)
        print(f'{type(capa).__name__:<12} -> {tuple(x.shape)}')
```

**Por qué existe `crear_BaseNet()`:** en los apartados de CPU/GPU y sin FC necesitarás redes nuevas, sin entrenar. Si reutilizas el mismo objeto `BaseNet`, seguirías entrenando los pesos ya entrenados.

**Comentarios que debes hacer sobre la arquitectura** (enlázalos con la teoría):

- Las activaciones **sigmoide y tanh** se saturan y su derivada es pequeña (máx. 0.25 en la sigmoide): esperable que el entrenamiento sea lento (desvanecimiento del gradiente). Es una red "a lo LeNet" de los 90, antes de ReLU.
- Un **kernel de 11×11** en una imagen de 32×32 es enorme: cada filtro cubre más de 1/3 de la imagen. En redes modernas se prefieren varias convs de 3×3 (VGG): mismo campo receptivo, menos parámetros y más no linealidades.
- Solo 5, 10 y 15 filtros: muy poca capacidad para distinguir 100 clases.
- Las FC acumulan casi todos los parámetros (lo vas a calcular en 4.5).

### 4.4 Función de pérdida y Softmax (preguntas del enunciado)

- **Pérdida:** entropía cruzada, porque es un problema de clasificación multiclase con una etiqueta por imagen. `CrossEntropyLossFlat()` y `nn.CrossEntropyLoss()` dan el mismo valor; la de fastai añade la activación softmax en `get_preds` y el `argmax` en `predict` (ver 1.5). Recomendada: `CrossEntropyLossFlat()`.
- **No se añade `nn.Softmax()`** a la red: la entropía cruzada de PyTorch espera **logits** y aplica `log_softmax` internamente de forma estable. Ponerlo duplicaría el softmax y aplanaría los gradientes (ver 1.5).
- Valor de referencia: con 100 clases, una red que no ha aprendido nada tiene loss ≈ ln(100) ≈ 4.61, accuracy ≈ 1 % y top-5 ≈ 5 %. Úsalo para interpretar tus curvas.

### 4.5 Número de parámetros

Fórmulas (sección 1.2): conv $= C_{out}(F^2 C_{in}+1)$; FC $= n_{out}(n_{in}+1)$.

Plantilla de la tabla que tienes que rellenar en tu notebook (calcula tú cada fila y comprueba con el código):

| Capa | Cálculo | Parámetros | % del total |
|---|---|---|---|
| Conv1 (11×11, 3→5) | $5\cdot(11\cdot 11\cdot 3 + 1)$ | … | … |
| Conv2 (7×7, ?→10) | … | … | … |
| Conv3 (3×3, ?→15) | … | … | … |
| FC1 (?→250) | … | … | … |
| FC2 (250→125) | … | … | … |
| FC3 (125→?) | … | … | … |
| **Total** | | … | 100 % |
| **Solo FC** | | … | **…** |

<details>
<summary>Valores para comprobar</summary>

| Capa | Parámetros | % |
|---|---|---|
| Conv1 | 5·(363+1) = 1 820 | 0.98 % |
| Conv2 | 10·(245+1) = 2 460 | 1.33 % |
| Conv3 | 15·(90+1) = 1 365 | 0.74 % |
| FC1 | 250·(540+1) = 135 250 | 73.16 % |
| FC2 | 125·(250+1) = 31 375 | 16.97 % |
| FC3 | 100·(125+1) = 12 600 | 6.82 % |
| **Total** | **184 870** | 100 % |
| **FC** | **179 225** | **96.95 %** |

</details>

```python
# Desglose automático: debe coincidir con tu cálculo a mano y con learn.summary()
df = desglose_parametros(BaseNet)
display(df)
total = df.params.sum()
total_fc = df.loc[df.tipo == 'Linear', 'params'].sum()
print(f'Total: {total:,} | FC: {total_fc:,} ({100*total_fc/total:.2f} %)')
```

Qué comentar: las FC tienen la inmensa mayoría de los parámetros (más del 90 %), porque **cada uno** de los valores que salen del `Flatten` tiene un peso hacia **cada** neurona de FC1. Las convoluciones reutilizan sus pesos en todas las posiciones. Puedes añadir el recuento de multiplicaciones por imagen (1.2) para mostrar que, al revés, **las convoluciones hacen la mayor parte del cómputo**: esto te servirá para el apartado CPU/GPU.

### 4.6 El `Learner` y el entrenamiento

```python
metricas = [accuracy,
            top_k_accuracy,                        # k=5 por defecto
            F1Score(average='weighted')]           # F1 por clase, ponderado por nº de ejemplos

learn = Learner(dls, BaseNet,
                loss_func=CrossEntropyLossFlat(),  # softmax + entropía cruzada sobre los logits
                opt_func=partial(SGD, mom=0.1),    # SGD de fastai: el momentum se llama 'mom'
                lr=0.1,                            # lr constante (fit, no fit_one_cycle)
                metrics=metricas)
learn.recorder.train_metrics = True                # métricas también en entrenamiento

# Comprobación obligatoria (trampa 1 de la sección 2.6)
learn.create_opt()
print('Optimizador:', learn.opt_func)
print('Hiperparámetros reales:', learn.opt.hypers[0])   # debe salir lr=0.1, mom=0.1, wd=0
```

```python
learn.summary()      # ANTES de entrenar: comprueba formas, parámetros y que todo es entrenable
```

```python
cbs = [EarlyStoppingCallback(monitor='valid_loss', min_delta=0.0, patience=5),
       FixedShowGraphCallback()]                  # de la plantilla: curvas de loss en directo

t0 = time.perf_counter()
learn.fit(15, lr=0.1, cbs=cbs)                    # fit = lr constante, SIN política de 1 ciclo
t_basenet = time.perf_counter() - t0
print(f'Épocas: {len(learn.recorder.values)} | tiempo: {t_basenet:.1f} s')

# Curvas JUSTO después de entrenar (antes de get_preds/validate, que reinician el Recorder)
learn.recorder.plot_loss()
learn.recorder.plot_metrics()                     # loss, accuracy, top-5 y F1 en train y valid
```

**Explica los hiperparámetros:**

- `fit` en vez de `fit_one_cycle`: el enunciado pide lr **constante**.
- `mom=0.1`: momentum muy bajo; casi SGD puro (ver 1.6).
- Early stopping con paciencia 5: si la `valid_loss` no mejora en 5 épocas seguidas, para. Con 15 épocas, solo saltará si la red deja de mejorar pronto. Comenta si se activó y en qué época.
- `train_metrics=True`: las métricas de train se acumulan **durante** la época (con pesos que cambian batch a batch) y las de validación al **final**, con los pesos ya fijos. Por eso pueden diferir aunque no haya sobreajuste.

### 4.7 Evaluación en train, validación y test

```python
# DataLoaders de evaluación: deterministas (sin barajar, sin descartar el último batch)
dl_train_eval = learn.dls.test_dl(learn.dls.train_ds.items, with_labels=True)
dl_valid      = learn.dls.valid
dl_test       = learn.dls.test_dl(files_test, with_labels=True)

tabla = pd.DataFrame([evaluar_clasificacion(learn, dl, n) for n, dl in
                      [('train', dl_train_eval), ('valid', dl_valid), ('test', dl_test)]])
display(tabla.round(4))
```

**¿Por qué no usar `dls.train` para evaluar el entrenamiento?** Porque baraja, descarta el último batch incompleto y (en el Ej. 2) aplica augmentation. `test_dl` sobre las mismas rutas da una evaluación limpia.

Matrices de confusión (100×100 es grande: sin números en las celdas y normalizada por filas):

```python
for nombre, dl in [('train', dl_train_eval), ('valid', dl_valid), ('test', dl_test)]:
    interp = ClassificationInterpretation.from_learner(learn, dl=dl)
    interp.plot_confusion_matrix(figsize=(18, 18), normalize=True, plot_txt=False,
                                 title=f'Matriz de confusión normalizada ({nombre})')
    print(nombre, '- pares más confundidos:', interp.most_confused(min_val=10)[:10])
```

**Extra que suma puntos: confusión por superclase.** Muchas confusiones ocurren entre clases de la misma superclase (por ejemplo, los cinco tipos de árbol). Agrupar la matriz 100×100 en una 20×20 lo muestra muy claro:

```python
cm = interp.confusion_matrix()                       # (100, 100): filas = real, columnas = predicha (test)
vocab = list(learn.dls.vocab)
clase2super = {f.parent.name: f.parent.parent.name for f in get_image_files(path/'train')}
supers = sorted(set(clase2super.values()))
idx = np.array([supers.index(clase2super[c]) for c in vocab])   # superclase de cada clase
cm_super = np.zeros((20, 20), dtype=int)
np.add.at(cm_super, (idx[:, None], idx[None, :]), cm)            # suma bloques de 5x5 clases

errores = cm.sum() - np.trace(cm)
errores_misma_super = np.trace(cm_super) - np.trace(cm)
print(f'{100 * errores_misma_super / errores:.1f} % de los errores son entre clases de la misma superclase')
plt.figure(figsize=(9, 8)); plt.imshow(cm_super / cm_super.sum(1, keepdims=True), cmap='Blues')
plt.xticks(range(20), supers, rotation=90); plt.yticks(range(20), supers); plt.colorbar(); plt.show()
```

### 4.8 Qué analizar en el Ejercicio 1

- ¿La loss empieza en torno a 4.61? ¿Cuánto baja? ¿La red aprende o se queda cerca del azar?
- ¿Train y validación van juntas (infraajuste: poca capacidad, sigmoide/tanh, momentum bajo) o se separan (sobreajuste)?
- ¿Se activó el early stopping? ¿Por qué sí o no?
- Accuracy y top-5 en train, valid y test: ¿son parecidas? Si lo son, el modelo no sobreajusta: **le falta capacidad**.
- Matriz de confusión: ¿hay clases que la red predice casi siempre (columnas muy cargadas)? ¿Qué pares se confunden y por qué tiene sentido visualmente (color, forma, fondo)?
- Relación con la teoría: la tabla de diagnóstico de curvas (1.7) y el desvanecimiento del gradiente (1.4).

### 4.9 CPU frente a GPU (0.5 puntos)

**La idea teórica.** Una CPU tiene pocos núcleos muy potentes y versátiles; una GPU tiene miles de núcleos sencillos que ejecutan la misma operación sobre muchos datos a la vez. Las convoluciones y los productos de matrices son exactamente ese tipo de operación, así que la GPU las acelera muchísimo... **siempre que tenga suficiente trabajo**. Factores que tienes que discutir:

- **Tamaño del batch:** con bs=1 cada paso es muy pequeño y la GPU está casi parada; dominan costes fijos (lanzar cada operación en la GPU, copiar el batch de la RAM a la GPU por PCIe, la sobrecarga de Python y de fastai en cada iteración). Con bs=256 hay mucho trabajo en paralelo y la GPU rinde de verdad.
- **Tamaño del modelo:** BaseNet es diminuta (unos pocos millones de multiplicaciones por imagen). Puede que el cuello de botella no sea la GPU, sino **la carga de datos en la CPU** (leer y decodificar los PNG, formar los batches). Si es así, la GPU apenas gana a la CPU.
- **Número de actualizaciones:** el bs cambia también la optimización. Con bs=1 hay 40 000 actualizaciones por época; con bs=256, unas 157. Con el mismo lr y las mismas épocas, la accuracy final **no** será la misma: hay que separar el efecto en el tiempo del efecto en el aprendizaje.

**Cómo hacerlo.** El enunciado pide cambiar el entorno a CPU (`Entorno de ejecución → Cambiar tipo → CPU`). Las salidas de las celdas que ya ejecutaste en GPU se conservan; vuelve a ejecutar la instalación, la descarga y el `DataBlock`, y después las celdas de CPU. No hace falta repetir todo el ejercicio: mide **throughput** (imágenes por segundo) con un número fijo de iteraciones y, si quieres, 1 o 2 épocas completas con bs=64.

```python
import time

def medir_throughput(bs, device, n_iter=100):
    """Imágenes por segundo en entrenamiento (forward + backward + step), con BaseNet y SGD.
    También mide cuánto tarda SOLO la carga de datos, para detectar cuellos de botella."""
    dls_t = CIFAR_100.dataloaders(path/'train', bs=bs, device=device)
    model = crear_BaseNet().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.1)
    loss_fn = nn.CrossEntropyLoss()
    model.train()

    def sincronizar():
        if device.type == 'cuda':
            torch.cuda.synchronize()     # la GPU es asíncrona: hay que esperar a que acabe

    # 1) Solo carga de datos
    it = iter(dls_t.train); next(it)     # el primer batch arranca los procesos de carga
    t0 = time.perf_counter()
    for _ in range(n_iter):
        xb, yb = next(it)
    sincronizar(); t_datos = time.perf_counter() - t0

    # 2) Entrenamiento completo
    it = iter(dls_t.train)
    xb, yb = next(it)                    # calentamiento: la 1ª iteración en GPU inicializa CUDA/cuDNN
    loss_fn(model(xb.as_subclass(torch.Tensor)), yb.as_subclass(torch.Tensor)).backward()
    sincronizar()
    t0, n = time.perf_counter(), 0
    for _ in range(n_iter):
        xb, yb = next(it)
        xb, yb = xb.as_subclass(torch.Tensor), yb.as_subclass(torch.Tensor)  # tensores PyTorch "puros"
        opt.zero_grad()
        loss_fn(model(xb), yb).backward()
        opt.step()
        n += xb.shape[0]
    sincronizar(); t_total = time.perf_counter() - t0
    return dict(device=device.type, bs=bs, img_por_s=n / t_total,
                pct_tiempo_en_carga=100 * t_datos / t_total,
                epoca_estimada_s=len(dls_t.train_ds) / (n / t_total))

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Hilos de CPU usados por PyTorch:', torch.get_num_threads())
res = [medir_throughput(bs, device, n_iter=200 if bs == 1 else 50) for bs in (1, 64, 256)]
display(pd.DataFrame(res).round(1))
```

Y un entrenamiento real corto para comparar el tiempo por época:

```python
set_seed(42, reproducible=True)
learn_t = Learner(CIFAR_100.dataloaders(path/'train', bs=64), crear_BaseNet(),
                  loss_func=CrossEntropyLossFlat(), opt_func=partial(SGD, mom=0.1), lr=0.1,
                  metrics=accuracy)
t0 = time.perf_counter(); learn_t.fit(2, lr=0.1); print(f'{(time.perf_counter()-t0)/2:.1f} s/época')
```

Ejecuta estas celdas en GPU y en CPU y resume en una tabla de texto:

| Entorno | bs | img/s | % del tiempo en carga de datos | s/época (estimado o medido) |
|---|---|---|---|---|
| GPU (T4) | 1 | … | … | … |
| GPU (T4) | 64 | … | … | … |
| GPU (T4) | 256 | … | … | … |
| CPU | 1 | … | … | … |
| CPU | 64 | … | … | … |
| CPU | 256 | … | … | … |

**Atajo opcional:** dentro del mismo entorno GPU puedes medir la CPU con `device=torch.device('cpu')` en la función anterior. Aclara en el texto que la CPU de un entorno GPU de Colab no tiene por qué ser la misma que la de un entorno CPU.

### 4.10 Eliminar las capas FC (0.5 puntos)

**Qué problema resuelve.** La primera FC espera exactamente 15·6·6 valores: si la imagen de entrada fuera de otro tamaño, el `Flatten` daría otro número y la red fallaría. Además, las FC tienen casi todos los parámetros.

**Dos formas de hacer BaseNet totalmente convolucional** (explica ambas y elige una para entrenar; si haces las dos, mejor):

**Opción A: "convolucionalizar" las FC (equivalente exacto).** Una FC que recibe un volumen C×H×W es lo mismo que una conv con kernel H×W y tantos filtros como neuronas; las FC siguientes son convs 1×1 (es la idea de las *Fully Convolutional Networks* de Long et al., 2015). **Mismo número de parámetros y misma capacidad**, por lo que el rendimiento debería ser prácticamente el mismo. Si se añade un GAP al final, acepta imágenes de cualquier tamaño.

```python
def crear_BaseNet_conv_equivalente():
    return nn.Sequential(
        *crear_BaseNet()[:8],                # las 8 primeras capas de BaseNet: 3 convs con activación y pooling
        nn.Conv2d(15, 250, kernel_size=6),   # 15x6x6 -> 250x1x1: equivale a Linear(540, 250)
        nn.ReLU(),
        nn.Conv2d(250, 125, kernel_size=1),  # equivale a Linear(250, 125)
        nn.ReLU(),
        nn.Conv2d(125, 100, kernel_size=1),  # equivale a Linear(125, 100)
        nn.AdaptiveAvgPool2d(1),             # con entradas mayores de 32x32 promedia las predicciones
        nn.Flatten())                        # (B, 100, 1, 1) -> (B, 100) logits
```

**Opción B: conv 1×1 + Global Average Pooling (lo que realmente elimina pesos).** Es la idea de *Network in Network* (Lin et al., 2014), usada en ResNet o DenseNet: una conv 1×1 produce **un mapa por clase** y el GAP promedia cada mapa para obtener un logit por clase.

```python
def crear_BaseNet_sinFC():
    return nn.Sequential(
        *crear_BaseNet()[:8],                # mismas capas convolucionales que BaseNet (hasta la 3ª sigmoide)
        nn.Conv2d(15, 100, kernel_size=1),   # 1x1: 15 canales -> 100 mapas, uno por clase (sin activación)
        nn.AdaptiveAvgPool2d(1),             # GAP: (B,100,6,6) -> (B,100,1,1)
        nn.Flatten())                        # (B,100): logits
```

Calcula los parámetros de la nueva capa con la fórmula de la conv ($100\cdot(1\cdot 1\cdot 15+1)$) y el total; compáralo con BaseNet y confírmalo con `summary()` / `desglose_parametros`. Después **entrena con el mismo protocolo** (mismo `DataBlock`, SGD lr=0.1 mom=0.1, 15 épocas, early stopping, bs=64) y evalúa igual que en 4.7.

**Qué discutir** (piensa en estos puntos antes de ver tus resultados):

- En la opción B el clasificador final es **lineal sobre solo 15 características** (las medias de los 15 canales). Es un cuello de botella enorme para separar 100 clases, así que lo esperable es **menor capacidad** y probablemente peor accuracy, aunque también menos riesgo de sobreajuste.
- El GAP descarta **dónde** está cada patrón (solo cuenta cuánto se activa en promedio). Las FC sí podían usar la posición.
- Se gana independencia del tamaño de entrada y una reducción drástica de parámetros. En redes con muchos canales (ResNet: 512 o 2048) el GAP funciona muy bien porque hay muchas características; aquí hay muy pocas.
- Si entrenas la opción A, comprueba que se comporta como BaseNet: es la misma función con otra forma de escribirla.
---

## 5. Ejercicio 2a: Mejoras sobre BaseNet (4 puntos)

### 5.1 Qué se pide

Diseñar una versión mejorada de BaseNet con **al menos un 65 % de accuracy en validación** (mismo 20 % de validación). Lo que se valora (lee bien el enunciado):

- **Sofisticación y originalidad** de la propuesta. Entrenar más épocas, por sí solo, no cuenta como mejora metodológica.
- **Justificar cada decisión** con evidencia empírica (tus experimentos) o con literatura.
- **Desarrollo incremental:** no vale presentar un modelo final "mágico". Hay que mostrar los pasos intermedios y qué aportó cada uno.
- **Explicar** por qué mejora (no solo constatar que mejora).
- Mostrar la **arquitectura final**, su `summary()` y el **desglose de parámetros**, y analizar los resultados igual que en el Ej. 1 (curvas, accuracy en train/valid/test, matrices de confusión).

### 5.2 Metodología: un experimento por cambio

Plan propuesto (cada paso parte del anterior y cambia **una cosa**). Es una propuesta razonada; puedes reordenarla o sustituir pasos por ideas tuyas, siempre que justifiques el orden.

| Paso | Cambio | Por qué (hipótesis) |
|---|---|---|
| 0 | BaseNet tal cual, resultado del Ej. 1 | Punto de partida |
| 1 | Optimizador: Adam (o SGD+momentum 0.9) con 1cycle y `lr_find` | Converger más rápido y mejor con el mismo número de épocas |
| 2 | Sigmoide/Tanh → ReLU; AvgPool → MaxPool | Evitar la saturación y el desvanecimiento del gradiente |
| 3 | Más profundidad y anchura: bloques tipo VGG (conv 3×3 + conv 3×3 + pool) | Más capacidad; varias 3×3 ven lo mismo que una grande con menos parámetros y más no linealidades |
| 4 | BatchNorm tras cada conv | Estabiliza el entrenamiento, permite lr mayores |
| 5 | GAP en lugar de Flatten + FC grandes | Menos parámetros en la cabecera, menos sobreajuste |
| 6 | Data augmentation | Reducir el sobreajuste que aparece al aumentar la capacidad |
| 7 | Dropout, weight decay, label smoothing | Más regularización si sigue habiendo distancia train/valid |
| 8 | Conexiones residuales (tipo ResNet) | Entrenar redes más profundas sin degradación |
| 9 | (Opcional) MixUp/CutMix, más épocas, TTA | Exprimir el modelo final |

**Mantén fijo** todo lo demás: misma partición, misma semilla y, salvo en el paso de "más épocas", el mismo número de épocas (por ejemplo 15–20 para los pasos intermedios). Así las diferencias se deben a los cambios.

### 5.3 Datos para el Ejercicio 2

```python
def crear_dls_cifar(bs=128, augment=False, stats=cifar_stats):
    """DataLoaders de CIFAR-100 con la MISMA partición que en el Ej. 1 (RandomSplitter con seed=42).
    stats: estadísticas de normalización. Entrenando desde cero tiene sentido usar las del propio
    CIFAR (cifar_stats) en vez de las de ImageNet; justifícalo si lo cambias."""
    batch_tfms = [Normalize.from_stats(*stats)]
    if augment:
        # Augmentation en GPU y SOLO en entrenamiento:
        #  - volteo horizontal (un coche volteado sigue siendo un coche)
        #  - recortes aleatorios del 75-100 % del área reescalados a 32x32 (traslaciones/zoom)
        #  - rotaciones pequeñas y cambios de brillo/contraste
        #  - max_warp=0: las deformaciones de perspectiva en 32x32 destruyen demasiada información
        batch_tfms = [*aug_transforms(size=32, min_scale=0.75, max_rotate=10., max_zoom=1.1,
                                      max_warp=0., max_lighting=0.2, pad_mode='reflection')] + batch_tfms
    db = DataBlock(blocks=(ImageBlock, CategoryBlock),
                   get_items=get_image_files,
                   get_y=parent_label,
                   splitter=RandomSplitter(valid_pct=0.2, seed=42),
                   batch_tfms=batch_tfms)
    return db.dataloaders(path/'train', bs=bs)

dls2 = crear_dls_cifar(bs=128, augment=False)
dls2_aug = crear_dls_cifar(bs=128, augment=True)
dls2_aug.train.show_batch(max_n=12, unique=True)   # misma imagen con distintas transformaciones
```

**Data augmentation, en concreto:** las transformaciones se generan al vuelo, de modo que en cada época la red ve versiones distintas de cada imagen. No aumenta el número de imágenes guardadas: aumenta la **variabilidad** de lo que ve. Efecto típico en las curvas: la accuracy de train sube más despacio (es más difícil) y la de validación sube más; la distancia entre ambas (sobreajuste) se reduce.

### 5.4 Función para lanzar experimentos y guardar resultados

```python
resultados_2a = []   # una fila por experimento: será tu tabla de ablación

def experimento(nombre, crear_modelo, dls, epochs, lr=None, opt_func=Adam,
                loss_func=None, wd=None, cbs=None, fp16=True):
    """Entrena un modelo nuevo con 1cycle y registra resultados. crear_modelo es una FUNCIÓN
    (no un modelo) para que cada experimento empiece con pesos nuevos y con la misma semilla."""
    set_seed(42, reproducible=True)
    learn = Learner(dls, crear_modelo(),
                    loss_func=loss_func or CrossEntropyLossFlat(),
                    opt_func=opt_func,
                    metrics=[accuracy, top_k_accuracy, F1Score(average='weighted')])
    if fp16:
        learn.to_fp16()                     # precisión mixta: ~2x más rápido en T4, menos memoria
    learn.recorder.train_metrics = True
    if lr is None:
        lr = float(learn.lr_find(show_plot=True).valley)   # punto de partida razonable
        print(f'lr elegido: {lr:.2e}')
    hist = HistoryCallback()
    t0 = time.perf_counter()
    learn.fit_one_cycle(epochs, lr_max=lr, wd=wd, cbs=L(cbs) + [hist])
    t = time.perf_counter() - t0
    plot_history(hist, titulo=nombre)       # curvas antes de evaluar (ver trampa 2 de 2.6)
    val = evaluar_clasificacion(learn, dls.valid, 'valid')
    resultados_2a.append(dict(experimento=nombre, params=count_params(learn.model)[0],
                              epocas=len(hist.rows), lr=lr, tiempo_s=round(t, 1),
                              train_acc_final=hist.rows[-1].get('train_accuracy'),
                              val_acc=val['accuracy'], val_top5=val['top5'],
                              val_f1w=val['f1_weighted']))
    display(pd.DataFrame(resultados_2a).round(4))
    return learn
```

**Ojo con las comparaciones:** si en un paso usas `lr_find`, el lr cambia entre experimentos. Es razonable (cada arquitectura tiene su lr adecuado), pero dilo en el texto.

### 5.5 Bloques de construcción

```python
def conv_bn_relu(ni, nf, ks=3, stride=1, bn=True):
    """Conv -> (BatchNorm) -> ReLU. Con BN, la conv no necesita bias: el beta de BN hace de sesgo.
    padding=ks//2 mantiene el tamaño espacial con stride 1."""
    capas = [nn.Conv2d(ni, nf, ks, stride=stride, padding=ks // 2, bias=not bn)]
    if bn:
        capas.append(nn.BatchNorm2d(nf))
    capas.append(nn.ReLU())
    return nn.Sequential(*capas)

class ResBlock(nn.Module):
    """Bloque residual: salida = x + F(x), con F = dos conv 3x3 con BN y ReLU.
    El 'atajo' (skip connection) deja pasar el gradiente directamente hacia atrás, de modo que
    añadir bloques no empeora el entrenamiento: en el peor caso F(x) ≈ 0 y el bloque es la identidad."""
    def __init__(self, nf):
        super().__init__()
        self.f = nn.Sequential(conv_bn_relu(nf, nf), conv_bn_relu(nf, nf))
    def forward(self, x):
        return x + self.f(x)
```

### 5.6 Pasos 1 y 2: activaciones y optimizador

```python
def crear_BaseNet_relu():
    "BaseNet con ReLU en todas las capas y MaxPool en ambos poolings (mismos tamaños y parámetros)."
    return nn.Sequential(
        nn.Conv2d(3, 5, 11, padding=5), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(5, 10, 7, padding=3), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(10, 15, 3), nn.ReLU(),
        nn.Flatten(), nn.Linear(540, 250), nn.ReLU(),
        nn.Linear(250, 125), nn.ReLU(), nn.Linear(125, 100))

learn_p1 = experimento('P1 BaseNet + Adam 1cycle', crear_BaseNet, dls2, epochs=15)
learn_p2 = experimento('P2 ReLU + MaxPool', crear_BaseNet_relu, dls2, epochs=15)
```

Así separas el efecto del optimizador (P0 → P1, misma red) del efecto de la activación (P1 → P2, mismo optimizador). Ten en cuenta que P0 usaba bs=64, normalización de ImageNet y `fit`; dilo al comparar, o repite P0 con `dls2` para que solo cambie el optimizador. Qué explicar: Adam con 1cycle adapta el paso por parámetro y empieza con un calentamiento que evita divergir; con ReLU el gradiente llega mejor a las primeras capas (derivada 1).

### 5.7 Pasos 3 a 5: profundidad, anchura, BatchNorm y GAP

```python
def crear_vgg_cifar(anchos=(64, 128, 256), bn=True, p_drop=0.0, n_clases=100):
    """Red tipo VGG para 32x32: por cada ancho, dos conv 3x3 y un MaxPool (32 -> 16 -> 8 -> 4).
    Cabecera: GAP + Dropout + una FC. Duplicar canales al reducir la resolución mantiene
    aproximadamente constante el coste por capa (convención de VGG/ResNet)."""
    capas, ni = [], 3
    for nf in anchos:
        capas += [conv_bn_relu(ni, nf, bn=bn), conv_bn_relu(nf, nf, bn=bn), nn.MaxPool2d(2)]
        ni = nf
    capas += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(p_drop), nn.Linear(ni, n_clases)]
    return nn.Sequential(*capas)

learn_p3 = experimento('P3 VGG sin BN', partial(crear_vgg_cifar, bn=False), dls2, epochs=15)
learn_p4 = experimento('P4 VGG + BN',   partial(crear_vgg_cifar, bn=True),  dls2, epochs=15)
```

Qué observar y explicar:

- **P3:** la red tiene ya bastantes parámetros (del orden de un millón). Es probable que la accuracy de train suba mucho más que la de validación: **sobreajuste**. Eso motiva los pasos de regularización.
- **P4:** BN suele acelerar mucho la convergencia y permite que `lr_find` sugiera lr mayores. Comenta las curvas: ¿converge antes? ¿es más estable?
- **GAP frente a Flatten:** si quieres que este punto sea un paso propio de la ablación, haz una variante con `nn.Flatten()` + `nn.Linear(256*4*4, 512)` + `nn.Linear(512, 100)` y compara parámetros y sobreajuste.

### 5.8 Pasos 6 y 7: data augmentation y regularización

```python
learn_p6 = experimento('P6 VGG + BN + augmentation', crear_vgg_cifar, dls2_aug, epochs=20)

learn_p7 = experimento('P7 + Dropout 0.3 + label smoothing',
                       partial(crear_vgg_cifar, p_drop=0.3), dls2_aug, epochs=20,
                       loss_func=LabelSmoothingCrossEntropyFlat(eps=0.1))
```

- **Weight decay:** el Adam de fastai ya usa wd=0.01 desacoplado. Si cambias a SGD con momentum (`opt_func=partial(SGD, mom=0.9)`), usa un wd del orden de 5e-4 (`wd=5e-4`). Es una decisión que tienes que justificar.
- **Label smoothing:** reduce la sobreconfianza; la `valid_loss` deja de ser directamente comparable con la de los experimentos sin smoothing (compara la accuracy, no la loss).
- **Early stopping** con 1cycle: el lr baja al final del ciclo, así que la validación suele mejorar justo al final; un early stopping agresivo puede cortar antes de esa fase. Si lo usas, explica esta interacción.

### 5.9 Paso 8: conexiones residuales (modelo tipo ResNet-9)

Arquitectura inspirada en la ResNet-9 que se popularizó en DAWNBench para CIFAR (entrenamiento rápido y preciso). Es un buen candidato a modelo final, pero **adáptala y justifica tus cambios**:

```python
def crear_resnet9(n_clases=100, p_drop=0.2):
    return nn.Sequential(
        conv_bn_relu(3, 64),                          # 64 x 32 x 32  (preparación)
        conv_bn_relu(64, 128), nn.MaxPool2d(2),       # 128 x 16 x 16
        ResBlock(128),                                # residual a 16x16
        conv_bn_relu(128, 256), nn.MaxPool2d(2),      # 256 x 8 x 8
        conv_bn_relu(256, 512), nn.MaxPool2d(2),      # 512 x 4 x 4
        ResBlock(512),                                # residual a 4x4
        nn.AdaptiveMaxPool2d(1), nn.Flatten(),        # 512 (max global: "¿aparece el patrón?")
        nn.Dropout(p_drop),
        nn.Linear(512, n_clases))

learn_p8 = experimento('P8 ResNet-9 + aug + LS', crear_resnet9, dls2_aug, epochs=30,
                       loss_func=LabelSmoothingCrossEntropyFlat(eps=0.1))
```

Por qué funciona (explícalo con tus palabras): las conexiones residuales (He et al., 2016) hacen que cada bloque aprenda una **corrección** sobre su entrada (F(x) = salida − x) en lugar de la transformación completa; el gradiente tiene un camino directo hacia las primeras capas, por lo que se pueden apilar más capas sin que el entrenamiento se degrade. Con BN, augmentation y 1cycle, este tipo de red suele superar con holgura el 65 % en CIFAR-100 en unas 30 épocas; compruébalo con tus propios resultados.

### 5.10 Paso 9 (opcional): exprimir el modelo final

```python
# MixUp: mezcla pares de imágenes y sus etiquetas (x = λ·x1 + (1-λ)·x2). Regulariza mucho;
# suele necesitar más épocas. CutMix pega un recorte de una imagen en otra.
learn_p9 = experimento('P9 ResNet-9 + MixUp', crear_resnet9, dls2_aug, epochs=40, cbs=[MixUp()])

# TTA (test-time augmentation): promedia las predicciones de varias versiones aumentadas
# de cada imagen de validación. No cambia el modelo, solo la inferencia.
preds_tta, targs = learn_p8.tta(dl=learn_p8.dls.valid)
print('Accuracy con TTA:', accuracy(preds_tta, targs).item())
```

### 5.11 Modelo final: arquitectura, parámetros y evaluación completa

```python
# summary() en un Learner aparte y sin entrenar (summary hace un forward y puede alterar
# el Recorder; así no tocas el historial del modelo bueno). Colócalo ANTES del entrenamiento final.
Learner(dls2_aug, crear_resnet9(), loss_func=CrossEntropyLossFlat()).summary()
```

```python
learn_final = learn_p8                   # o el que elijas, justificando por qué
print(learn_final.model)                 # arquitectura final, explícita
display(desglose_parametros(learn_final.model))
print('Total / entrenables:', count_params(learn_final.model))

# Misma evaluación que en el Ej. 1: accuracy en train/valid/test y matrices de confusión
dl_tr = learn_final.dls.test_dl(learn_final.dls.train_ds.items, with_labels=True)
dl_te = learn_final.dls.test_dl(files_test, with_labels=True)
display(pd.DataFrame([evaluar_clasificacion(learn_final, d, n) for n, d in
                      [('train', dl_tr), ('valid', learn_final.dls.valid), ('test', dl_te)]]).round(4))
```

Las curvas del modelo final ya las tienes de `plot_history` (se dibujan dentro de `experimento`, antes de evaluar).

### 5.12 Cómo presentar el Ejercicio 2a

1. Tabla de ablación final (`pd.DataFrame(resultados_2a)`): experimento, parámetros, épocas, tiempo, accuracy de train y validación, top-5 y F1.
2. Para cada paso, un párrafo: hipótesis → resultado → explicación (citando teoría o artículos: Ioffe y Szegedy 2015 para BN, Srivastava et al. 2014 para Dropout, He et al. 2016 para ResNet, Smith 2018 para 1cycle, Zhang et al. 2018 para MixUp, Szegedy et al. 2016 para label smoothing).
3. Arquitectura final dibujada o en tabla (capa, salida, parámetros) y su `summary()`.
4. Discusión final: qué cambio aportó más, qué no funcionó y por qué crees que no funcionó (los resultados negativos también cuentan si se analizan), y coste en tiempo y parámetros.

---

## 6. Ejercicio 2b: Visualización de filtros y mapas de activación (1 punto)

### 6.1 Qué se pide y conceptos

1. Visualizar **al menos 8 filtros RGB de la primera capa convolucional** del modelo mejorado.
2. Elegir **una imagen de validación** y visualizar **al menos 4 mapas de activación en tres profundidades** distintas, indicando las **dimensiones de los tensores**, **cómo se eligieron los canales** y **qué cambia con la profundidad**. Las capas se eligen y justifican según **tu** arquitectura del 2a.

Distingue bien dos cosas (lo pide el enunciado):

- **Filtros (pesos):** son parámetros del modelo (`conv.weight`), **no dependen de la imagen**. Los de la primera capa tienen forma `(C_out, 3, k, k)`: cada uno es una pequeña imagen RGB que se puede dibujar. Muestran a qué patrones de color y orientación responde la primera capa.
- **Mapas de activación:** son las **salidas** de una capa para una imagen concreta, forma `(1, C, H, W)`. Indican dónde y cuánto se activa cada canal en esa imagen.

Lo que se espera ver (Zeiler y Fergus, 2014): en la primera capa, detectores de bordes con distintas orientaciones y manchas de color; en capas intermedias, texturas y combinaciones de bordes; en capas profundas, mapas de baja resolución que se activan en regiones del objeto (partes) y son más abstractos y dispersos.

### 6.2 Filtros de la primera capa

```python
model = learn_final.model.eval()
conv1 = next(m for m in model.modules() if isinstance(m, nn.Conv2d))   # primera Conv2d del modelo
W = conv1.weight.detach().cpu().float()                                # (C_out, 3, k, k)
print('Forma de los filtros de la primera capa:', tuple(W.shape))

n = 16                                                                  # al menos 8
fig, axs = plt.subplots(2, n // 2, figsize=(2 * n // 2, 4.5))
for i, ax in enumerate(axs.flat):
    w = W[i]
    w = (w - w.min()) / (w.max() - w.min() + 1e-8)   # min-max POR FILTRO a [0,1] para poder verlo
    ax.imshow(w.permute(1, 2, 0).numpy(), interpolation='nearest')    # (k,k,3); 'nearest' sin suavizar
    ax.set_title(f'filtro {i}', fontsize=9); ax.axis('off')
plt.suptitle('Filtros RGB de la primera capa convolucional'); plt.tight_layout(); plt.show()
```

Cosas a comentar:

- Con kernels de 3×3 cada filtro tiene solo 9 píxeles: los patrones serán muy simples (gradientes en una dirección, puntos de color). Con kernels grandes (como el 11×11 de BaseNet) se ven mejor los bordes orientados. Si te sirve, compara con los filtros de BaseNet del Ej. 1.
- La normalización min-max es **por filtro**: los colores son relativos, no absolutos. Además la entrada está normalizada (media 0 por canal), así que un filtro "rojo" significa "más rojo que la media".

### 6.3 Mapas de activación con *forward hooks*

Un **forward hook** es una función que PyTorch ejecuta justo después del `forward` de una capa y que recibe su salida. Permite capturar activaciones intermedias sin modificar el modelo.

```python
# 1) Mira la estructura para elegir las capas (los nombres dependen de TU arquitectura)
for nombre, m in model.named_children():
    print(nombre, type(m).__name__)

# 2) Elige tres profundidades y justifícalo. Ejemplo para la ResNet-9 de 5.9:
capas = {'temprana (32x32)': model[0],    # primer conv_bn_relu: 64 canales a resolución completa
         'media (16x16)':    model[3],    # ResBlock(128)
         'profunda (4x4)':   model[8]}    # ResBlock(512)

activaciones = {}
def guardar(nombre):
    def hook(modulo, entrada, salida):
        activaciones[nombre] = salida.detach().cpu().float().clone()   # clone: por si hay ops in-place después
    return hook

handles = [m.register_forward_hook(guardar(n)) for n, m in capas.items()]

# 3) Una imagen de validación, preprocesada exactamente igual que en el entrenamiento
f = learn_final.dls.valid_ds.items[0]
x = first(learn_final.dls.test_dl([f]))[0]           # (1, 3, 32, 32), normalizada y en el device
with torch.no_grad():
    pred = model(x).argmax(1).item()
for h in handles:
    h.remove()                                       # quita los hooks: si no, se quedan para siempre

print('Imagen:', f.name, '| clase real:', parent_label(f), '| predicha:', learn_final.dls.vocab[pred])
for n, a in activaciones.items():
    print(f'{n:<20} {tuple(a.shape)}')                 # (1, C, H, W) en cada profundidad
```

```python
# 4) Elegir canales y dibujar. Criterio propuesto: los 4 canales con MAYOR activación media
#    para esta imagen (los que "más responden" a ella). Alternativas: los de mayor varianza
#    espacial, o canales al azar con semilla. Explica el criterio que uses.
PILImage.create(f).show(title='Imagen original'); plt.show()

k = 4
fig, axs = plt.subplots(len(activaciones), k, figsize=(3 * k, 3 * len(activaciones)))
for fila, (n, a) in enumerate(activaciones.items()):
    a = a[0]                                          # (C, H, W)
    top = a.mean(dim=(1, 2)).topk(k).indices          # índices de los canales más activos
    for col, c in enumerate(top):
        axs[fila, col].imshow(a[c], cmap='viridis')
        axs[fila, col].set_title(f'{n}\ncanal {c.item()}', fontsize=9)
        axs[fila, col].axis('off')
plt.tight_layout(); plt.show()
```

Qué comentar:

- **Dimensiones:** la resolución espacial baja con la profundidad (32 → 16 → 4) y el número de canales sube (64 → 128 → 512). Relaciónalo con el campo receptivo: cada píxel de un mapa profundo "ve" una región grande de la imagen original.
- **Temprana:** los mapas aún se parecen a la imagen (bordes, zonas de un color).
- **Media:** respuestas a texturas o partes; menos parecidas a la imagen.
- **Profunda:** mapas de 4×4, abstractos y dispersos: pocos canales muy activos, que codifican conceptos de alto nivel útiles para separar clases.
- Si usas activaciones después de ReLU, son ≥ 0; muchos canales estarán a cero en una imagen dada (representaciones dispersas).
- Opcional, para nota: repite con otra imagen de otra clase y comprueba si los canales más activos cambian.
---

## 7. Ejercicio 3: Transfer learning con ResNet50 para estimar la edad (5 puntos)

### 7.1 Qué se pide

Dataset: *SPR X-Ray Age Prediction Challenge* (Kaggle), versión procesada a 224×224. 6 702 radiografías de tórax para entrenamiento y 4 000 para test, con edades de 18 a 89 años. Es un problema de **regresión**: la salida es un número.

Requisitos generales:

- **25 % de entrenamiento para validación.**
- Evaluar como mínimo con **MSE, MAE y R²**.
- **Justificar la función de pérdida** y demás decisiones.
- En **cada apartado**, `summary()` indicando qué capas y parámetros se entrenan y cuáles están congelados.
- En 3.1 a 3.4, la cabecera personalizada es **solo un `Flatten` seguido de una única capa FC** (sin pooling). La restricción no se aplica a la cabecera por defecto de fastai (pregunta de 3.2) ni al 3.5.

| Apartado | Modelo de partida | Qué se entrena | Épocas | Puntos |
|---|---|---|---|---|
| 3.1 | ResNet50 aleatoria | Todo (desde cero) | 15 | 0.75 |
| 3.2 | ResNet50 de ImageNet | Solo la cabecera (extractor) + 2 preguntas | 15 | 1.25 |
| 3.3 | ResNet50 de ImageNet | Cabecera 5 + toda la red 10 (fine-tuning) | 15 | 0.75 |
| 3.4 | ResNet50 de ImageNet | Igual que 3.3, pero como clasificación en 72 clases | 15 | 1 |
| 3.5 | Arquitectura alternativa, más pequeña | Libre (justificado) | 15 | 1 |
| 3.6 | Conclusiones | – | – | 0.25 |

### 7.2 Datos

```python
def get_items_ordenados(p):
    "Lista de imágenes ORDENADA: garantiza la misma partición en todos los apartados."
    return sorted(get_image_files(p))

dtblk = DataBlock(
    blocks=(ImageBlock, RegressionBlock),            # entrada imagen (RGB), salida un número real
    get_items=get_items_ordenados,
    get_y=label_func,                                # edad leída del CSV a partir del nombre del fichero
    splitter=RandomSplitter(valid_pct=0.25, seed=42),# 25 % para validación (lo pide el enunciado)
    item_tfms=Resize(224),                           # ya miden 224x224; así nos aseguramos
    batch_tfms=[*aug_transforms(do_flip=False, max_rotate=5., max_zoom=1.05,
                                max_warp=0., max_lighting=0.1),
                Normalize.from_stats(*imagenet_stats)])
dls = dtblk.dataloaders(train_path, bs=64)
dls.show_batch(max_n=24)

xb, yb = dls.one_batch()
print(xb.shape, yb.shape, yb.dtype, yb[:5])          # (64, 3, 224, 224), (64,), float32
print('Entrenamiento:', len(dls.train_ds), '| Validación:', len(dls.valid_ds))
test_files = sorted(get_image_files(test_path))
```

Decisiones que tienes que justificar:

- **`RegressionBlock`:** convierte la edad en un `float` y le dice a fastai que es regresión (sin vocabulario de clases).
- **3 canales:** las radiografías son en escala de grises, pero `ImageBlock` las carga como RGB (el gris se replica en los 3 canales). Así encajan con ResNet50, que espera 3 canales y se preentrenó en color.
- **Normalización de ImageNet:** los pesos preentrenados esperan esa distribución de entrada. Además, `vision_learner` con `pretrained=False` **no** añade la normalización: ponerla en el `DataBlock` garantiza que los cinco apartados usan el mismo preprocesado.
- **Augmentation conservadora y sin volteo horizontal:** una radiografía de tórax tiene asimetrías anatómicas (el corazón está a la izquierda); voltearla genera imágenes poco realistas. Rotaciones pequeñas, un poco de zoom y de brillo sí son plausibles (pequeñas diferencias de posicionamiento y de exposición). Si prefieres no usar augmentation, justifícalo; lo importante es usar **el mismo `dls` en 3.1–3.5** para que las comparaciones sean justas.
- **Lista ordenada:** el orden en que `get_image_files` devuelve los ficheros depende del sistema de archivos. Ordenándola, `RandomSplitter(seed=42)` da siempre la misma partición (lo necesitarás en 3.4, que usa otro `DataBlock`).

**Elección de la función de pérdida (justifícala en el texto):**

- `MSELossFlat()`: penaliza mucho los errores grandes; es la pérdida estándar de la regresión y la que optimiza directamente el MSE y el R².
- `L1LossFlat()` (MAE): más robusta a outliers (edades raras, etiquetas ruidosas) y directamente interpretable en años.

Cualquiera de las dos es defendible; elige una, explica por qué y úsala en 3.1–3.3 para poder comparar. Ten en cuenta la escala: con edades de 18–89 la MSE inicial puede rondar los miles (la red empieza prediciendo valores cercanos a 0). No es un error, pero explica la forma de las primeras épocas en las curvas.

### 7.3 La cabecera "Flatten + una FC"

El cuerpo de ResNet50 (lo que queda al quitar el `avgpool` y la `fc` originales) produce un volumen de **2048 × 7 × 7** para una entrada de 224×224 (5 reducciones de resolución ×2: 224/32 = 7). Compruébalo:

```python
cuerpo = nn.Sequential(*list(resnet50().children())[:-2])    # ResNet50 sin avgpool ni fc
with torch.no_grad():
    print(cuerpo(torch.zeros(1, 3, 224, 224)).shape)          # torch.Size([1, 2048, 7, 7])

def cabecera_fc(n_out, nf=2048, hw=7):
    "Cabecera exigida en 3.1–3.4: solo Flatten + UNA capa FC (sin pooling)."
    return nn.Sequential(nn.Flatten(),                  # (B, 2048, 7, 7) -> (B, 100352)
                         nn.Linear(nf * hw * hw, n_out)) # 100352 -> n_out
```

Parámetros de la cabecera: $n_{out}\cdot(100352 + 1)$, es decir, 100 353 para regresión (1 salida) y $72 \cdot 100353$ para la clasificación de 3.4. Coméntalo: al no haber pooling, la FC tiene **un peso distinto para cada posición espacial** de cada canal; la cabecera "sabe" dónde está cada característica en la radiografía (lo cual puede ayudar, porque las radiografías están alineadas) pero tiene muchos parámetros para ~5 000 imágenes.

Métricas que vamos a registrar en cada época:

```python
metricas_reg = [mse, mae, R2Score()]   # R2Score se acumula sobre toda la validación en cada época
resultados_3 = []                       # tabla final para 3.5 y 3.6

def registrar(nombre, learn, t, extra=None):
    "Evalúa en validación y test y guarda parámetros totales/entrenables y tiempo."
    total, entrenables = count_params(learn.model)
    test_dl = learn.dls.test_dl(test_files, with_labels=True)
    for r in (evaluar_regresion(learn, learn.dls.valid, 'valid'),
              evaluar_regresion(learn, test_dl, 'test')):
        resultados_3.append(dict(apartado=nombre, params=total, entrenables_al_final=entrenables,
                                 tiempo_s=round(t, 1), **r, **(extra or {})))
    display(pd.DataFrame(resultados_3).round(3))
```

### 7.4 Apartado 3.1: ResNet50 desde cero

```python
set_seed(42, reproducible=True)
learn1 = vision_learner(dls, resnet50, pretrained=False,      # pesos ALEATORIOS
                        custom_head=cabecera_fc(1),
                        loss_func=MSELossFlat(),              # o L1LossFlat(): justifícalo
                        metrics=metricas_reg).to_fp16()
learn1.summary()                     # antes de entrenar: TODO entrenable (Trainable = True)
print('Total / entrenables:', count_params(learn1.model))
```

```python
lr1 = learn1.lr_find().valley
hist1 = HistoryCallback()
t0 = time.perf_counter()
learn1.fit_one_cycle(15, lr_max=lr1, cbs=hist1)
t1 = time.perf_counter() - t0
plot_history(hist1, '3.1 ResNet50 desde cero')
registrar('3.1 desde cero', learn1, t1)
show_regression_predictions(learn1)  # función de la plantilla
```

Qué esperar y comentar:

- ResNet50 tiene unos 23,5 millones de parámetros en el cuerpo; entrenarla desde cero con ~5 000 imágenes durante 15 épocas es muy poco. Es probable que el R² sea bajo (incluso negativo) y que la red tienda a predecir valores cercanos a la media.
- Compara con una referencia trivial: predecir siempre la edad media del entrenamiento da R² = 0 y un MAE que puedes calcular (`np.abs(y - y.mean()).mean()`). Incluirla en la tabla ayuda mucho a interpretar.

### 7.5 Apartado 3.2: ResNet50 como extractor de características

```python
set_seed(42, reproducible=True)
learn2 = vision_learner(dls, resnet50, pretrained=True,       # pesos de ImageNet
                        custom_head=cabecera_fc(1),           # la MISMA cabecera que en 3.1
                        loss_func=MSELossFlat(), metrics=metricas_reg,
                        train_bn=False,                       # BN del cuerpo también congelada
                        cbs=BnFreeze).to_fp16()               # y sus running_mean/var fijas
learn2.freeze()                      # vision_learner ya congela con pretrained=True; lo dejamos explícito
learn2.summary()                     # solo la Linear de la cabecera debe salir Trainable = True
print('Total / entrenables:', count_params(learn2.model))   # entrenables = 100 353
display(desglose_parametros(learn2.model).groupby('entrenable').params.sum())
```

```python
lr2 = learn2.lr_find().valley
hist2 = HistoryCallback()
t0 = time.perf_counter()
learn2.fit_one_cycle(15, lr_max=lr2, cbs=hist2)
t2 = time.perf_counter() - t0
plot_history(hist2, '3.2 Extractor de características (cabecera propia)')
registrar('3.2 extractor + cabecera FC', learn2, t2)
show_regression_predictions(learn2)
```

**Por qué `train_bn=False` + `BnFreeze`:** "usar ResNet50 como mero extractor" significa que el cuerpo no cambia nada. Por defecto fastai deja entrenables los parámetros de BatchNorm y, además, en modo entrenamiento BN actualiza sus medias móviles con los datos nuevos: el cuerpo cambiaría aunque esté "congelado". Con estas dos opciones el cuerpo queda totalmente fijo (lo comentan la teoría y la guía `P3_HG`). Explica tu elección.

#### Pregunta 1: la cabecera por defecto de fastai

Crea el learner **sin** `custom_head` y mira qué pone fastai:

```python
set_seed(42, reproducible=True)
learn2b = vision_learner(dls, resnet50, pretrained=True, n_out=1,
                         loss_func=MSELossFlat(), metrics=metricas_reg,
                         train_bn=False, cbs=BnFreeze).to_fp16()
print(learn2b.model[1])                                   # la cabecera por defecto
print('Entrenables:', count_params(learn2b.model)[1])
learn2b.summary()
```

Verás algo así (compruébalo en tu salida):

```
AdaptiveConcatPool2d   -> concatena avg-pool y max-pool global: 2048 -> 4096
Flatten
BatchNorm1d(4096)
Dropout(p=0.25)
Linear(4096 -> 512, bias=False)
ReLU
BatchNorm1d(512)
Dropout(p=0.5)
Linear(512 -> 1, bias=False)
```

Entrénala igual (15 épocas, mismo protocolo) y compara en una tabla: parámetros entrenables, MSE, MAE, R², tiempo. Puntos de discusión:

- **Pooling global** (la cabecera por defecto lo tiene): resume cada canal en 2 números (media y máximo) y descarta la posición; la cabecera propia conserva los 7×7 de cada canal.
- **No linealidad + capa oculta** (ReLU entre dos Linear): la cabecera por defecto puede modelar relaciones no lineales entre características; la propia es una regresión lineal sobre ellas.
- **Regularización** (BN + Dropout) en la cabecera por defecto; ninguna en la propia.
- **Número de parámetros entrenables:** calcula ambos y discute si "más parámetros" se traduce en mejores resultados o no, y por qué.
- (Opcional) La cabecera por defecto admite `y_range=(16, 92)`, que añade una sigmoide escalada para que la salida esté siempre en un rango plausible de edades. Si lo pruebas, explícalo.

#### Pregunta 2: ¿tiene sentido reutilizar pesos de clasificación para regresión?

Ideas para construir tu respuesta (con tus palabras):

- Lo que se transfiere es el **cuerpo**: un extractor de características visuales jerárquicas (bordes, texturas, formas, estructuras). Estas representaciones no son "de clasificación": son descripciones de la imagen que sirven para muchas tareas. Lo específico de la tarea está en la **cabecera** y en la **pérdida**, y esas sí se cambian.
- La regresión de la edad depende de rasgos visuales (densidad ósea, forma de las vértebras y costillas, calcificaciones, textura del parénquima): las características genéricas de bajo y medio nivel son útiles para describirlos.
- **Pero** hay una diferencia de dominio grande (fotos naturales en color frente a radiografías en gris): las capas profundas, más específicas de ImageNet, pueden transferir peor. Por eso el extractor congelado puede quedarse corto y el **fine-tuning** (3.3) suele ser mejor.
- Referencias: Yosinski et al. (2014), *How transferable are features in deep neural networks?*; Raghu et al. (2019), *Transfusion: Understanding Transfer Learning for Medical Imaging*.

### 7.6 Apartado 3.3: fine-tuning de toda la red (5 + 10 épocas)

```python
set_seed(42, reproducible=True)
learn3 = vision_learner(dls, resnet50, pretrained=True, custom_head=cabecera_fc(1),
                        loss_func=MSELossFlat(), metrics=metricas_reg).to_fp16()
learn3.summary()                      # fase 1: cuerpo congelado (BN entrenable por defecto, train_bn=True)
lr3 = learn3.lr_find().valley
hist3 = HistoryCallback()
t0 = time.perf_counter()
learn3.fine_tune(10, base_lr=lr3, freeze_epochs=5, cbs=hist3)   # 5 épocas cabecera + 10 toda la red
t3 = time.perf_counter() - t0
plot_history(hist3, '3.3 Fine-tuning (línea discontinua = se descongela el cuerpo)')
print('Entrenables tras descongelar:', count_params(learn3.model)[1])
registrar('3.3 fine-tuning', learn3, t3)
show_regression_predictions(learn3)
```

Qué hace exactamente `fine_tune(10, base_lr, freeze_epochs=5)` (explícalo):

1. **Fase 1 (5 épocas):** cuerpo congelado; se entrena la cabecera con 1cycle y `pct_start=0.99` (el lr sube casi todo el tiempo). La cabecera aleatoria aprende primero, sin estropear el cuerpo.
2. **Fase 2 (10 épocas):** se descongela todo y se entrena con 1cycle y **lr discriminativos** `slice(base_lr/200, base_lr/2)`: lr muy pequeño en las primeras capas y mayor en las últimas y en la cabecera.

Para el `summary()` de la fase 2 puedes hacer `learn3.unfreeze(); learn3.summary()` **en un learner nuevo** (no en el entrenado) o, simplemente, mostrar `count_params` después de entrenar, como en el código.

### 7.7 Apartado 3.4: la edad como clasificación en 72 clases

```python
edades = list(range(18, 90))                                   # 72 clases: 18, 19, ..., 89
dtblk_cls = DataBlock(
    blocks=(ImageBlock, CategoryBlock(vocab=edades)),          # vocab fijo: las 72 clases aunque falte alguna
    get_items=get_items_ordenados,
    get_y=label_func,
    splitter=RandomSplitter(valid_pct=0.25, seed=42),          # MISMA partición que en regresión
    item_tfms=Resize(224),
    batch_tfms=[*aug_transforms(do_flip=False, max_rotate=5., max_zoom=1.05,
                                max_warp=0., max_lighting=0.1),
                Normalize.from_stats(*imagenet_stats)])
dls_cls = dtblk_cls.dataloaders(train_path, bs=64)
assert list(dls_cls.valid_ds.items) == list(dls.valid_ds.items)   # comprobación: misma validación
print('Clases:', dls_cls.c)
```

Métricas: al menos **dos de clasificación** (accuracy y macro-F1, por ejemplo) y, para comparar con la regresión, **errores en años** convirtiendo la clase predicha en edad:

```python
EDADES = tensor(edades).float()

def _edad(idx, device):                   # índice de clase -> edad en años
    return EDADES.to(device)[idx]

def mae_anios(inp, targ):
    "MAE en años usando la clase más probable."
    return (_edad(inp.argmax(-1), inp.device) - _edad(targ, inp.device)).abs().mean()

def acierto_5anios(inp, targ):
    "Proporción de predicciones a 5 años o menos de la edad real."
    return ((_edad(inp.argmax(-1), inp.device) - _edad(targ, inp.device)).abs() <= 5).float().mean()

set_seed(42, reproducible=True)
learn4 = vision_learner(dls_cls, resnet50, pretrained=True,
                        custom_head=cabecera_fc(len(edades)),  # Flatten + Linear(100352, 72)
                        loss_func=CrossEntropyLossFlat(),
                        metrics=[accuracy, F1Score(average='macro'), mae_anios, acierto_5anios]).to_fp16()
learn4.summary()
lr4 = learn4.lr_find().valley
hist4 = HistoryCallback()
t0 = time.perf_counter()
learn4.fine_tune(10, base_lr=lr4, freeze_epochs=5, cbs=hist4)
t4 = time.perf_counter() - t0
plot_history(hist4, '3.4 Clasificación en 72 clases')
```

Convertir las predicciones en edades y calcular MSE, MAE y R² (dos formas de "decodificar"):

```python
def evaluar_clasif_como_regresion(learn, dl, nombre):
    probs, targs = learn.get_preds(dl=dl)                  # (N, 72) probabilidades softmax
    y_true = EDADES[targs].numpy()
    pred_argmax = EDADES[probs.argmax(1)].numpy()          # edad de la clase más probable
    pred_esperada = (probs * EDADES).sum(1).numpy()        # esperanza: sum_k p_k * edad_k
    filas = []
    for metodo, y_pred in [('argmax', pred_argmax), ('esperanza', pred_esperada)]:
        mse = mean_squared_error(y_true, y_pred)
        filas.append(dict(conjunto=nombre, decodificacion=metodo, MSE=mse, RMSE=np.sqrt(mse),
                          MAE=mean_absolute_error(y_true, y_pred), R2=r2_score(y_true, y_pred),
                          accuracy=(probs.argmax(1) == targs).float().mean().item(),
                          f1_macro=f1_score(targs, probs.argmax(1), average='macro')))
    return filas

test_dl_cls = learn4.dls.test_dl(test_files, with_labels=True)
display(pd.DataFrame(evaluar_clasif_como_regresion(learn4, learn4.dls.valid, 'valid') +
                     evaluar_clasif_como_regresion(learn4, test_dl_cls, 'test')).round(3))
show_classification_predictions(learn4)    # función de la plantilla (después de las curvas)
```

Qué discutir:

- **La entropía cruzada ignora el orden de las clases:** predecir 31 cuando la edad es 30 penaliza lo mismo que predecir 80. La regresión sí aprovecha que la edad es ordinal y continua.
- **Pocos ejemplos por clase** (~70 de media para ~5 000 imágenes), y muy pocos en los extremos (18–20, 85–89): clases desequilibradas.
- La **accuracy exacta será baja** (acertar el año exacto es muy difícil incluso para un radiólogo), pero el MAE puede ser razonable. Por eso la métrica de clasificación sola no cuenta toda la historia.
- **Esperanza frente a argmax:** la esperanza usa toda la distribución de probabilidad y suele dar menor MAE: es una forma de recuperar el carácter ordinal (es la idea de DEX, Rothe et al., 2015).
- Conclusión a priori: para una variable continua y ordenada como la edad, la **regresión** es la formulación más natural; la clasificación puede competir si se decodifica con la esperanza o se usan pérdidas ordinales.

### 7.8 Apartado 3.5: arquitectura alternativa, más pequeña

Objetivo: ver si un modelo **más pequeño** con una **cabecera diseñada para la tarea** compite con ResNet50 con menos parámetros y tiempo. No basta con cambiar hiperparámetros: tiene que haber **cambios arquitectónicos justificados**. Entrena **15 épocas** y compara rendimiento, número de parámetros y tiempo.

Ideas (elige y justifica):

| Idea | Por qué puede ayudar |
|---|---|
| Cuerpo más pequeño: ResNet18/34 (11–21 M), EfficientNet-B0 (~5 M), ConvNeXt-Tiny o RegNet (con `timm`) | Menos parámetros que sobreajustar con ~5 000 imágenes; más rápido |
| Pooling global (media + máximo) en vez de Flatten | Menos parámetros en la cabecera; robusto a pequeños desplazamientos |
| MLP con BN, Dropout y ReLU | Relación no lineal entre características y edad, con regularización |
| Salida acotada `SigmoidRange(16, 92)` | La predicción siempre está en un rango plausible; estabiliza el inicio del entrenamiento |
| Cabecera "edad esperada" (DEX) | Combina la estructura de la clasificación con una pérdida de regresión |
| Pérdida L1 o Huber | Robustez frente a etiquetas ruidosas o edades atípicas |

**Opción A: cuerpo pequeño + cabecera de regresión específica**

```python
class CabeceraEdad(nn.Module):
    """Pooling global (media + máximo) -> MLP con BN y Dropout -> salida acotada a un rango de edades."""
    def __init__(self, nf, n_oculta=256, p=0.3, y_range=(16, 92)):
        super().__init__()
        self.pool = AdaptiveConcatPool2d()                  # (B, nf, h, w) -> (B, 2nf, 1, 1)
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.BatchNorm1d(2 * nf), nn.Dropout(p),
            nn.Linear(2 * nf, n_oculta), nn.ReLU(),
            nn.BatchNorm1d(n_oculta), nn.Dropout(p / 2),
            nn.Linear(n_oculta, 1))
        self.salida = SigmoidRange(*y_range)                # y = low + (high-low)·sigmoide(z)
    def forward(self, x):
        return self.salida(self.mlp(self.pool(x)))

set_seed(42, reproducible=True)
learn5 = vision_learner(dls, resnet34, pretrained=True,
                        custom_head=CabeceraEdad(nf=512),   # ResNet18/34: 512 canales; ResNet50: 2048
                        loss_func=L1LossFlat(),             # justifícalo (o MSELossFlat para comparar igual)
                        metrics=metricas_reg).to_fp16()
learn5.summary()
lr5 = learn5.lr_find().valley
hist5 = HistoryCallback()
t0 = time.perf_counter()
learn5.fine_tune(10, base_lr=lr5, freeze_epochs=5, cbs=hist5)  # 15 épocas en total
t5 = time.perf_counter() - t0
plot_history(hist5, '3.5 ResNet34 + cabecera de edad')
registrar('3.5 ResNet34 + CabeceraEdad', learn5, t5)
```

**Opción B: cabecera de "edad esperada" (regresión a través de una distribución)**

```python
class CabeceraEdadEsperada(nn.Module):
    """Predice una distribución de probabilidad sobre las edades 18..89 y devuelve su esperanza.
    Se entrena con una pérdida de regresión (L1/MSE) sobre esa esperanza, usando el mismo dls de 3.1-3.3."""
    def __init__(self, nf, edades=range(18, 90), p=0.3):
        super().__init__()
        self.pool = AdaptiveConcatPool2d()
        self.fc = nn.Sequential(nn.Flatten(), nn.BatchNorm1d(2 * nf), nn.Dropout(p),
                                nn.Linear(2 * nf, len(edades)))
        self.register_buffer('edades', torch.tensor(list(edades), dtype=torch.float32))  # se mueve con el modelo
    def forward(self, x):
        probs = self.fc(self.pool(x)).softmax(dim=-1)          # (B, 72)
        return (probs * self.edades).sum(dim=-1, keepdim=True)  # (B, 1): edad esperada
```

Se usa igual que la opción A (`custom_head=CabeceraEdadEsperada(nf=512)`). Si usas un modelo de `timm` (por ejemplo `vision_learner(dls, 'convnext_tiny', ...)`), comprueba el número de canales del cuerpo con un batch de prueba antes de construir la cabecera, y asegúrate de que `timm` está instalado (`!pip install -q timm`).

**Comparación final (para 3.5 y 3.6):**

```python
tabla3 = pd.DataFrame(resultados_3)
display(tabla3[tabla3.conjunto == 'test'].sort_values('MAE').round(3))
```

Incluye una gráfica de **MAE frente a número de parámetros** (y/o frente a tiempo) para ver el compromiso entre precisión y coste. No es obligatorio superar a ResNet50: se valora la justificación y el análisis crítico.

### 7.9 Apartado 3.6: conclusiones

Guion para estructurar tu respuesta:

1. **Desde cero vs. preentrenado:** con pocos datos, partir de ImageNet gana claramente; entrenar 23 M de parámetros desde cero con ~5 000 imágenes y 15 épocas no es suficiente.
2. **Extractor vs. fine-tuning:** el extractor congelado es rápido y barato pero limitado por la diferencia de dominio; el fine-tuning adapta también las capas profundas al dominio de las radiografías.
3. **Regresión vs. clasificación:** la formulación debe respetar la naturaleza de la variable (continua y ordinal).
4. **Tamaño del modelo:** un modelo más pequeño con una cabecera adecuada puede rendir parecido con mucho menos coste.
5. **Recomendación para un problema nuevo:** empezar casi siempre por un modelo preentrenado con fine-tuning (primero cabecera, luego toda la red con lr discriminativos), una cabecera adecuada a la tarea, y validar con cuidado. Reservar el entrenamiento desde cero para cuando haya muchísimos datos o un dominio radicalmente distinto, y el extractor congelado para cuando el cómputo o los datos sean muy escasos.
---

## 8. Ejercicio 4A: DenseNet121 y Grad-CAM (2 puntos)

### 8.1 Qué se pide

Dataset **Oxford-IIIT Pet**: perros y gatos de 37 razas, con etiqueta de raza y máscara por píxel (*trimap*). Reglas comunes a 4A y 4B:

- Partición oficial `trainval` / `test`; **20 % de `trainval` para validación con semilla 42**, con **los mismos índices** en 4A y 4B (la plantilla ya los calcula: `trainval_files`, `test_files`, `valid_idxs`).
- Todas las imágenes a **224×224**.
- Ruta de datos: la que devuelve `untar_data(URLs.PETS)` (excepción a la regla de Drive).

Apartados de 4A:

| Apartado | Qué hay que hacer | Puntos |
|---|---|---|
| 4.A.1 | DenseNet121 preentrenada, cabecera **GAP + una FC**, fine-tuning **1 época de cabecera + 5 de red completa**; `summary()`, parámetros entrenables, accuracy y macro-F1 en el **test oficial**; ¿por qué tanta accuracy tras 1 época? | 0.5 |
| 4.A.2 | Grad-CAM sobre el **último bloque convolucional**; ≥ 8 imágenes de test (aciertos y errores); en los errores, CAM de la clase predicha **y** de la real; comparar con las máscaras | 1 |
| 4.A.3 | Explicar DenseNet121 (conexiones densas, bloques densos, transiciones, *growth rate*) y su diferencia con ResNet | 0.25 |
| 4.A.4 | Limitaciones de la explicabilidad (Ghassemi et al., 2021) + explicabilidad vs. interpretabilidad | 0.25 |

### 8.2 4.A.1: datos y modelo

**Una decisión importante para todo el ejercicio:** usa el **mismo redimensionado determinista** que la plantilla usa para las máscaras (`Resize(224, method=ResizeMethod.Pad, pad_mode=PadMode.Zeros)`: escala sin deformar y rellena con negro). Así, en 4.A.2 el mapa de Grad-CAM, la imagen y la máscara estarán **alineados píxel a píxel**. Si usas un recorte o un "squish" para clasificar, la comparación con la máscara deja de ser válida.

```python
resize_pad = Resize(224, method=ResizeMethod.Pad, pad_mode=PadMode.Zeros)

pet_classification = DataBlock(
    blocks=(ImageBlock, CategoryBlock),
    get_y=breed_label,                         # raza a partir del nombre del fichero
    splitter=IndexSplitter(valid_idxs),        # los MISMOS índices de validación que en 4B
    item_tfms=resize_pad,                      # 224x224 sin deformar (igual que las máscaras)
    batch_tfms=[*aug_transforms(size=224),     # augmentation solo en train (volteo, rotación, zoom, luz)
                Normalize.from_stats(*imagenet_stats)])

dls_cls = pet_classification.dataloaders(trainval_files, bs=32, num_workers=NUM_WORKERS)
dls_cls.show_batch(max_n=12)
print('Clases:', len(dls_cls.vocab), '| train:', len(dls_cls.train_ds), '| valid:', len(dls_cls.valid_ds))
```

Como `get_items` no se define, el `DataBlock` usa directamente la lista que le pasas (`trainval_files`), y `IndexSplitter` interpreta `valid_idxs` como posiciones dentro de esa lista.

**La cabecera (GAP + una FC) y sus dimensiones.** El cuerpo de DenseNet121 (`features`) devuelve un volumen de **1024 × 7 × 7** para entradas de 224×224. Detalle importante: en la DenseNet original de torchvision, el `forward` aplica una **ReLU después de `features`** (`F.relu(features)`) y **antes** del pooling, y esa ReLU **no es un módulo** de `features`. Cuando fastai corta el cuerpo, esa ReLU se pierde; si quieres reproducir el diseño original, ponla al principio de tu cabecera (no tiene parámetros, así que sigue siendo "GAP + una FC"). Justifícalo en el texto.

```python
n_classes = len(dls_cls.vocab)

custom_head_cls = nn.Sequential(
    nn.ReLU(),                        # la ReLU que DenseNet aplica tras norm5 en su forward original
    nn.AdaptiveAvgPool2d(1),          # GAP: (B, 1024, 7, 7) -> (B, 1024, 1, 1)
    nn.Flatten(),                     # (B, 1024)
    nn.Linear(1024, n_classes))       # 1024·37 + 37 parámetros: un logit por raza

learn_cls = vision_learner(dls_cls, densenet121, pretrained=True,
                           custom_head=custom_head_cls,
                           loss_func=CrossEntropyLossFlat(),
                           metrics=[accuracy, F1Score(average='macro')])
if USE_FP16:
    learn_cls.to_fp16()
learn_cls.summary()                   # fase congelada: ¿qué sale como Trainable?
print('Total / entrenables:', count_params(learn_cls.model))
```

Justificación de las dimensiones (explícala): 1024 entradas porque es el número de canales del último bloque denso (lo verás en el `summary()`), y 37 salidas porque hay 37 razas. Con GAP la cabecera tiene muy pocos parámetros y no depende de la posición del animal en la imagen.

```python
lr_cls = learn_cls.lr_find().valley
hist_cls = HistoryCallback()
learn_cls.fine_tune(5, base_lr=lr_cls, freeze_epochs=1, cbs=hist_cls)   # 1 cabecera + 5 red completa
plot_history(hist_cls, '4.A.1 DenseNet121')
print('Entrenables tras descongelar:', count_params(learn_cls.model)[1])

# Evaluación en el TEST OFICIAL (no en validación)
test_dl_cls = dls_cls.test_dl(test_files, with_labels=True)
probs_test, targs_test = learn_cls.get_preds(dl=test_dl_cls)
pred_test = probs_test.argmax(1)
print(f'Test accuracy: {accuracy_score(targs_test, pred_test):.4f}')
print(f'Test macro-F1: {f1_score(targs_test, pred_test, average="macro"):.4f}')
```

**¿Por qué la accuracy de validación es altísima tras 1 sola época de cabecera?** Ideas para tu respuesta:

- ImageNet-1k contiene **más de un centenar de razas de perro y varias de gato** (por ejemplo persa, siamés, "Egyptian cat", beagle, boxer, chihuahua, pug, samoyedo, San Bernardo...). Muchas clases de Oxford-IIIT Pet coinciden o se parecen mucho a clases de ImageNet.
- Por tanto, las características del cuerpo preentrenado **ya separan las razas**: basta con aprender una frontera lineal sobre ellas (un *linear probe*), algo que una FC aprende en muy pocas iteraciones.
- Las imágenes son del mismo tipo que las de ImageNet (fotos naturales de Flickr con el animal en primer plano): no hay cambio de dominio, al contrario que con las radiografías del Ej. 3.

### 8.3 4.A.2: Grad-CAM

**Cómo funciona Grad-CAM** (Selvaraju et al., 2017). Sea $A^k$ el mapa de activación $k$ de la capa elegida (aquí 1024 mapas de 7×7) e $y^c$ la puntuación (logit, antes del softmax) de la clase $c$:

1. Se calcula el gradiente de $y^c$ respecto a cada mapa: $\partial y^c / \partial A^k_{ij}$. Indica cuánto cambiaría la puntuación de la clase si aumentara la activación en esa posición.
2. Se promedia ese gradiente sobre el espacio (un "GAP de los gradientes"): $\alpha_k^c = \frac{1}{Z}\sum_i\sum_j \frac{\partial y^c}{\partial A^k_{ij}}$. Es la **importancia del canal $k$ para la clase $c$**.
3. Se combinan los mapas ponderados y se aplica ReLU: $L^c = \mathrm{ReLU}\left(\sum_k \alpha_k^c A^k\right)$. La ReLU se queda solo con las regiones que **aumentan** la puntuación de la clase.
4. El mapa de 7×7 se **reescala a 224×224** y se superpone a la imagen.

Consecuencias que debes comentar: el mapa es **específico de la clase** que elijas (por eso se puede pedir el de la clase predicha y el de la real); y su **resolución es muy gruesa** (7×7 interpolado), así que marca zonas, no contornos.

**Identificar el último bloque convolucional y comprobar sus dimensiones:**

```python
model = learn_cls.model.eval()
for nombre, m in model.named_modules():           # localiza los nombres reales en TU modelo
    if nombre.endswith(('denseblock4', 'norm5')):
        print(nombre, '->', type(m).__name__)

# Elige la capa y justifícala. 'norm5' es la BatchNorm final que cierra el último bloque denso
# (denseblock4); es la capa que suelen usar los ejemplos de pytorch-grad-cam para DenseNet.
target_layer = [m for n, m in model.named_modules() if n.endswith('norm5')][0]

acts = {}
h = target_layer.register_forward_hook(lambda m, i, o: acts.__setitem__('A', o.detach()))
x0 = first(dls_cls.test_dl(test_files[:1]))[0]
with torch.no_grad():
    model(x0)
h.remove()
print('Activaciones de la capa objetivo:', tuple(acts['A'].shape))   # esperado: (1, 1024, 7, 7)
```

**Funciones auxiliares** (imagen preprocesada, imagen visible, máscara alineada y Grad-CAM):

```python
media, desv = [torch.tensor(s).view(3, 1, 1) for s in imagenet_stats]

def preparar(f):
    "Devuelve (x normalizada (1,3,224,224) en el device, imagen RGB [0,1] para mostrar, máscara 0/1/255 alineada)."
    x = first(dls_cls.test_dl([f]))[0].as_subclass(torch.Tensor)        # mismo preprocesado que en test
    rgb = (x[0].cpu() * desv + media).clamp(0, 1).permute(1, 2, 0).numpy().astype(np.float32)
    mask = np.asarray(resize_pad(pet_binary_mask(f), split_idx=1))      # misma geometría que la imagen
    return x, rgb, mask

def mapa_gradcam(cam, x, clase):
    "Mapa Grad-CAM (224x224, valores en [0,1]) para la clase indicada."
    return cam(input_tensor=x, targets=[ClassifierOutputTarget(int(clase))])[0]

def energia_en_animal(cam_map, mask):
    "Fracción de la 'energía' del Grad-CAM que cae dentro del animal (solo píxeles válidos, sin 255)."
    valido = mask != 255
    return float((cam_map * ((mask == 1) & valido)).sum() / ((cam_map * valido).sum() + 1e-8))
```

`pet_binary_mask` es la función del Ej. 4B (sección 9.2): defínela antes de ejecutar esto. La métrica de "energía dentro del animal" convierte la comparación visual en un número (1 = toda la atención dentro del animal; un valor bajo = el modelo mira sobre todo el fondo). También puedes calcular el IoU entre el CAM binarizado (`cam_map > 0.5`) y la máscara del animal.

**Seleccionar ≥ 8 imágenes de test (aciertos y errores) y dibujarlas:**

```python
vocab = dls_cls.vocab
correctas = (pred_test == targs_test).nonzero().view(-1).tolist()
erroneas  = (pred_test != targs_test).nonzero().view(-1).tolist()
rng = np.random.default_rng(42)
n_err = min(4, len(erroneas))
seleccion = list(rng.choice(correctas, 8 - n_err, replace=False)) + list(rng.choice(erroneas, n_err, replace=False))

filas = []
with GradCAM(model=model, target_layers=[target_layer]) as cam:      # 'with' libera los hooks al terminar
    for i in seleccion:
        f = test_files[i]
        x, rgb, mask = preparar(f)
        c_pred, c_real = int(pred_test[i]), int(targs_test[i])
        cam_pred = mapa_gradcam(cam, x, c_pred)
        cam_real = cam_pred if c_pred == c_real else mapa_gradcam(cam, x, c_real)

        fig, axs = plt.subplots(1, 4, figsize=(15, 4))
        axs[0].imshow(rgb); axs[0].set_title(f'Real: {vocab[c_real]}')
        axs[1].imshow(show_cam_on_image(rgb, cam_pred, use_rgb=True))
        axs[1].set_title(f'Grad-CAM predicha: {vocab[c_pred]}', color='green' if c_pred == c_real else 'red')
        axs[2].imshow(show_cam_on_image(rgb, cam_real, use_rgb=True))
        axs[2].set_title(f'Grad-CAM real: {vocab[c_real]}')
        axs[3].imshow(rgb); axs[3].imshow(np.ma.masked_where(mask != 1, mask), cmap='autumn', alpha=0.5)
        axs[3].contour(cam_pred > 0.5, colors='cyan', linewidths=1)   # zona más activa del CAM
        axs[3].set_title('Máscara del animal + CAM>0.5')
        for ax in axs: ax.axis('off')
        plt.tight_layout(); plt.show()

        filas.append(dict(imagen=f.name, real=vocab[c_real], predicha=vocab[c_pred],
                          correcta=c_pred == c_real,
                          energia_animal_pred=energia_en_animal(cam_pred, mask),
                          energia_animal_real=energia_en_animal(cam_real, mask)))
display(pd.DataFrame(filas).round(3))
```

**Requisito técnico:** Grad-CAM necesita que el gradiente llegue hasta la capa objetivo. Después de `fine_tune` toda la red está descongelada, así que funciona. Si aplicaras Grad-CAM a un modelo con el cuerpo congelado, las activaciones de esa capa no tendrían gradiente y fallaría.

**Qué analizar:**

- En los aciertos, ¿el CAM cae sobre el animal (cara, orejas, pelaje) o sobre el fondo? ¿Coincide con la máscara? Usa la tabla de energía.
- En los errores, compara el CAM de la clase predicha con el de la real: ¿miran a la misma zona (la red "ve" el animal correcto pero duda entre dos razas parecidas) o a zonas distintas?
- ¿Hay casos en que el CAM cubre solo la cabeza? Tiene sentido: muchas razas se distinguen por la cara. **No coincidir con toda la máscara no significa que el modelo esté mal.**
- Limitación de resolución: 7×7 reescalado da manchas difusas que se salen del contorno.

### 8.4 4.A.3: DenseNet121 (conceptos para tu explicación)

Explícalo **con tus palabras**; estos son los conceptos que tienes que cubrir (Huang et al., 2017):

- **Conexión densa:** dentro de un bloque, la capa $\ell$ recibe la **concatenación** de las salidas de **todas** las capas anteriores del bloque: $x_\ell = H_\ell([x_0, x_1, \dots, x_{\ell-1}])$. En un bloque de $L$ capas hay $L(L+1)/2$ conexiones directas.
- **Growth rate ($k$):** cada capa añade solo $k$ mapas nuevos (en DenseNet121, $k = 32$). Si un bloque recibe $k_0$ canales, tras $\ell$ capas tiene $k_0 + \ell k$. Las capas pueden ser "estrechas" porque tienen acceso a todo lo anterior (reutilización de características, *feature reuse*).
- **Capa de bottleneck ($H_\ell$):** BN-ReLU-Conv 1×1 (reduce a $4k$ canales) seguida de BN-ReLU-Conv 3×3 (produce $k$ canales). El 1×1 abarata el cómputo.
- **Bloques densos:** DenseNet121 tiene 4 bloques con 6, 12, 24 y 16 capas. Dentro de un bloque la resolución no cambia (si cambiara, no se podría concatenar).
- **Capas de transición** entre bloques: BN + Conv 1×1 (con **compresión** θ = 0.5: reduce los canales a la mitad) + AvgPool 2×2 (reduce la resolución a la mitad).
- **Por qué "121":** 1 conv inicial + 2·(6+12+24+16) = 116 convs en los bloques + 3 transiciones + 1 FC final = 121 capas con pesos.
- **Canales:** 64 → bloque 1 → 256 → transición → 128 → bloque 2 → 512 → 256 → bloque 3 → 1024 → 512 → bloque 4 → **1024** (los 1024 canales de tu cabecera).
- **Diferencia con ResNet:** ResNet **suma** la entrada a la salida del bloque ($x + F(x)$), y la información se mezcla; DenseNet **concatena**, y cada capa conserva explícitamente y puede reutilizar todas las características anteriores. Resultado: DenseNet121 tiene ~8 M de parámetros frente a ~25,6 M de ResNet50 con una precisión comparable, gradientes que llegan muy directos a todas las capas, pero más consumo de memoria por las concatenaciones.

### 8.5 4.A.4: limitaciones de la explicabilidad

Lee el artículo de Ghassemi, Oakden-Rayner y Beam (2021) en *The Lancet Digital Health*. Ideas clave que puedes discutir (con tus palabras y conectándolas con tus Grad-CAM):

- Los métodos de explicación *post hoc* (mapas de saliencia como Grad-CAM, LIME, SHAP) son **aproximaciones** del comportamiento del modelo, no el razonamiento real del modelo.
- **Brecha de interpretación:** un mapa de calor dice **dónde** mira el modelo, no **qué** ha visto ni **por qué** decide. Es la persona la que "rellena" la explicación, con riesgo de sesgo de confirmación (ver lo que esperamos ver).
- Un mapa razonable no garantiza que la predicción sea correcta: en tus resultados puede haber errores con CAM perfectamente centrado en el animal.
- Los autores proponen no confiar en las explicaciones individuales para justificar decisiones clínicas, sino en una **validación rigurosa** del rendimiento (como con un fármaco), y reservar la explicabilidad para auditar y depurar modelos (por ejemplo, detectar atajos: un modelo que mira marcas o texto en la radiografía en vez del paciente).
- Otros problemas que puedes citar: sensibilidad a la capa elegida, baja resolución, y que algunos mapas de saliencia apenas cambian aunque se aleatoricen los pesos del modelo (Adebayo et al., 2018, *Sanity Checks for Saliency Maps*).

**Explicabilidad frente a interpretabilidad** (haz tu breve búsqueda; la distinción más citada es la de Rudin, 2019):

- **Interpretabilidad:** el modelo es comprensible **por diseño**; su funcionamiento se puede seguir directamente (regresión lineal con pocas variables, árboles pequeños, modelos basados en prototipos).
- **Explicabilidad:** técnicas **posteriores** que intentan explicar las decisiones de un modelo de caja negra (Grad-CAM, SHAP, LIME). La explicación es otro modelo aproximado que puede no ser fiel.
- Rudin defiende usar modelos interpretables en decisiones de alto riesgo en lugar de explicar cajas negras.

---

## 9. Ejercicio 4B: Segmentación con U-Net (3 puntos)

### 9.1 Clasificación frente a segmentación semántica

- **Clasificación:** una etiqueta por imagen. Salida `(B, C)`.
- **Segmentación semántica:** una etiqueta **por píxel**. Salida `(B, C, H, W)`: para cada píxel, un logit por clase. Aquí el problema es binario: **fondo (0)** frente a **animal (1)**.
- Los píxeles de **contorno incierto (255)** no son una tercera clase: la red predice solo 2 clases y esos píxeles se **excluyen** de la pérdida y de las métricas.

### 9.2 Las máscaras

Los *trimaps* originales codifican: **1 = animal**, **2 = fondo**, **3 = contorno incierto**. Hay que convertirlos a **1 → 1**, **2 → 0**, **3 → 255**:

```python
def pet_binary_mask(f):
    "Lee el trimap de la imagen f y lo convierte a 0 (fondo), 1 (animal), 255 (incierto)."
    tri = np.array(PILMask.create(path/'annotations'/'trimaps'/f'{f.stem}.png'))
    m = np.full(tri.shape, 255, dtype=np.uint8)   # por defecto, incierto
    m[tri == 1] = 1                               # animal
    m[tri == 2] = 0                               # fondo
    return PILMask.create(m)

# Comprobación: valores originales y convertidos
f0 = trainval_files[0]
print('Trimap original:', np.unique(np.array(PILMask.create(path/'annotations'/'trimaps'/f'{f0.stem}.png'))))
print('Máscara convertida:', np.unique(np.array(pet_binary_mask(f0))))     # [0 1 255]
```

**Detalle importante:** al redimensionar una máscara hay que usar **interpolación del vecino más cercano**, nunca bilineal: interpolar entre 1 y 255 daría valores como 128 que no son ninguna clase. fastai lo hace automáticamente con `PILMask` y con las transformaciones de batch sobre `TensorMask`; menciónalo.

### 9.3 DataBlock de segmentación

```python
pet_segmentation = DataBlock(
    blocks=(ImageBlock, MaskBlock(codes=['fondo', 'animal'])),  # 2 clases: la red tendrá 2 salidas
    get_y=pet_binary_mask,
    splitter=IndexSplitter(valid_idxs),                         # MISMA partición que en 4A
    item_tfms=Resize(224, method=ResizeMethod.Pad, pad_mode=PadMode.Zeros),  # 224x224, igual que 4A
    batch_tfms=[*aug_transforms(size=224),                      # misma transformación geométrica a imagen y máscara
                Normalize.from_stats(*imagenet_stats)])         # (la normalización solo afecta a la imagen)
dls_seg = pet_segmentation.dataloaders(trainval_files, bs=16, num_workers=NUM_WORKERS)

xb, yb = dls_seg.one_batch()
print(xb.shape, yb.shape, torch.unique(yb))      # (16,3,224,224), (16,224,224), tensor([0, 1, 255])
dls_seg.show_batch(max_n=6)
```

fastai aplica las transformaciones geométricas aleatorias (volteo, rotación, zoom) **por igual** a la imagen y a su máscara, y las de color solo a la imagen. Las zonas añadidas por el relleno (`Pad`) son fondo (0) en la máscara.

### 9.4 La pérdida: entropía cruzada por píxel ignorando 255

```python
loss_seg = CrossEntropyLossFlat(axis=1, ignore_index=255)
```

- `axis=1`: la dimensión de clases en la salida `(B, 2, H, W)` es la 1.
- `ignore_index=255`: esos píxeles **no aportan pérdida ni gradiente**, y la media se calcula solo sobre los píxeles válidos.
- **Si no pones `ignore_index`**, la pérdida recibe etiquetas 255 con solo 2 clases y aparece el error `CUDA error: device-side assert triggered` (índice de clase fuera de rango). Es el error típico de este apartado.
- Alternativas que puedes discutir: Dice loss o combinaciones CE + Dice (útiles con desbalanceo); habría que adaptarlas para ignorar los 255.

### 9.5 Métricas IoU y Dice (clase animal, sin contornos)

Definiciones (inclúyelas en el notebook), con P = píxeles predichos como animal y G = píxeles reales de animal, **ambos restringidos a píxeles válidos**:

$$
IoU = \frac{|P \cap G|}{|P \cup G|} = \frac{TP}{TP + FP + FN}
\qquad
Dice = \frac{2|P \cap G|}{|P| + |G|} = \frac{2TP}{2TP + FP + FN}
$$

Relación: $Dice = \frac{2\,IoU}{1 + IoU}$ (Dice siempre ≥ IoU). Ninguna usa los TN.

**Por qué la exactitud por píxel engaña:** $\frac{TP + TN}{\text{total}}$ está dominada por la clase mayoritaria. Si el fondo ocupa el 70 % de los píxeles (más el relleno negro), un modelo que predice "todo fondo" tiene un 70 % de exactitud... y **IoU = 0** para el animal. IoU y Dice solo miran la clase de interés.

**Por qué no sirven tal cual `Dice` y `JaccardCoeff` de fastai:** calculan con todos los píxeles, incluidos los 255, que se cuelan en las sumas como si fueran etiquetas válidas. Hay que definir métricas propias:

```python
class _MetricaAnimal(Metric):
    "Acumula TP, FP y FN de la clase animal (1) en píxeles válidos (!= 255) sobre todo el conjunto."
    def __init__(self, ignore_index=255):
        self.ignore_index = ignore_index
    def reset(self):
        self.tp = self.fp = self.fn = 0
    def accumulate(self, learn):
        pred = learn.pred.argmax(dim=1).as_subclass(torch.Tensor)   # (B, H, W) clase predicha
        targ = learn.yb[0].as_subclass(torch.Tensor)                # (B, H, W) 0 / 1 / 255
        valido = targ != self.ignore_index
        p = (pred == 1) & valido
        t = (targ == 1) & valido
        self.tp += (p & t).sum().item()
        self.fp += (p & ~t).sum().item()
        self.fn += (~p & t).sum().item()

class IoUAnimal(_MetricaAnimal):
    @property
    def value(self): return self.tp / (self.tp + self.fp + self.fn + 1e-8)
    @property
    def name(self): return 'iou_animal'

class DiceAnimal(_MetricaAnimal):
    @property
    def value(self): return 2 * self.tp / (2 * self.tp + self.fp + self.fn + 1e-8)
    @property
    def name(self): return 'dice_animal'
```

Estas métricas son **a nivel de conjunto** (suman TP, FP y FN de todas las imágenes y dividen al final). En la evaluación del test calcularás también la **media por imagen**, que pesa igual las imágenes con animales pequeños y grandes. Explica la diferencia si las dos difieren.

### 9.6 U-Net: arquitectura y entrenamiento

**Qué aporta cada parte** (Ronneberger et al., 2015):

- **Encoder** (aquí ResNet18 preentrenada): extrae características y **reduce la resolución** progresivamente (224 → 7). Gana campo receptivo y significado ("esto es un animal"), pero pierde detalle espacial.
- **Decoder:** **aumenta la resolución** paso a paso hasta 224×224 para dar una predicción por píxel. fastai usa `PixelShuffle_ICNR` para el upsampling.
- **Skip connections:** concatenan las características del encoder de cada resolución con las del decoder de la misma resolución. Recuperan el **detalle fino** (bordes, posición exacta) que se perdió al bajar la resolución. Sin ellas, los contornos serían borrosos.
- **Salida:** una conv final con **2 canales** (un logit por clase y píxel).

```python
learn_seg = unet_learner(dls_seg, resnet18, pretrained=True, n_out=2,
                         loss_func=CrossEntropyLossFlat(axis=1, ignore_index=255),
                         metrics=[IoUAnimal(), DiceAnimal()])
if USE_FP16:
    learn_seg.to_fp16()
learn_seg.summary()        # encoder congelado al principio; decoder y cabecera entrenables
print('Total / entrenables:', count_params(learn_seg.model))
```

```python
lr_seg = learn_seg.lr_find().valley
hist_seg = HistoryCallback()
learn_seg.fine_tune(8, base_lr=lr_seg, freeze_epochs=2, cbs=hist_seg)   # fase congelada + fine-tuning
plot_history(hist_seg, '4B U-Net ResNet18')
```

El número de épocas es una decisión tuya: justifícala por las curvas (si la IoU de validación sigue subiendo, hay margen; si se estanca, más épocas no aportan). Si te quedas sin memoria de GPU, baja el `bs`.

### 9.7 Evaluación en el test oficial: IoU, Dice y Hausdorff

**Distancia de Hausdorff.** Mide la **mayor** distancia entre los contornos de la predicción ($A$) y de la máscara real ($B$):

$$
H(A, B) = \max\left\{ \sup_{a \in A} \inf_{b \in B} d(a, b),\; \sup_{b \in B} \inf_{a \in A} d(a, b) \right\}
$$

Es decir: para cada punto de un contorno se busca el punto más cercano del otro, y nos quedamos con el **peor caso** en ambas direcciones. En qué se diferencia de IoU y Dice:

- IoU y Dice miden **solape de áreas** (un promedio global); Hausdorff mide **error de contorno en el peor punto**, en píxeles.
- Un único falso positivo aislado lejos del animal apenas cambia la IoU, pero **dispara** la Hausdorff (por eso es tan sensible a outliers). Por esa razón se usa a menudo el percentil 95 (HD95) como versión robusta; puedes añadirla.

Siguiendo el enunciado, los contornos se calculan sobre las regiones **restringidas a píxeles válidos**:

```python
from scipy.ndimage import binary_erosion
from scipy.spatial.distance import directed_hausdorff

def contorno(region):
    "Píxeles del borde de una región binaria: la región menos su erosión."
    return region & ~binary_erosion(region)

def hausdorff(pred_region, gt_region):
    a, b = np.argwhere(contorno(pred_region)), np.argwhere(contorno(gt_region))
    if len(a) == 0 or len(b) == 0:
        return np.nan                     # una máscara vacía: la distancia no está definida
    return max(directed_hausdorff(a, b)[0], directed_hausdorff(b, a)[0])
```

Evaluación recorriendo el test **por batches** (guardar todas las predicciones de 3 669 imágenes de 2×224×224 ocuparía más de 1 GB de RAM):

```python
test_dl_seg = dls_seg.test_dl(test_files, with_labels=True)
TP = FP = FN = TN = 0
por_imagen = []
learn_seg.model.eval()
with torch.no_grad():
    for xb, yb in test_dl_seg:
        preds = learn_seg.model(xb).argmax(dim=1).cpu().numpy()   # (B, H, W)
        targs = yb.cpu().numpy()
        for p, t in zip(preds, targs):
            valido = t != 255
            P, G = (p == 1) & valido, (t == 1) & valido
            tp, fp, fn = (P & G).sum(), (P & ~G).sum(), (~P & G).sum()
            tn = (~P & ~G & valido).sum()
            TP, FP, FN, TN = TP + tp, FP + fp, FN + fn, TN + tn
            por_imagen.append(dict(iou=tp / (tp + fp + fn + 1e-8),
                                   dice=2 * tp / (2 * tp + fp + fn + 1e-8),
                                   pixel_acc=(tp + tn) / valido.sum(),
                                   hausdorff=hausdorff(P, G)))

df_seg = pd.DataFrame(por_imagen)
print(f'IoU (conjunto):  {TP / (TP + FP + FN):.4f} | media por imagen: {df_seg.iou.mean():.4f}')
print(f'Dice (conjunto): {2*TP / (2*TP + FP + FN):.4f} | media por imagen: {df_seg.dice.mean():.4f}')
print(f'Exactitud por píxel: {(TP + TN) / (TP + FP + FN + TN):.4f}')
print(f'Hausdorff (px): media {df_seg.hausdorff.mean():.1f} | mediana {df_seg.hausdorff.median():.1f}')
df_seg.hist(bins=30, figsize=(12, 6)); plt.tight_layout(); plt.show()
```

Compara la media y la mediana de Hausdorff: si la media es mucho mayor, hay unas pocas imágenes con errores aislados muy lejanos (justo lo que la métrica castiga).

### 9.8 Visualización: imagen, máscara real, predicha y mapa TP/FP/FN/TN

Código de colores del enunciado: **verde = TP**, **rojo = FP**, **negro = FN**, **blanco = TN**, **gris = ignorado**.

```python
def mapa_errores(p, t):
    "Imagen RGB con el código de colores del enunciado."
    valido = t != 255
    P, G = (p == 1) & valido, (t == 1) & valido
    m = np.zeros(t.shape + (3,), dtype=np.float32)
    m[~P & ~G & valido] = (1, 1, 1)        # TN: blanco
    m[P & G]            = (0, 1, 0)        # TP: verde
    m[P & ~G]           = (1, 0, 0)        # FP: rojo
    m[~P & G]           = (0, 0, 0)        # FN: negro
    m[~valido]          = (0.5, 0.5, 0.5)  # ignorado: gris
    return m

# Elige ejemplos con intención: algunos buenos, algunos con errores claros (peor IoU o mayor Hausdorff)
peores = df_seg.sort_values('iou').index[:4].tolist()
rng = np.random.default_rng(42)
otros = rng.choice([i for i in range(len(df_seg)) if i not in peores], 4, replace=False).tolist()
seleccion = peores + otros

fig, axs = plt.subplots(len(seleccion), 4, figsize=(16, 4 * len(seleccion)))
for fila, i in enumerate(seleccion):
    xb, yb = first(dls_seg.test_dl([test_files[i]], with_labels=True))   # misma imagen y máscara del test
    with torch.no_grad():
        p = learn_seg.model(xb).argmax(1)[0].cpu().numpy()
    t = yb[0].cpu().numpy()
    rgb = (xb[0].cpu() * desv + media).clamp(0, 1).permute(1, 2, 0).numpy()
    axs[fila, 0].imshow(rgb);                                axs[fila, 0].set_title(test_files[i].name)
    axs[fila, 1].imshow(np.where(t == 255, 0.5, t), cmap='gray', vmin=0, vmax=1); axs[fila, 1].set_title('Máscara real (gris = 255)')
    axs[fila, 2].imshow(p, cmap='gray', vmin=0, vmax=1);    axs[fila, 2].set_title('Máscara predicha')
    axs[fila, 3].imshow(mapa_errores(p, t))
    axs[fila, 3].set_title(f'TP/FP/FN/TN | IoU={df_seg.iou[i]:.2f} HD={df_seg.hausdorff[i]:.0f}px')
    for ax in axs[fila]: ax.axis('off')
plt.tight_layout(); plt.show()
```

(`media` y `desv` son las de la sección 8.3; si haces el 4B en otra sesión, vuelve a definirlas.)

**Qué comentar sobre los errores:**

- **Regiones del animal mal segmentadas (negro, FN):** patas, colas u orejas finas; zonas del pelaje parecidas al fondo; animales parcialmente tapados.
- **Detecciones falsas sobre el fondo (rojo, FP):** mantas, cojines u otros objetos con textura de pelo; otro animal o una persona en la imagen; sombras.
- **Contornos:** los errores se concentran en el borde, que es justamente la zona etiquetada como incierta (gris). Al excluirla, parte de la dificultad del contorno no se evalúa; coméntalo.
- Relaciona los peores casos con su Hausdorff: un FP pequeño y lejano da una distancia enorme aunque la IoU siga siendo alta.
---

## 10. Errores típicos y checklist final

### 10.1 Errores frecuentes y su causa

| Síntoma | Causa probable | Solución |
|---|---|---|
| `at least two tensors in the batch are not the same size` | Imágenes de distinto tamaño | `item_tfms=Resize(...)` |
| `CUDA error: device-side assert triggered` | Etiquetas fuera de rango (p. ej. 255 sin `ignore_index`) o menos salidas que clases | Revisa la salida de la red, las etiquetas y la pérdida; **reinicia la sesión** |
| `mat1 and mat2 shapes cannot be multiplied` | `in_features` de la FC no coincide con lo que sale del `Flatten` | Recalcula C·H·W pasando un batch capa a capa |
| `CUDA out of memory` | Batch grande o modelos anteriores aún en memoria | Baja `bs`, usa `to_fp16()`, `del learn` + `liberar_memoria()` |
| El lr o el momentum no son los que pusiste | Hiperparámetro mal pasado; fastai lo ignora en silencio | `learn.create_opt(); print(learn.opt.hypers[0])` |
| Las curvas salen vacías o con nombres descuadrados | `summary()`, `get_preds()` o `validate()` antes de dibujar | Curvas justo después de entrenar o `HistoryCallback` |
| Solo ves 10 épocas tras `fine_tune(10, freeze_epochs=5)` | El `Recorder` guarda solo el último `fit` | `HistoryCallback` |
| La loss se queda en ≈ ln(C) | La red no aprende: lr inadecuado, softmax duplicado, etiquetas mal | Revisa `lr_find`, quita `nn.Softmax`, comprueba `show_batch` |
| Accuracy de test mucho peor que la de validación | Preprocesado distinto en test | Usa siempre `learn.dls.test_dl(...)` |
| Resultados distintos en cada ejecución | Aleatoriedad (pesos, batches, GPU) | `set_seed(42, reproducible=True)` y coméntalo |

### 10.2 Checklist antes de entregar

**General (los tres notebooks)**

- [ ] Nombre completo en la cabecera de cada notebook.
- [ ] Estructura de la plantilla respetada (solo se añaden subsecciones).
- [ ] Celda que declara el uso de IA generativa (cómo y para qué).
- [ ] Código comentado; análisis en celdas de texto, en cada apartado.
- [ ] Ninguna celda escribe ficheros (`learn.save`, `export`, `SaveModelCallback`, `to_csv`...).
- [ ] El notebook se ha ejecutado entero y se ven todas las salidas (tablas, curvas, figuras).
- [ ] Toda decisión tiene su "por qué" y todo resultado tiene su interpretación.

**Ejercicio 1**

- [ ] Cálculo explicado de los `???`, padding de cada conv y comprobación de formas.
- [ ] Respuestas sobre la pérdida y sobre Softmax.
- [ ] Tabla de parámetros por capa + `summary()` + % en FC.
- [ ] Entrenamiento con SGD (lr=0.1, mom=0.1), `fit` (sin 1cycle), early stopping (valid_loss, paciencia 5), 15 épocas, bs=64, normalización de ImageNet; hiperparámetros verificados.
- [ ] Curvas de loss, accuracy, top-5 y F1 (weighted) en train y validación.
- [ ] Accuracy y matriz de confusión en train, validación y test.
- [ ] CPU vs GPU con bs 1, 64 y 256 y explicación de los tiempos.
- [ ] Versión sin FC: número de pesos, entrenamiento con el mismo protocolo y discusión.

**Ejercicio 2a / 2b**

- [ ] Tabla de ablación incremental, un cambio por paso, cada paso justificado.
- [ ] ≥ 65 % de accuracy en validación con la partición del 20 %.
- [ ] Arquitectura final explícita, `summary()` y desglose de parámetros.
- [ ] Evaluación completa del modelo final como en el Ej. 1.
- [ ] ≥ 8 filtros RGB de la primera capa.
- [ ] ≥ 4 mapas de activación en 3 profundidades, con dimensiones, criterio de selección de canales y discusión.

**Ejercicio 3**

- [ ] 25 % de validación; MSE, MAE y R² en cada apartado (validación y test).
- [ ] Función de pérdida justificada.
- [ ] `summary()` y parámetros entrenables/congelados en cada apartado.
- [ ] Cabecera Flatten + una FC en 3.1–3.4; 15 épocas en cada apartado (5 + 10 en 3.3 y 3.4).
- [ ] Las dos preguntas de 3.2 (cabecera por defecto y transferencia clasificación → regresión).
- [ ] 3.4 con ≥ 2 métricas de clasificación + MSE/MAE/R² convertidos a edades.
- [ ] 3.5 con cambios arquitectónicos justificados y comparación de rendimiento, parámetros y tiempo.
- [ ] 3.6 conclusiones y recomendación.

**Ejercicio 4**

- [ ] Misma partición (`valid_idxs`) y mismo tamaño 224×224 en 4A y 4B.
- [ ] 4.A.1: cabecera GAP + FC con dimensiones justificadas, 1 + 5 épocas, `summary()`, accuracy y macro-F1 en test, explicación de la accuracy tras 1 época.
- [ ] 4.A.2: capa de Grad-CAM identificada y forma de sus activaciones; ≥ 8 imágenes de test con aciertos y errores; CAM de la clase predicha y de la real en los errores; comparación con las máscaras.
- [ ] 4.A.3 y 4.A.4 escritos con tus palabras.
- [ ] 4B: conversión de máscaras explicada; exclusión de 255 en la pérdida y en las métricas; `summary()`; encoder/decoder/skip explicados; fase congelada + fine-tuning; IoU y Dice (definiciones), por qué la exactitud por píxel engaña; Hausdorff (qué mide y por qué es sensible); ≥ 8 ejemplos con el mapa TP/FP/FN/TN y comentario de los errores.

---

## 11. Referencias

**fastai y PyTorch**

- Documentación de fastai: https://docs.fast.ai/ (DataBlock: https://docs.fast.ai/tutorial.datablock.html; `vision_learner` y `unet_learner`: https://docs.fast.ai/vision.learner.html)
- Libro *Deep Learning for Coders with fastai and PyTorch* (notebooks): https://github.com/fastai/fastbook
- Tutoriales de PyTorch: https://docs.pytorch.org/tutorials/index.html
- pytorch-grad-cam: https://github.com/jacobgil/pytorch-grad-cam y https://jacobgil.github.io/pytorch-gradcam-book/introduction.html

**Artículos citados en la guía**

- Lin, Chen y Yan (2014). *Network In Network*. ICLR.
- Long, Shelhamer y Darrell (2015). *Fully Convolutional Networks for Semantic Segmentation*. CVPR.
- Ioffe y Szegedy (2015). *Batch Normalization*. ICML.
- Srivastava et al. (2014). *Dropout: a simple way to prevent neural networks from overfitting*. JMLR.
- He et al. (2016). *Deep Residual Learning for Image Recognition*. CVPR.
- Huang et al. (2017). *Densely Connected Convolutional Networks*. CVPR. https://arxiv.org/abs/1608.06993
- Simonyan y Zisserman (2015). *Very Deep Convolutional Networks for Large-Scale Image Recognition (VGG)*. ICLR.
- Smith (2018). *A disciplined approach to neural network hyper-parameters: Part 1*. https://arxiv.org/abs/1803.09820
- Szegedy et al. (2016). *Rethinking the Inception Architecture* (label smoothing). CVPR.
- Zhang et al. (2018). *mixup: Beyond Empirical Risk Minimization*. ICLR.
- Zeiler y Fergus (2014). *Visualizing and Understanding Convolutional Networks*. ECCV. https://arxiv.org/abs/1311.2901
- Yosinski et al. (2014). *How transferable are features in deep neural networks?* NeurIPS.
- Yosinski et al. (2015). *Understanding Neural Networks Through Deep Visualization*. https://arxiv.org/abs/1506.06579
- Olah, Mordvintsev y Schubert (2017). *Feature Visualization*. Distill. https://distill.pub/2017/feature-visualization/
- Raghu et al. (2019). *Transfusion: Understanding Transfer Learning for Medical Imaging*. NeurIPS.
- Rothe, Timofte y Van Gool (2015). *DEX: Deep EXpectation of apparent age from a single image*. ICCV Workshops.
- Selvaraju et al. (2017). *Grad-CAM*. ICCV. https://arxiv.org/abs/1610.02391
- Adebayo et al. (2018). *Sanity Checks for Saliency Maps*. NeurIPS.
- Ghassemi, Oakden-Rayner y Beam (2021). *The false hope of current approaches to explainable artificial intelligence in health care*. The Lancet Digital Health. https://doi.org/10.1016/S2589-7500(21)00208-9
- Rudin (2019). *Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead*. Nature Machine Intelligence.
- Ronneberger, Fischer y Brox (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI. https://arxiv.org/abs/1505.04597
- CS231n, *Visualizing what ConvNets learn*: https://cs231n.github.io/understanding-cnn/
