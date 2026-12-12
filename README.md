# Reconocimiento de expresiones faciales para un espejo inteligente con interfaz adaptativa

Entornos Inteligentes · Práctica 3 

**Integrantes:** Linxi Jiang, David Muñoz Torró y José Francisco Pérez Monpean

## Descripción

Un espejo inteligente puede adaptar, de forma prudente y opcional, algunos elementos de la
interacción a partir de la expresión facial observable de la persona. En este trabajo
comparamos cuatro métodos de reconocimiento de expresiones y estudiamos:

1. **Fiabilidad** de las predicciones (calibración y abstención cuando el modelo duda).
2. **Diferencias entre personas** (evaluación por persona y entre datasets distintos).
3. **Situaciones en las que el sistema se confunde** (ángulo de la cabeza, oclusiones, poca luz,
   desenfoque y baja resolución).
4. **Integración en un entorno inteligente**: un prototipo de espejo con webcam que adapta la
   interfaz solo si el usuario lo activa y siempre pregunta antes de ofrecer algo.

Una expresión facial **no** se interpreta como el estado emocional real de la persona: el sistema
solo reconoce el gesto que se observa.

## Métodos comparados

| Método | Descripción |
|---|---|
| HOG + SVM | línea base clásica: características HOG, PCA y SVM con kernel RBF |
| CNN | red convolucional pequeña entrenada desde cero |
| MobileNetV2 | transfer learning (se reentrena la red entera) |
| ResNet18 | transfer learning (se reentrena la red entera) |

- Las 7 clases son: `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad` y `surprise`.
- Las imágenes son caras en gris de 48x48 píxeles.
- Se entrena **solo con FER2013** (sin duplicados). KDEF se usa únicamente para evaluar,
  por persona y por ángulo de la cabeza, y nunca para ajustar nada.
- Las decisiones (época, modelo de la demo, temperatura de calibración) se toman con la
  validación, nunca con el test.
- La métrica principal es el macro-F1, porque las clases están muy desbalanceadas.
- Las caras de KDEF se detectan con YOLO y se recortan con el mismo procedimiento que usa la demo.

## Resultados

Resultados en el conjunto de test (una ejecución de cada modelo, ver limitaciones):

| Modelo | FER acierto | FER macro-F1 | KDEF acierto | KDEF macro-F1 | KDEF F1 a 0° | KDEF F1 a ±45° | KDEF F1 a ±90° |
|---|---|---|---|---|---|---|---|
| HOG + SVM | 0,540 | 0,510 | 0,272 | 0,265 | 0,527 | 0,204 | 0,123 |
| CNN | 0,543 | 0,413 | 0,354 | 0,319 | 0,478 | 0,367 | 0,127 |
| MobileNetV2 | 0,604 | 0,553 | 0,388 | 0,383 | 0,671 | 0,410 | 0,145 |
| ResNet18 | 0,612 | 0,558 | 0,381 | 0,366 | 0,669 | 0,390 | 0,120 |

Las tablas completas están en `results/`:

- `comparison.csv` y `per_class_fer_test.csv`: comparación de los modelos y F1 por clase.
- `calibration.csv`: error de calibración (ECE) antes y después de calibrar.
- `robustez.csv`: macro-F1 con oclusión de ojos o boca, poca luz, desenfoque y baja resolución.
- `umbrales.csv`: cobertura y error aceptado con umbrales de confianza de 0,5, 0,7 y 0,9.
- `fig_*.png`: figuras de todo lo anterior.

El modelo de la demo es ResNet18, elegido por su macro-F1 en validación (0,597 frente a 0,565 de MobileNetV2).

## Estructura

```
configs/      configuración de los experimentos (default.yaml)
data/         datasets (NO se versionan; ver data/README.md)
models/       pesos de YOLO para detectar caras (no se versionan)
checkpoints/  pesos de los modelos entrenados (no se versionan)
src/          preprocesado, modelos, entrenamiento, calibración, comparación, robustez y umbrales
demo/         prototipo del espejo inteligente (webcam)
results/      métricas (JSON y CSV) y figuras generadas
poster/       póster A2 final (PDF)
```

## Instalación

Recomendado Python 3.11 (es la versión con la que lo hemos probado). Hace falta
`opencv-python<5`, que ya está en `requirements.txt`.

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/macOS
pip install -r requirements.txt
```

## Datos

Los datasets no se redistribuyen por sus licencias. En [data/README.md](data/README.md) se explica
cómo obtenerlos y dónde colocarlos.

## Pesos de YOLO

El detector de caras (`data.detector: yolo` en la config) necesita unos pesos de YOLO entrenados con
caras. No se versionan (`*.pt` está en el `.gitignore`). Se descargan de Hugging Face
(`AdamCodd/YOLOv11n-face-detection`, archivo `model.pt`) y se guardan como `models/yolo11n_face.pt`:

```bash
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('AdamCodd/YOLOv11n-face-detection', 'model.pt', local_dir='models')"
```

Después hay que renombrar `models/model.pt` a `models/yolo11n_face.pt`. Sin los pesos de YOLO se puede
usar el detector clásico con `data.detector: haar`, que no necesita descargar nada pero solo detecta
caras de frente.

## Reproducción de los experimentos

Todos los comandos se ejecutan desde la raíz del repositorio y leen `configs/default.yaml`.

```bash
# 1. Detección y recorte de las caras de KDEF
python -m src.preprocess --config configs/default.yaml

# 2. Línea base clásica (HOG + SVM)
python -m src.baseline --config configs/default.yaml

# 3. Modelos de red neuronal (48x48 en gris, FER2013 sin duplicados). Uno por comando:
python -m src.train --config configs/default.yaml --model cnn
python -m src.train --config configs/default.yaml --model mobilenet
python -m src.train --config configs/default.yaml --model resnet

# 4. Calibración (temperature scaling con la validación) y comparación de los modelos
python -m src.calibrate --config configs/default.yaml
python -m src.compare --config configs/default.yaml

# 5. Robustez (oclusión, poca luz, desenfoque, baja resolución) y tabla de umbrales
python -m src.robustez --config configs/default.yaml
python -m src.umbrales --config configs/default.yaml
```

Notas:

- Si se cambia el detector o el margen del recorte (`data.crop_margin`), hay que repetir el paso 1,
  borrar la caché de HOG (`data/processed/features/*/hog_kdef.npy`) y volver a ejecutar los pasos
  2 y 3. Para los modelos de red basta con `python -m src.train --model <nombre> --eval-only`,
  que no vuelve a entrenar y solo reevalúa el modelo guardado en `checkpoints/`.
- Las semillas están fijadas (`seed: 42`), pero el entrenamiento en GPU puede variar unos dos puntos
  de macro-F1 entre ejecuciones.
- Los resultados se guardan en `results/`.

## Demo del espejo inteligente

```bash
streamlit run demo/app.py
```

Se abre en el navegador y usa la webcam. Todo se procesa en local y no se guarda ninguna imagen.
La demo usa el modelo indicado en `demo.model` de la config y las probabilidades calibradas.

- **Adaptación desactivada por defecto.** Hay que activarla en la barra lateral. Con ella apagada
  solo se muestra la expresión detectada y no cambia nada.
- **Nivel ambiente.** Si una expresión se mantiene un segundo (alegría, enfado, tristeza o sorpresa),
  aparece un halo de color alrededor de la imagen. Es suave y se quita solo.
- **Nivel pregunta.** Si la expresión se mantiene tres segundos, se ofrece algo con botones: una
  respiración guiada en el enfado, música relajante en la tristeza, deshacer el último cambio en la
  sorpresa, cambiar el contenido en el asco, y un "¿todo bien?" en el miedo. Siempre se pregunta antes
  y se puede rechazar. Las acciones son simuladas en este prototipo.
- **Gestión de la incertidumbre.** Solo se actúa si la expresión se mantiene, con confianza calibrada
  suficiente y con la cara visible en la mayoría de los fotogramas. Si la persona cambia de expresión,
  la pregunta se retira. Si se responde "no, gracias", no se vuelve a preguntar durante un minuto, y se
  puede silenciar cada pregunta.
- **Umbral.** En la demo está en 0,5 para poder probarla con facilidad. Un valor más alto (0,7 o 0,9) da
  menos sugerencias equivocadas pero ofrece menos (ver `results/umbrales.csv`).
- **Un fotograma.** El botón "Analizar un fotograma" congela una imagen y enseña lo que ve el modelo
  (la cara de 48x48 en gris) y las probabilidades.

Los tiempos, el umbral y el modelo se cambian en el apartado `demo:` de `configs/default.yaml`.

## Limitaciones

- Una expresión facial no equivale a una emoción: el sistema solo reconoce gestos observables.
- FER2013 son fotos de internet con etiquetas ruidosas y KDEF son fotos posadas en laboratorio. Los
  resultados en uno no se trasladan al otro (los modelos bajan mucho en KDEF).
- Con la cabeza de perfil (±90°) todos los modelos están cerca del azar (alrededor de 0,14 de macro-F1).
- `disgust` tiene muy pocas imágenes de entrenamiento y es de las clases que peor se reconocen.
- La demo no comprueba si la cara está de frente, así que con la cabeza girada las predicciones pierden fiabilidad.
- La calibración se ajusta con validación de FER2013, por lo que en KDEF los modelos siguen siendo
  demasiado seguros de sí mismos.
- La línea base HOG + SVM usa `class_weight="balanced"`, algo que las redes no usan. Esto
  influye en su macro-F1 y hay que tenerlo en cuenta al compararlas.
- Cada modelo se entrenó una vez, y entre ejecuciones se observó una variación de unos dos puntos, así
  que las diferencias pequeñas entre modelos no son concluyentes.
- Las perturbaciones del estudio de robustez se simulan sobre la cara ya recortada (franjas fijas
  para ojos y boca, oscurecimiento, desenfoque gaussiano y reducción a 16x16), así que son aproximadas.

## Referencias

- FER2013: Goodfellow et al. (2013), *Challenges in Representation Learning: A report on three machine
  learning contests*. Versión de Kaggle usada: `msambare/fer2013`.
- KDEF: Lundqvist, Flykt y Öhman (1998), *The Karolinska Directed Emotional Faces*.
- HOG: Dalal y Triggs (2005), *Histograms of Oriented Gradients for Human Detection*.
- MobileNetV2: Sandler et al. (2018), *MobileNetV2: Inverted Residuals and Linear Bottlenecks*.
- ResNet: He et al. (2016), *Deep Residual Learning for Image Recognition*.
- Calibración: Guo et al. (2017), *On Calibration of Modern Neural Networks*.
- Detector de caras: pesos `AdamCodd/YOLOv11n-face-detection` (Hugging Face), sobre Ultralytics YOLO.
  Hay que revisar su licencia antes de redistribuirlos.
