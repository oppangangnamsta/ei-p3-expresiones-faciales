# Datos

Esta carpeta no se sube al repositorio (ver `.gitignore`). Cada integrante descarga los datasets
por su cuenta, respetando su licencia, y los coloca con esta estructura:

```
data/
  raw/
    fer2013/    # dataset principal (Kaggle)
      train/<clase>/*.jpg
      test/<clase>/*.jpg
    kdef/       # KDEF (registro, uso no comercial): evaluación entre datasets y por persona
      KDEF/<AF01..BM35>/*.JPG   # contenido de KDEF_and_AKDEF.zip (AKDEF no se usa)
    rafdb/      # RAF-DB (opcional, acuerdo académico)
  processed/    # generado por src/preprocess.py
```

## FER2013 (dataset principal)

Kaggle: https://www.kaggle.com/datasets/msambare/fer2013

Descarga manual: botón *Download* en Kaggle, y descomprimir el zip en `data/raw/fer2013/` de forma
que queden las carpetas `train/` y `test/`.

Con la CLI de Kaggle (necesita tu token en `~/.kaggle/kaggle.json`, ver https://www.kaggle.com/docs/api):

```bash
kaggle datasets download -d msambare/fer2013 -p data/raw/fer2013 --unzip
```

Características a tener en cuenta (van al póster, apartado *limitaciones*):
- ~28.7k imágenes de train y ~7.2k de test, 48×48 en escala de grises, caras ya recortadas.
- 7 clases muy desbalanceadas (`disgust` tiene ~4 veces menos ejemplos que la siguiente).
- Etiquetas con ruido (recogidas de búsquedas web): el techo de accuracy humana ronda el 65 %.
- **Sin identificador de persona**: no permite evaluación independiente de sujeto. Para eso se usa KDEF.
- Sin partición de validación: `src/datasets.py` separa un 10 % estratificado de train.
- **Imágenes duplicadas.** 568 imágenes de test (7,9 %) son copias exactas de imágenes de train, y
  dentro de train hay más de mil repeticiones (algunas con etiquetas distintas). Un modelo acierta
  ~94 % de las copias de memoria, lo que infla las métricas de test (con el método base, de 0,507 a
  0,562 de macro-F1). Por eso `load_dataset("fer2013", ...)` las quita por defecto
  (`deduplicate: true` en la config): quedan 34.001 imágenes (24.690 train, 2.744 val, 6.567 test)
  sin ninguna compartida entre particiones. Con `deduplicate: false` se usa el split original, que
  sirve para comparar con artículos publicados.
- **Etiquetas:** usad siempre esta versión de carpetas y los índices de `CLASSES`. El `fer2013.csv`
  original numera las clases en otro orden (0 angry, 1 disgust, 2 fear, 3 happy, **4 sad,
  5 surprise, 6 neutral**); mezclar ambas versiones da métricas erróneas sin ningún error visible.

## KDEF (solo evaluación)

4.900 fotos en color de 562×762: 70 personas (35 mujeres, 35 hombres) × 7 expresiones × 5 ángulos
(-90°, -45°, 0°, 45°, 90°) × 2 sesiones (A y B). Expresiones posadas, mismo fondo y ropa, personas
de 20 a 30 años. Dos ficheros vienen con el nombre mal escrito (`AF31V.JPG`, `AM31H.JPG`);
`src/datasets.py` los corrige al cargar. Además, 10 fotos vienen completamente negras
(`AF01SUFR`, `AF10AFFR`, `AF11NEHL`, `AF20DIHL`, `AM25DIFL`, `AM34DIFR`, `BF13NEHR`, `BM21DIFL`,
`BM22DIHL`, `BM24DIFL`); `src/preprocess.py` las marca con `blank=True` y no se evalúan.

## Otros datasets

| Dataset | Dónde obtenerlo | Licencia / permisos | Uso | Estado |
|---|---|---|---|---|
| FER2013 | https://www.kaggle.com/datasets/msambare/fer2013 | Investigación | Entrenamiento y test | descargado |
| KDEF | https://kdef.se/ | No comercial; registro | Test entre datasets y por persona | descargado (KDEF_and_AKDEF.zip) |
| RAF-DB | http://www.whdeng.cn/RAF/model1.html | Investigación; acuerdo | Opcional (análisis por grupos) | _opcional_ |

Anotad aquí la fecha de descarga y la versión usada de cada uno.

## Clases

Se usan las 7 expresiones básicas: `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`,
`surprise`. Coinciden con los nombres de carpeta de FER2013; el resto de datasets se mapea a esta
lista en `src/datasets.py`.
