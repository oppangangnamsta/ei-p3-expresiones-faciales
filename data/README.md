# Datos

Los datasets no los subimos al repositorio (está en el `.gitignore`): pesan mucho y sus licencias no
permiten redistribuirlos. Cada uno de nosotros los descarga por su cuenta, respetando la licencia, y los
coloca en `data/raw/`.

Trabajamos con dos datasets:

| Dataset | Para qué lo usamos | Dónde se consigue | Licencia |
|---|---|---|---|
| FER2013 | entrenar y evaluar los modelos | https://www.kaggle.com/datasets/msambare/fer2013 | investigación |
| KDEF | solo evaluar (por persona y por ángulo de la cabeza) | https://kdef.se/ (con registro) | no comercial |

Fecha de descarga y versión (rellenar): FER2013 ____ · KDEF ____

## Paso 1. Descargar FER2013

Se descarga desde Kaggle con el botón *Download*, o con la CLI de Kaggle (hace falta tu token en
`~/.kaggle/kaggle.json`, ver https://www.kaggle.com/docs/api):

```bash
kaggle datasets download -d msambare/fer2013 -p data/raw/fer2013 --unzip
```

Hay que descomprimirlo en `data/raw/fer2013/` para que queden las carpetas `train/` y `test/`.

## Paso 2. Descargar KDEF

Se pide el acceso en https://kdef.se/ y se descarga `KDEF_and_AKDEF.zip`. Dentro vienen dos conjuntos y
nosotros solo usamos KDEF (AKDEF no). Las carpetas de las personas (`AF01`, `AF02`... `BM35`) se copian
directamente en `data/raw/kdef/`, sin dejar ninguna carpeta `KDEF` en medio, porque el código no la espera.

## Paso 3. Comprobar que está bien colocado

Tiene que quedar así:

```
data/
├── raw/
│   ├── fer2013/
│   │   ├── train/<clase>/*.jpg
│   │   └── test/<clase>/*.jpg
│   └── kdef/
│       ├── AF01/   AF01AFFL.JPG, AF01AFHL.JPG, AF01AFS.JPG, ...
│       ├── AF02/
│       └── ...     (hasta BM35)
└── processed/      (se genera solo, ver el paso 4)
```

Para asegurarnos, este comando cuenta las imágenes de cada dataset (desde la raíz del repositorio):

```bash
python -c "from pathlib import Path; print('FER2013:', len(list(Path('data/raw/fer2013').glob('*/*/*.jpg'))), '(esperado 35887)'); print('KDEF:', len(list(Path('data/raw/kdef').glob('*/*.[Jj][Pp][Gg]'))), '(esperado 4900)')"
```

Si los números no salen, algo está mal colocado.

## Paso 4. Datos procesados

Estos no hay que crearlos a mano, salen solos al ejecutar los scripts (ver el `README.md` principal):

```
data/processed/kdef/                 caras de KDEF recortadas (48x48 en gris) e index.csv
data/processed/fer2013_hashes.csv    caché para detectar imágenes repetidas
data/processed/features/             caché de las características HOG
```

## Clases

Usamos las 7 expresiones básicas: `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad` y `surprise`.
Son los nombres de las carpetas de FER2013, y KDEF se pasa a esta lista en `src/datasets.py`.

---

# Lo que hay que tener en cuenta de cada dataset

## FER2013

- Tiene unas 28.700 imágenes de train y 7.200 de test, de 48x48 en gris y con la cara ya recortada.
- Las 7 clases están muy desbalanceadas: `disgust` tiene unas 4 veces menos imágenes que la siguiente.
- Las etiquetas tienen ruido (se recogieron de búsquedas en internet). Una persona acierta más o menos
  el 65 %.
- No trae identificador de persona, así que con él no se puede evaluar por persona. Para eso usamos KDEF.
- No trae validación. Separamos nosotros un 10 % de train en `src/datasets.py`, manteniendo la
  proporción de clases.
- Tiene imágenes duplicadas. Al revisarlo vimos que 568 imágenes de test (el 7,9 %) son copias exactas
  de imágenes de train, y que dentro de train hay más de mil repeticiones, algunas con etiquetas
  distintas. Un modelo acierta un 94 % de esas copias de memoria, y eso infla las métricas del test
  (con el método base, el macro-F1 pasa de 0,510 a 0,562).
  - Por eso `load_dataset("fer2013", ...)` quita los duplicados por defecto (`deduplicate: true` en la
    config). Quedan 34.001 imágenes (24.690 train, 2.744 val y 6.567 test) y ninguna se repite entre
    particiones.
  - Con `deduplicate: false` se usa el split original, que sirve para comparar con artículos publicados.
    Para obtener ese 0,562 hay que volver a ejecutar `src.baseline`.
- Ojo con el orden de las clases. Hay que usar siempre esta versión de carpetas y los índices de
  `CLASSES`: el `fer2013.csv` original numera las clases en otro orden (0 angry, 1 disgust, 2 fear,
  3 happy, 4 sad, 5 surprise, 6 neutral). Si se mezclan las dos versiones, las métricas salen mal y no
  da ningún error.

## KDEF

- Son 4.900 fotos en color de 562x762: 70 personas (35 mujeres y 35 hombres) × 7 expresiones × 5 ángulos
  (-90°, -45°, 0°, 45°, 90°) × 2 sesiones (A y B).
- Las expresiones son posadas, con el mismo fondo y la misma ropa, y las personas tienen entre 20 y 30 años.
- El nombre de cada foto dice la sesión, el sexo, el número de persona, la expresión y el ángulo. Por
  ejemplo, `AF01ANHL.JPG` es la sesión A, mujer 01, enfado, medio perfil izquierdo.
- Dos ficheros vienen con el nombre mal escrito (`AF31V.JPG` y `AM31H.JPG`). Los corregimos al cargar,
  en `src/datasets.py`.
- Diez fotos vienen completamente negras (`AF01SUFR`, `AF10AFFR`, `AF11NEHL`, `AF20DIHL`, `AM25DIFL`,
  `AM34DIFR`, `BF13NEHR`, `BM21DIFL`, `BM22DIHL` y `BM24DIFL`). `src/preprocess.py` las marca con
  `blank=True` y no las evaluamos.
- Solo lo usamos para evaluar, nunca para entrenar ni para ajustar parámetros.
