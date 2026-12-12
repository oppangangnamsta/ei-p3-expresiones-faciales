"""
carga de los datasets (fer2013 y kdef) y paso de sus etiquetas a las 7 clases comunes.

cada función de carga devuelve una tabla (dataframe) con las columnas:
    path      ruta de la imagen
    label     número de la clase dentro de CLASSES
    subject   identificador de la persona (None si el dataset no lo tiene)
    split     train, val o test
y, según el dataset, alguna columna más (sesión, sexo, ángulo de la cabeza...) para analizar por grupos.
"""
import hashlib
import re
from pathlib import Path

import pandas as pd

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

# códigos de expresión que aparecen en el nombre de los ficheros de kdef
KDEF_LABELS = {"AF": "fear", "AN": "angry", "DI": "disgust", "HA": "happy", "NE": "neutral", "SA": "sad", "SU": "surprise"}

# ángulo de la cabeza en grados (negativo = girada a la izquierda)
KDEF_ANGLES = {"FL": -90, "HL": -45, "S": 0, "HR": 45, "FR": 90}

# dos ficheros de kdef tienen el nombre mal escrito (lo comprobamos viendo las fotos)
KDEF_MISNAMED = {"AF31V.JPG": "AF31SAHL.JPG", "AM31H.JPG": "AM31SUHR.JPG"}

# formato del nombre: sesión (A o B), sexo (F o M), número de persona, expresión y ángulo
KDEF_PATTERN = re.compile(r"([AB])([FM])(\d{2})(AF|AN|DI|HA|NE|SA|SU)(FL|HL|S|HR|FR)\.JPE?G")


def _image_hash(path: str) -> str:
    """
    calcula el hash de los píxeles de una imagen (no del fichero). sirve para detectar la
    misma imagen guardada dos veces aunque el fichero se llame distinto.

    parámetros:
        path: ruta de la imagen.

    devuelve:
        hash md5 de la imagen en gris, como texto.
    """
    import cv2

    return hashlib.md5(cv2.imread(path, cv2.IMREAD_GRAYSCALE).tobytes()).hexdigest()


def image_hashes(paths, cache: Path) -> pd.Series:
    """
    calcula el hash de cada imagen de una lista. como leer decenas de miles de ficheros tarda,
    el resultado se guarda en un csv y la próxima vez se reutiliza.

    parámetros:
        paths: rutas de las imágenes.
        cache: csv donde se guardan (o de donde se leen) los hashes.

    devuelve:
        serie de pandas con el hash de cada imagen, en el mismo orden que paths.
    """
    paths = pd.Series(list(paths))
    if cache.exists():
        cached = pd.read_csv(cache).set_index("path")["hash"]
        if paths.isin(cached.index).all():
            return paths.map(cached)
    from joblib import Parallel, delayed

    hashes = Parallel(n_jobs=-1, batch_size=256)(delayed(_image_hash)(p) for p in paths)
    cache.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"path": paths, "hash": hashes}).to_csv(cache, index=False)
    return pd.Series(hashes)


def deduplicate_fer2013(df: pd.DataFrame, cache: Path) -> pd.DataFrame:
    """
    quita las imágenes repetidas de fer2013.

    el split original tiene un 8 % del test copiado en train (el modelo las acertaría de memoria)
    y más de mil repeticiones dentro de train. se eliminan:
      1. las imágenes de train repetidas con etiquetas distintas (no sabemos cuál es la correcta),
      2. el resto de repeticiones dentro de cada partición (se queda la primera),
      3. las imágenes de test que también están en train.

    parámetros:
        df: tabla de fer2013 con las columnas path, label y split.
        cache: csv donde se guardan los hashes de las imágenes.

    devuelve:
        la misma tabla sin las imágenes repetidas.
    """
    df = df.assign(hash=image_hashes(df["path"], cache).to_numpy())
    n_labels = df.groupby(["split", "hash"])["label"].transform("nunique")
    df = df[n_labels == 1]
    df = df.drop_duplicates(subset=["split", "hash"])
    df = df[~((df["split"] == "test") & df["hash"].isin(df.loc[df["split"] == "train", "hash"]))]
    return df.drop(columns="hash").reset_index(drop=True)


def load_fer2013(raw_dir: str, val_fraction: float = 0.1, seed: int = 42, deduplicate: bool = True) -> pd.DataFrame:
    """
    carga fer2013 (versión de kaggle msambare/fer2013, con carpetas fer2013/{train,test}/<clase>/*.jpg).

    las imágenes ya son caras recortadas de 48x48 en gris. no hay identificador de persona, así
    que el análisis por personas se hace con kdef. por defecto se quitan los duplicados y después se
    separa la validación a partir de train de forma estratificada (misma proporción de clases),
    así val tampoco comparte imágenes ni con train ni con test.

    parámetros:
        raw_dir: carpeta con los datos originales (data/raw).
        val_fraction: fracción de train que se separa para validación.
        seed: semilla para que la separación siempre salga igual.
        deduplicate: si es true, se quitan las imágenes repetidas.

    devuelve:
        tabla con las columnas path, label, subject y split (train, val o test).
    """
    from sklearn.model_selection import train_test_split

    root = Path(raw_dir) / "fer2013"
    rows = []
    for split in ("train", "test"):
        for label, name in enumerate(CLASSES):
            for path in sorted((root / split / name).glob("*.jpg")):
                rows.append({"path": str(path), "label": label, "subject": None, "split": split})
    df = pd.DataFrame(rows)
    if df.empty:
        raise FileNotFoundError(f"No se encontraron imágenes en {root}; ver data/README.md")
    if deduplicate:
        df = deduplicate_fer2013(df, Path(raw_dir).parent / "processed" / "fer2013_hashes.csv")

    # la validación se saca de train, manteniendo la proporción de cada clase
    train_idx = df.index[df["split"] == "train"]
    _, val_idx = train_test_split(
        train_idx, test_size=val_fraction, stratify=df.loc[train_idx, "label"], random_state=seed
    )
    df.loc[val_idx, "split"] = "val"
    return df


def load_kdef(raw_dir: str) -> pd.DataFrame:
    """
    carga kdef a partir de los nombres de los ficheros: kdef/<sesión><sexo><nº>/<sesión><sexo><nº><expresión><ángulo>.JPG.

    por ejemplo AF01ANHL.JPG es sesión A, mujer 01, enfado, medio perfil izquierdo. kdef solo se usa
    para evaluar, así que todo va al split "test". subject identifica a la persona (por ejemplo F01) y
    no a la sesión, para que las dos sesiones de una misma persona cuenten juntas.

    parámetros:
        raw_dir: carpeta con los datos originales (data/raw).

    devuelve:
        tabla con las columnas path, label, subject, split, session, sex y angle.
    """
    root = Path(raw_dir) / "kdef"
    rows, skipped = [], []
    for path in sorted(root.glob("*/*")):
        name = path.name.upper()
        m = KDEF_PATTERN.fullmatch(KDEF_MISNAMED.get(name, name))
        if not m:
            skipped.append(path.name)
            continue
        session, sex, num, expr, angle = m.groups()
        rows.append({
            "path": str(path),
            "label": CLASSES.index(KDEF_LABELS[expr]),
            "subject": f"{sex}{num}",
            "split": "test",
            "session": session,
            "sex": sex,
            "angle": KDEF_ANGLES[angle],
        })
    if not rows:
        raise FileNotFoundError(f"No se encontraron imágenes en {root}; ver data/README.md")
    if skipped:
        print(f"KDEF: {len(skipped)} ficheros con nombre no reconocido ignorados: {skipped[:10]}")
    return pd.DataFrame(rows)


LOADERS = {"fer2013": load_fer2013, "kdef": load_kdef}


def load_dataset(name: str, raw_dir: str, **kwargs) -> pd.DataFrame:
    """
    carga un dataset por su nombre.

    parámetros:
        name: "fer2013" o "kdef".
        raw_dir: carpeta con los datos originales.
        **kwargs: opciones que se pasan a la función de carga (por ejemplo val_fraction o deduplicate).

    devuelve:
        la tabla del dataset (ver el principio del fichero para las columnas).
    """
    return LOADERS[name](raw_dir, **kwargs)
