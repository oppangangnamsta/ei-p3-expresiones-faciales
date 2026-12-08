"""Carga de datasets y mapeo de sus etiquetas a las 7 clases comunes.

Cada loader devuelve un DataFrame con columnas:
    path      ruta a la imagen (recortada en data/processed)
    label     índice en CLASSES
    subject   identificador de persona (None si el dataset no lo tiene)
    split     train | val | test
    + metadatos opcionales (edad, género, pose...) para el análisis por grupos
"""
import hashlib
import re
from pathlib import Path

import pandas as pd

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

# Etiquetas originales de RAF-DB (1..7) -> nombre de clase común
RAFDB_LABELS = {1: "surprise", 2: "fear", 3: "disgust", 4: "happy", 5: "sad", 6: "angry", 7: "neutral"}

# Códigos de expresión en los nombres de fichero de KDEF
KDEF_LABELS = {"AF": "fear", "AN": "angry", "DI": "disgust", "HA": "happy", "NE": "neutral", "SA": "sad", "SU": "surprise"}

# Ángulo de la cabeza en grados (negativo = girada a la izquierda)
KDEF_ANGLES = {"FL": -90, "HL": -45, "S": 0, "HR": 45, "FR": 90}

# Dos ficheros de la distribución original tienen el nombre mal escrito (comprobado viéndolos)
KDEF_MISNAMED = {"AF31V.JPG": "AF31SAHL.JPG", "AM31H.JPG": "AM31SUHR.JPG"}

KDEF_PATTERN = re.compile(r"([AB])([FM])(\d{2})(AF|AN|DI|HA|NE|SA|SU)(FL|HL|S|HR|FR)\.JPE?G")


def load_rafdb(raw_dir: str) -> pd.DataFrame:
    # TODO: leer list_patition_label.txt y, si se usa, las anotaciones demográficas
    raise NotImplementedError


def _image_hash(path: str) -> str:
    """Hash de los píxeles (no del fichero), para detectar la misma imagen guardada dos veces."""
    import cv2

    return hashlib.md5(cv2.imread(path, cv2.IMREAD_GRAYSCALE).tobytes()).hexdigest()


def image_hashes(paths, cache: Path) -> pd.Series:
    """Hash de cada imagen, cacheado en disco (leer 36k ficheros tarda)."""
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
    """Quita las imágenes repetidas de FER2013.

    El split original tiene ~8 % del test copiado en train (el modelo las "acierta" de memoria)
    y más de mil repeticiones dentro de train. Se eliminan:
      1. las imágenes de train repetidas con etiquetas distintas (no sabemos cuál es la buena),
      2. las demás repeticiones dentro de cada partición (se queda la primera),
      3. las imágenes de test que también están en train.
    """
    df = df.assign(hash=image_hashes(df["path"], cache).to_numpy())
    n_labels = df.groupby(["split", "hash"])["label"].transform("nunique")
    df = df[n_labels == 1]
    df = df.drop_duplicates(subset=["split", "hash"])
    df = df[~((df["split"] == "test") & df["hash"].isin(df.loc[df["split"] == "train", "hash"]))]
    return df.drop(columns="hash").reset_index(drop=True)


def load_fer2013(raw_dir: str, val_fraction: float = 0.1, seed: int = 42, deduplicate: bool = True) -> pd.DataFrame:
    """Versión de Kaggle (msambare/fer2013): fer2013/{train,test}/<clase>/*.jpg.

    Las imágenes ya son caras recortadas de 48x48 en gris. No hay ID de persona, así que
    el análisis entre personas se hace con KDEF. Por defecto se quitan los duplicados (ver
    deduplicate_fer2013) y después se separa la validación de train de forma estratificada,
    así que val tampoco comparte imágenes con train ni con test.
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

    train_idx = df.index[df["split"] == "train"]
    _, val_idx = train_test_split(
        train_idx, test_size=val_fraction, stratify=df.loc[train_idx, "label"], random_state=seed
    )
    df.loc[val_idx, "split"] = "val"
    return df


def load_kdef(raw_dir: str) -> pd.DataFrame:
    """KDEF original: kdef/KDEF/<sesión><sexo><nº>/<sesión><sexo><nº><expresión><ángulo>.JPG.

    Ej. AF01ANHL.JPG -> sesión A, mujer 01, enfado, medio perfil izquierdo. Solo se usa para
    evaluar, así que todo va a split "test". subject identifica a la persona (F01) y no a la
    sesión, para que las dos sesiones de una misma persona cuenten juntas.
    """
    root = Path(raw_dir) / "kdef" / "KDEF"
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


LOADERS = {"rafdb": load_rafdb, "fer2013": load_fer2013, "kdef": load_kdef}


def load_dataset(name: str, raw_dir: str, **kwargs) -> pd.DataFrame:
    return LOADERS[name](raw_dir, **kwargs)
