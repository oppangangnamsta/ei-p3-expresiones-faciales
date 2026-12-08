"""Detección y recorte de caras para llevar KDEF al formato de FER2013 (48x48, gris).

FER2013 ya viene recortado a 48x48: no se le aplica detección. A KDEF (562x762, color) se le
detecta la cara con el detector Haar frontal de OpenCV, se recorta con un pequeño margen y se
reduce a 48x48 en gris. Las fotos en las que no se detecta cara se registran en el CSV con
detected=False: son un resultado más, no un error a ocultar.

En los perfiles completos (±90°) el detector frontal casi nunca acierta y, cuando "detecta",
revisando los recortes son orejas o pelo (falsos positivos). Por eso usable=False para ±90°
y la evaluación en KDEF se limita a -45°, 0° y 45°.

Salida: data/processed/kdef/<fichero>.png y data/processed/kdef/index.csv
"""
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

from src.datasets import load_dataset
from src.utils import ensure_dir, load_config, parse_args, set_seed

FER_SIZE = 48
MARGIN = 0.1  # margen alrededor de la caja detectada, como fracción de su lado

_detector = None


def get_detector():
    global _detector
    if _detector is None:
        _detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return _detector


def detect_and_crop(image_bgr, size: int = FER_SIZE):
    """Devuelve la cara más grande recortada a size x size en gris, o None si no hay cara."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    faces = get_detector().detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    m = int(MARGIN * w)
    x0, y0 = max(x - m, 0), max(y - m, 0)
    x1, y1 = min(x + w + m, gray.shape[1]), min(y + h + m, gray.shape[0])
    return cv2.resize(gray[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)


def preprocess_kdef(raw_dir: str, processed_dir: str) -> pd.DataFrame:
    out_dir = ensure_dir(Path(processed_dir) / "kdef")
    df = load_dataset("kdef", raw_dir)
    processed, detected, blank = [], [], []
    for path in tqdm(df["path"], desc="KDEF"):
        image = cv2.imread(path)
        # 10 fotos de la distribución original son completamente negras
        blank.append(bool(image.mean() < 10))
        face = detect_and_crop(image)
        out = out_dir / (Path(path).stem.upper() + ".png")
        if face is not None:
            cv2.imwrite(str(out), face)
        processed.append(str(out) if face is not None else None)
        detected.append(face is not None)
    df["raw_path"] = df["path"]
    df["path"] = processed
    df["blank"] = blank
    df["detected"] = detected
    df["usable"] = df["detected"] & (df["angle"].abs() < 90)
    df.to_csv(out_dir / "index.csv", index=False)
    return df


def main():
    args = parse_args("Preprocesado de caras")
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    df = preprocess_kdef(cfg["data"]["raw_dir"], cfg["data"]["processed_dir"])
    print("Detección y fotos utilizables por ángulo:")
    print(df[~df["blank"]].groupby("angle")[["detected", "usable"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
