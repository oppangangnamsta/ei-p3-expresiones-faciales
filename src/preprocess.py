"""
detección y recorte de caras para dejar kdef en el mismo formato que fer2013 (48x48 en gris).

fer2013 ya viene recortado a 48x48, así que no se le aplica detección. a kdef (562x762, en color)
se le detecta la cara, se recorta un cuadrado con margen alrededor de la caja y se reduce a 48x48
en gris (si el recorte no fuera cuadrado la cara saldría deformada). las fotos en las que no se
detecta cara se guardan en el csv con detected=False, no se esconden.

el detector se elige en configs/default.yaml (data.detector):
    yolo  red yolo entrenada con caras (pesos en data.yolo_weights), aguanta mejor los giros
    haar  detector clásico de opencv, solo caras de frente y no hace falta descargar nada

ángulos usables: con yolo se usan los 5 (de -90° a 90°, al revisar los recortes vimos que son
caras de perfil correctas). con haar solo -45°, 0° y 45°, porque en los perfiles casi nunca acierta
y cuando "detecta" recorta orejas o pelo. las fotos negras de kdef nunca se usan.

salida: data/processed/kdef/<fichero>.png y data/processed/kdef/index.csv
si se cambia el detector o el margen hay que repetir este paso, borrar la caché de hog
(data/processed/features/*/hog_kdef.npy) y volver a ejecutar src.baseline y src.train.
"""
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

from src.datasets import load_dataset
from src.utils import ensure_dir, load_config, parse_args, set_seed

FER_SIZE = 48

_cache = {}  # guarda los detectores ya cargados para no cargarlos en cada imagen


def get_detector(name: str, weights: str | None = None):
    """
    carga el detector de caras una sola vez y lo reutiliza en las siguientes llamadas.

    parámetros:
        name: "yolo" o "haar".
        weights: ruta de los pesos de yolo (solo hace falta con "yolo").

    devuelve:
        el detector ya cargado (modelo yolo o clasificador haar de opencv).
    """
    if name not in _cache:
        if name == "haar":
            _cache[name] = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        elif name == "yolo":
            if not weights or not Path(weights).exists():
                raise FileNotFoundError(
                    f"No se encuentran los pesos de YOLO en '{weights}'. Descárgalos (ver README, apartado "
                    "'Pesos de YOLO') y colócalos ahí, o usa data.detector: haar en la config."
                )
            from ultralytics import YOLO

            _cache[name] = YOLO(weights)
        else:
            raise ValueError(f"Detector desconocido: {name} (usa 'yolo' o 'haar')")
    return _cache[name]


def find_face(image_bgr, detector: str = "yolo", weights: str | None = None):
    """
    busca la cara más grande de una imagen.

    parámetros:
        image_bgr: imagen en color con el formato de opencv (bgr).
        detector: "yolo" o "haar".
        weights: ruta de los pesos de yolo (solo para "yolo").

    devuelve:
        tupla (x1, y1, x2, y2) con la caja de la cara más grande, o None si no se detecta ninguna.
    """
    det = get_detector(detector, weights)
    if detector == "haar":
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        faces = det.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        return float(x), float(y), float(x + w), float(y + h)
    boxes = det(image_bgr, verbose=False)[0].boxes.xyxy.cpu().numpy()
    if len(boxes) == 0:
        return None
    # si hay varias caras nos quedamos con la de mayor área
    x1, y1, x2, y2 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    return float(x1), float(y1), float(x2), float(y2)


def square_crop(image, box, margin: float):
    """
    recorta un cuadrado centrado en la caja de la cara.

    parámetros:
        image: imagen (en gris o en color) de la que se recorta.
        box: caja de la cara (x1, y1, x2, y2).
        margin: margen a cada lado como fracción del lado de la caja. con un valor negativo el
            recorte queda más pequeño que la caja (en la config usamos -0.1).

    devuelve:
        el recorte cuadrado. el lado es el de la caja más grande por (1 + 2 * margin), y se corta
        si se sale de la imagen.
    """
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1 + 2 * margin)
    return image[max(int(cy - side / 2), 0):min(int(cy + side / 2), h),
                 max(int(cx - side / 2), 0):min(int(cx + side / 2), w)]


def detect_and_crop(image_bgr, size: int = FER_SIZE, detector: str = "yolo",
                    weights: str | None = None, margin: float = 0.2):
    """
    detecta la cara más grande, la recorta y la deja en gris y en size x size.

    parámetros:
        image_bgr: imagen en color (bgr).
        size: lado final de la imagen en píxeles (48).
        detector: "yolo" o "haar".
        weights: ruta de los pesos de yolo.
        margin: margen del recorte (ver square_crop).

    devuelve:
        imagen en gris de size x size, o None si no se ha detectado ninguna cara.
    """
    box = find_face(image_bgr, detector, weights)
    if box is None:
        return None
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    # INTER_AREA es la interpolación recomendada para reducir imágenes
    return cv2.resize(square_crop(gray, box, margin), (size, size), interpolation=cv2.INTER_AREA)


def preprocess_kdef(raw_dir: str, processed_dir: str, detector: str = "yolo",
                    weights: str | None = None, margin: float = 0.2) -> pd.DataFrame:
    """
    recorta todas las fotos de kdef y guarda las caras y una tabla (index.csv) con lo que ha pasado
    con cada foto.

    parámetros:
        raw_dir: carpeta con los datos originales.
        processed_dir: carpeta donde se guardan los recortes y el csv.
        detector: "yolo" o "haar".
        weights: ruta de los pesos de yolo.
        margin: margen del recorte.

    devuelve:
        tabla con las columnas de load_kdef y además raw_path (foto original), path (recorte),
        blank (foto negra), detected (se encontró cara), usable (se puede usar) y detector.
    """
    out_dir = ensure_dir(Path(processed_dir) / "kdef")
    df = load_dataset("kdef", raw_dir)
    processed, detected, blank = [], [], []
    for path in tqdm(df["path"], desc=f"KDEF ({detector})"):
        image = cv2.imread(path)
        # 10 fotos de la distribución original son completamente negras
        blank.append(bool(image.mean() < 10))
        face = detect_and_crop(image, detector=detector, weights=weights, margin=margin)
        out = out_dir / (Path(path).stem.upper() + ".png")
        if face is not None:
            cv2.imwrite(str(out), face)
        processed.append(str(out) if face is not None else None)
        detected.append(face is not None)
    df["raw_path"] = df["path"]
    df["path"] = processed
    df["blank"] = blank
    df["detected"] = detected
    # una foto es usable si se detectó la cara, no es negra y el ángulo está dentro del rango del detector
    max_angle = 90 if detector == "yolo" else 45
    df["usable"] = df["detected"] & ~df["blank"] & (df["angle"].abs() <= max_angle)
    df["detector"] = detector
    df.to_csv(out_dir / "index.csv", index=False)
    return df


def main():
    """
    lee la configuración, recorta kdef y enseña cuántas fotos se detectan y se pueden usar por ángulo.

    parámetros:
        ninguno (usa --config de la línea de comandos).

    devuelve:
        nada. los recortes y el csv se guardan en data/processed/kdef/.
    """
    args = parse_args("Preprocesado de caras")
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    d = cfg["data"]
    detector = d.get("detector", "yolo")
    print(f"Detector: {detector}")
    df = preprocess_kdef(d["raw_dir"], d["processed_dir"], detector=detector,
                         weights=d.get("yolo_weights"), margin=d.get("crop_margin", 0.2))
    print("Detección y fotos utilizables por ángulo:")
    print(df[~df["blank"]].groupby("angle")[["detected", "usable"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
