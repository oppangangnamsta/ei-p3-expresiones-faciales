"""
reconocimiento de la expresión en un fotograma: yolo, recorte, modelo y probabilidades calibradas.

es el mismo camino que se usó para evaluar con kdef (src.preprocess.find_face y square_crop con el
mismo margen, 48x48 en gris y src.models.to_tensor), así que lo que se midió en results/ también
vale para la demo.
"""
import json
from pathlib import Path

import cv2
import torch

from src.calibrate import apply_temperature
from src.datasets import CLASSES
from src.models import build_model, to_tensor
from src.preprocess import find_face, square_crop


class Reconocedor:
    """
    carga el modelo elegido para la demo (demo.model en la config) y su temperatura de calibración.

    parámetros del constructor:
        cfg: diccionario con la configuración (el contenido de configs/default.yaml).
        device: "cuda" o "cpu". si no se indica se usa cuda cuando está disponible.
    """

    def __init__(self, cfg: dict, device: str | None = None):
        nombre = cfg["demo"]["model"]
        d = cfg["data"]
        self.detector, self.weights = d["detector"], d["yolo_weights"]
        self.margin, self.size = d["crop_margin"], d["image_size"]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        ckpt = Path(cfg["checkpoint_dir"]) / f"{nombre}.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"No existe {ckpt}; entrena antes el modelo: python -m src.train --model {nombre}")
        self.model = build_model(cfg["models"][nombre]["arch"], len(CLASSES), pretrained=False).to(self.device)
        self.model.load_state_dict(torch.load(ckpt, map_location=self.device))
        self.model.eval()

        # la temperatura la calcula src.calibrate. si no existe se usa 1.0, que equivale a no calibrar
        cal = Path(cfg["output_dir"]) / nombre / "calibration.json"
        self.temperature = json.load(open(cal))["temperature"] if cal.exists() else 1.0

    @torch.no_grad()
    def procesar(self, frame_bgr):
        """
        detecta la cara de un fotograma y calcula las probabilidades de cada expresión.

        parámetros:
            frame_bgr: fotograma de la webcam en color (formato bgr de opencv).

        devuelve:
            diccionario con "box" (caja de la cara), "probs" (7 probabilidades calibradas) y
            "crop" (la cara de 48x48 en gris que ve el modelo), o None si no hay cara.
        """
        box = find_face(frame_bgr, self.detector, self.weights)
        if box is None:
            return None
        crop = square_crop(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), box, self.margin)
        if crop.size == 0:
            return None  # la caja quedó fuera de la imagen y el recorte está vacío
        crop = cv2.resize(crop, (self.size, self.size), interpolation=cv2.INTER_AREA)
        logits = self.model(to_tensor(crop[None]).to(self.device)).cpu().numpy()
        return {"box": box, "probs": apply_temperature(logits, self.temperature)[0], "crop": crop}
