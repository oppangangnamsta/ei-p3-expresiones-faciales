"""
funciones de evaluación: métricas globales, métricas por grupo (persona, ángulo...) y las
perturbaciones que usa el estudio de robustez (src/robustez.py).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from src.datasets import CLASSES


def global_metrics(labels: np.ndarray, preds: np.ndarray) -> dict:
    """
    calcula las métricas globales de un modelo sobre un conjunto de imágenes.

    parámetros:
        labels: etiquetas reales (números del 0 al 6).
        preds: etiquetas que ha predicho el modelo.

    devuelve:
        diccionario con el acierto (accuracy), el macro-f1, la matriz de confusión y el informe
        de sklearn con precisión, recall y f1 de cada clase.
    """
    return {
        "accuracy": float((labels == preds).mean()),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
        "confusion_matrix": confusion_matrix(labels, preds, labels=range(len(CLASSES))).tolist(),
        "report": classification_report(labels, preds, target_names=CLASSES, output_dict=True, zero_division=0),
    }


def metrics_by_group(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """
    calcula el macro-f1 por grupos, por ejemplo por persona o por ángulo de la cabeza.

    parámetros:
        df: tabla con las columnas label (real), pred (predicha) y la columna de los grupos.
        group_col: nombre de la columna por la que se agrupa (por ejemplo "subject" o "angle").

    devuelve:
        tabla con una fila por grupo y las columnas n (número de imágenes) y macro_f1.
    """
    return (
        df.groupby(group_col)
        .apply(lambda g: pd.Series({"n": len(g), "macro_f1": f1_score(g["label"], g["pred"], average="macro")}))
        .reset_index()
    )


# perturbaciones para estudiar cuándo se confunde el modelo. se aplican sobre la cara ya recortada
# (uint8, gris, size x size), así que son aproximadas: las franjas de los ojos y la boca son fijas.
PERTURBATIONS = ["occlusion_eyes", "occlusion_mouth", "low_light", "blur", "low_resolution"]


def perturb(image: np.ndarray, kind: str, rng: np.random.Generator | None = None) -> np.ndarray:
    """
    aplica una perturbación a una cara recortada para ver cómo afecta a las predicciones.

    parámetros:
        image: imagen en gris uint8 con forma [alto, ancho].
        kind: tipo de perturbación, uno de PERTURBATIONS (oclusión de ojos o boca, poca luz,
            desenfoque o baja resolución).
        rng: generador de números aleatorios, solo se usa en "low_light" para el ruido.

    devuelve:
        copia de la imagen con la perturbación aplicada (la original no se modifica).
    """
    import cv2

    h, w = image.shape
    img = image.copy()
    if kind == "occlusion_eyes":
        # se tapa la franja de los ojos con el gris medio de la cara
        img[int(0.20 * h):int(0.45 * h), :] = int(image.mean())
    elif kind == "occlusion_mouth":
        # se tapa la franja de la boca
        img[int(0.62 * h):int(0.92 * h), :] = int(image.mean())
    elif kind == "low_light":
        # poca luz: se oscurece la imagen (se multiplica por 0.25) y se añade ruido
        rng = rng or np.random.default_rng(0)
        img = np.clip(img.astype(np.float32) * 0.25 + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    elif kind == "blur":
        img = cv2.GaussianBlur(img, (7, 7), 1.5)
    elif kind == "low_resolution":
        # baja resolución: se reduce a 16x16 y se vuelve a ampliar al tamaño original
        img = cv2.resize(cv2.resize(img, (16, 16), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        raise ValueError(f"perturbación desconocida: {kind}")
    return img