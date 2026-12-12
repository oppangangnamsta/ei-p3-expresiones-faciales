"""
método base: hog + svm (kernel rbf) sobre caras de 48x48 en gris.

se entrena con fer2013 (train), se ajusta con val y se evalúa en fer2013 (test) y en kdef
(solo las fotos que se pudieron usar, ver src/preprocess.py). los resultados se guardan en results/baseline/:
    metrics.json                 métricas globales y por ángulo y por persona en kdef
    {fer_val,fer_test,kdef}.npz  probabilidades y etiquetas, que usan calibrate.py y evaluate.py
    confusion_*.png              matrices de confusión
"""
import json
from pathlib import Path

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from skimage.feature import hog
from sklearn.decomposition import PCA
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.datasets import CLASSES, load_dataset
from src.evaluate import global_metrics, metrics_by_group
from src.utils import ensure_dir, load_config, parse_args, set_seed


def hog_from_array(img: np.ndarray) -> np.ndarray:
    """
    calcula las características hog de una imagen que ya está cargada en memoria.

    parámetros:
        img: imagen en gris como array de numpy (48x48 en nuestro caso).

    devuelve:
        vector de numpy con las características hog de la imagen (900 valores para 48x48).
    """
    # celdas de 8x8 píxeles y bloques de 2x2 celdas, con 9 orientaciones de gradiente
    return hog(img, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))


def hog_features(path: str) -> np.ndarray:
    """
    lee una imagen del disco en escala de grises y calcula su hog.

    parámetros:
        path: ruta del fichero de la imagen.

    devuelve:
        vector de numpy con las características hog de la imagen.
    """
    return hog_from_array(cv2.imread(path, cv2.IMREAD_GRAYSCALE))


def extract_features(paths, cache: Path) -> np.ndarray:
    """
    calcula el hog de todas las imágenes de una lista. como leer decenas de miles de ficheros
    tarda bastante, el resultado se guarda en disco y la próxima vez se carga directamente.

    parámetros:
        paths: lista (o columna de pandas) con las rutas de las imágenes.
        cache: fichero .npy donde se guardan (o de donde se leen) las características.

    devuelve:
        array de numpy con una fila por imagen y una columna por característica hog.
    """
    if cache.exists():
        return np.load(cache)
    # el cálculo se reparte entre todos los núcleos del procesador para que vaya más rápido
    feats = np.array(Parallel(n_jobs=-1, batch_size=256)(delayed(hog_features)(p) for p in paths))
    ensure_dir(cache.parent)
    np.save(cache, feats)
    return feats


def build_classifier(cfg: dict, seed: int):
    """
    crea el clasificador del método base: estandarizar, reducir con pca y clasificar con svm.

    parámetros:
        cfg: apartado "baseline" de la configuración, con el número de componentes del pca
            (pca_components) y el parámetro C del svm.
        seed: semilla para que los resultados se puedan repetir.

    devuelve:
        pipeline de sklearn que todavía no está entrenado.
    """
    return make_pipeline(
        StandardScaler(),
        PCA(n_components=cfg["pca_components"], random_state=seed),
        # class_weight="balanced" da más peso a las clases con pocas imágenes
        # probability en verdadero hace que el svm también pueda dar probabilidades
        SVC(C=cfg["C"], kernel="rbf", class_weight="balanced", probability=True, random_state=seed),
    )


def save_confusion(labels, preds, title: str, path: Path):
    """
    dibuja la matriz de confusión (normalizada por filas) y la guarda como imagen.

    parámetros:
        labels: etiquetas reales (números del 0 al 6).
        preds: etiquetas que ha predicho el modelo.
        title: título que se pone encima de la matriz.
        path: ruta del .png donde se guarda.

    devuelve:
        nada, solo guarda el fichero.
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        labels, preds, labels=range(len(CLASSES)), display_labels=CLASSES,
        # normalize="true" hace que cada fila sume 1, así se ve el porcentaje de acierto de cada clase
        normalize="true", values_format=".2f", cmap="Blues", ax=ax, colorbar=False,
    )
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)  # se cierra la figura para no acumular imágenes en memoria


def main():
    """
    entrena el hog + svm con fer2013, lo evalúa en fer (val y test) y en kdef, y guarda
    las métricas, las probabilidades, las matrices de confusión y el modelo entrenado.

    parámetros:
        ninguno. la configuración se lee del argumento --config de la línea de comandos.

    devuelve:
        nada. los resultados se escriben en results/baseline/ y el modelo en checkpoints/.
    """
    args = parse_args("Método base")
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    out = ensure_dir(Path(cfg["output_dir"]) / "baseline")
    # la caché depende de qué imágenes entran en cada partición (con o sin duplicados quitados)
    cache = Path(cfg["data"]["processed_dir"]) / "features" / ("dedup" if cfg["data"]["deduplicate"] else "original")

    fer = load_dataset(
        "fer2013", cfg["data"]["raw_dir"], val_fraction=cfg["data"]["val_fraction"],
        seed=cfg["seed"], deduplicate=cfg["data"]["deduplicate"],
    )
    kdef = pd.read_csv(Path(cfg["data"]["processed_dir"]) / "kdef" / "index.csv")
    kdef = kdef[kdef["usable"]].reset_index(drop=True)  # solo las fotos donde se detectó la cara

    sets = {
        "fer_train": fer[fer["split"] == "train"].reset_index(drop=True),
        "fer_val": fer[fer["split"] == "val"].reset_index(drop=True),
        "fer_test": fer[fer["split"] == "test"].reset_index(drop=True),
        "kdef": kdef,
    }
    X = {name: extract_features(df["path"], cache / f"hog_{name}.npy") for name, df in sets.items()}

    clf = build_classifier(cfg["baseline"], cfg["seed"])
    clf.fit(X["fer_train"], sets["fer_train"]["label"])  # solo se entrena con fer train
    joblib.dump(clf, ensure_dir(cfg["checkpoint_dir"]) / "baseline_hog_svm.joblib")

    metrics = {}
    for name in ("fer_val", "fer_test", "kdef"):
        labels = sets[name]["label"].to_numpy()
        probs = clf.predict_proba(X[name])
        preds = probs.argmax(axis=1)  # la clase predicha es la que tiene más probabilidad
        np.savez(out / f"{name}.npz", probs=probs, labels=labels)
        metrics[name] = global_metrics(labels, preds)
        save_confusion(labels, preds, f"HOG + SVM · {name}", out / f"confusion_{name}.png")

        if name == "kdef":
            # en kdef se mide también por ángulo de la cabeza y por persona
            df = sets["kdef"].assign(pred=preds)
            metrics["kdef_by_angle"] = metrics_by_group(df, "angle").to_dict(orient="records")
            metrics["kdef_by_subject"] = metrics_by_group(df, "subject").to_dict(orient="records")
            df.to_csv(out / "kdef_predictions.csv", index=False)

    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    for name in ("fer_val", "fer_test", "kdef"):
        print(f"{name:9s} acc={metrics[name]['accuracy']:.3f}  macro-F1={metrics[name]['macro_f1']:.3f}")
    print(pd.DataFrame(metrics["kdef_by_angle"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
