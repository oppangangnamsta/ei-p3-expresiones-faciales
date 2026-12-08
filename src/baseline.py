"""Método base: HOG + SVM (RBF) sobre caras de 48x48 en gris.

Se entrena con FER2013 (train), se ajusta con val y se evalúa en FER2013 (test) y en KDEF
(fotos utilizables, ver src/preprocess.py). Guarda en results/baseline/:
    metrics.json                 métricas globales y por ángulo/persona en KDEF
    {fer_val,fer_test,kdef}.npz  probabilidades y etiquetas, para calibrate.py y evaluate.py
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


def hog_features(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return hog(img, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))


def extract_features(paths, cache: Path) -> np.ndarray:
    """HOG de cada imagen (900 dims para 48x48), cacheado en disco porque leer 36k ficheros es lento."""
    if cache.exists():
        return np.load(cache)
    feats = np.array(Parallel(n_jobs=-1, batch_size=256)(delayed(hog_features)(p) for p in paths))
    ensure_dir(cache.parent)
    np.save(cache, feats)
    return feats


def build_classifier(cfg: dict, seed: int):
    return make_pipeline(
        StandardScaler(),
        PCA(n_components=cfg["pca_components"], random_state=seed),
        SVC(C=cfg["C"], kernel="rbf", class_weight="balanced", probability=True, random_state=seed),
    )


def save_confusion(labels, preds, title: str, path: Path):
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        labels, preds, labels=range(len(CLASSES)), display_labels=CLASSES,
        normalize="true", values_format=".2f", cmap="Blues", ax=ax, colorbar=False,
    )
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args("Método base")
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    out = ensure_dir(Path(cfg["output_dir"]) / "baseline")
    # La caché depende de qué imágenes entran en cada partición
    cache = Path(cfg["data"]["processed_dir"]) / "features" / ("dedup" if cfg["data"]["deduplicate"] else "original")

    fer = load_dataset(
        "fer2013", cfg["data"]["raw_dir"], val_fraction=cfg["data"]["val_fraction"],
        seed=cfg["seed"], deduplicate=cfg["data"]["deduplicate"],
    )
    kdef = pd.read_csv(Path(cfg["data"]["processed_dir"]) / "kdef" / "index.csv")
    kdef = kdef[kdef["usable"]].reset_index(drop=True)

    sets = {
        "fer_train": fer[fer["split"] == "train"].reset_index(drop=True),
        "fer_val": fer[fer["split"] == "val"].reset_index(drop=True),
        "fer_test": fer[fer["split"] == "test"].reset_index(drop=True),
        "kdef": kdef,
    }
    X = {name: extract_features(df["path"], cache / f"hog_{name}.npy") for name, df in sets.items()}

    clf = build_classifier(cfg["baseline"], cfg["seed"])
    clf.fit(X["fer_train"], sets["fer_train"]["label"])
    joblib.dump(clf, ensure_dir(cfg["checkpoint_dir"]) / "baseline_hog_svm.joblib")

    metrics = {}
    for name in ("fer_val", "fer_test", "kdef"):
        labels = sets[name]["label"].to_numpy()
        probs = clf.predict_proba(X[name])
        preds = probs.argmax(axis=1)
        np.savez(out / f"{name}.npz", probs=probs, labels=labels)
        metrics[name] = global_metrics(labels, preds)
        save_confusion(labels, preds, f"HOG + SVM · {name}", out / f"confusion_{name}.png")

        if name == "kdef":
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
