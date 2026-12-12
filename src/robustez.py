"""
estudio de robustez: cuánto baja el macro-f1 cuando la cara tiene oclusión, poca luz,
desenfoque o baja resolución.

    python -m src.robustez --config configs/default.yaml

usa los modelos ya entrenados (checkpoints/, incluido el hog + svm). no se entrena ni se ajusta
nada, es solo evaluación. se mide en fer2013 test y en kdef de frente (ángulo 0°) y se guarda
results/robustez.csv y results/fig_robustez.png.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from src.baseline import hog_from_array
from src.datasets import load_dataset
from src.evaluate import PERTURBATIONS, perturb
from src.models import build_model
from src.train import predict_logits, read_images
from src.utils import load_config, parse_args, set_seed

NOMBRES = {"baseline": "HOG + SVM", "cnn": "CNN", "mobilenet": "MobileNetV2", "resnet": "ResNet18"}
PERT_ES = {"original": "sin perturbar", "occlusion_eyes": "ojos tapados", "occlusion_mouth": "boca tapada",
           "low_light": "poca luz", "blur": "desenfoque", "low_resolution": "baja resolución"}


def main():
    """
    aplica cada perturbación a las imágenes de test, mide el macro-f1 de cada modelo y guarda
    la tabla y la figura.

    parámetros:
        ninguno (usa --config de la línea de comandos).

    devuelve:
        nada. escribe results/robustez.csv y results/fig_robustez.png.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args = parse_args("Robustez frente a perturbaciones")
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    size, out = cfg["data"]["image_size"], Path(cfg["output_dir"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # conjuntos de evaluación: fer2013 test y kdef de frente
    fer = load_dataset("fer2013", cfg["data"]["raw_dir"], val_fraction=cfg["data"]["val_fraction"],
                       seed=cfg["seed"], deduplicate=cfg["data"]["deduplicate"])
    fer = fer[fer["split"] == "test"].reset_index(drop=True)
    conjuntos = {"FER2013 test": (read_images(fer["path"], size), fer["label"].to_numpy())}
    idx = Path(cfg["data"]["processed_dir"]) / "kdef" / "index.csv"
    if idx.exists():
        kdef = pd.read_csv(idx)
        kdef = kdef[kdef["usable"] & (kdef["angle"] == 0)].reset_index(drop=True)
        conjuntos["KDEF frontal"] = (read_images(kdef["path"], size), kdef["label"].to_numpy())
    else:
        print(f"AVISO: no existe {idx}; solo se evalúa FER2013")

    filas = []
    for clave, nombre in NOMBRES.items():
        ckpt = Path(cfg["checkpoint_dir"]) / ("baseline_hog_svm.joblib" if clave == "baseline" else f"{clave}.pt")
        if not ckpt.exists():
            print(f"AVISO: falta {ckpt}, se omite {nombre}")
            continue
        # predecir(X) devuelve las clases predichas para un array de imágenes
        if clave == "baseline":
            clf = joblib.load(ckpt)
            predecir = lambda X: clf.predict(np.stack([hog_from_array(im) for im in X]))
        else:
            model = build_model(cfg["models"][clave]["arch"], 7, pretrained=False).to(device)
            model.load_state_dict(torch.load(ckpt, map_location=device))
            predecir = lambda X: predict_logits(model, X, device).argmax(axis=1)
        for cname, (X, y) in conjuntos.items():
            for kind in ["original"] + PERTURBATIONS:
                rng = np.random.default_rng(cfg["seed"])  # misma semilla para que todos los modelos vean el mismo ruido
                Xp = X if kind == "original" else np.stack([perturb(im, kind, rng) for im in X])
                pred = predecir(Xp)
                filas.append({"modelo": nombre, "conjunto": cname, "perturbacion": PERT_ES[kind],
                              "accuracy": round(float((pred == y).mean()), 3),
                              "macro_f1": round(float(f1_score(y, pred, average="macro")), 3)})
        print(f"{nombre} listo")

    tabla = pd.DataFrame(filas)
    tabla.to_csv(out / "robustez.csv", index=False)
    orden = [PERT_ES[k] for k in ["original"] + PERTURBATIONS]
    for cname in conjuntos:
        piv = tabla[tabla["conjunto"] == cname].pivot(index="perturbacion", columns="modelo", values="macro_f1")
        print(f"\nmacro-F1 · {cname}\n{piv.reindex(orden).to_string()}")

    # figura con una gráfica de barras por conjunto
    fig, axes = plt.subplots(1, len(conjuntos), figsize=(5.2 * len(conjuntos), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, cname in zip(axes, conjuntos):
        piv = tabla[tabla["conjunto"] == cname].pivot(index="perturbacion", columns="modelo", values="macro_f1")
        piv = piv.reindex(orden)[[n for n in NOMBRES.values() if n in piv.columns]]
        piv.plot.bar(ax=ax, width=0.8, color=["#999999", "#0072B2", "#E69F00", "#009E73"][:piv.shape[1]])
        ax.set_title(cname, loc="left", fontsize=10)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=30)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("macro-F1")
    fig.tight_layout(); fig.savefig(out / "fig_robustez.png", dpi=200); plt.close(fig)
    print(f"\nGuardado en {out}/robustez.csv y {out}/fig_robustez.png")


if __name__ == "__main__":
    main()
