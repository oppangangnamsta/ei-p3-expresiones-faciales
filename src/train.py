"""
entrenamiento y evaluación de un modelo: cnn, mobilenet o resnet (los nombres de `models:` en la config).

    python -m src.train --config configs/default.yaml --model cnn

entrena con fer2013 (train), se queda con la mejor época según el macro-f1 de validación y evalúa
en fer2013 (test) y en kdef (fotos usables). guarda:
    checkpoints/<modelo>.pt                        pesos de la mejor época (no se sube al repositorio)
    results/<modelo>/metrics.json                  mismo formato que results/baseline/metrics.json
    results/<modelo>/{fer_val,fer_test,kdef}.npz   logits, probabilidades y etiquetas
    results/<modelo>/confusion_*.png, kdef_predictions.csv, history.csv
el test y kdef solo se miran una vez, al final, con el modelo ya elegido.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.special import softmax
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from src.baseline import save_confusion
from src.datasets import CLASSES, load_dataset
from src.evaluate import global_metrics, metrics_by_group
from src.models import build_model, normalize, to_tensor, to_unit
from src.utils import ensure_dir, load_config, set_seed


def read_images(paths, size: int) -> np.ndarray:
    """
    lee las imágenes en gris y las deja de tamaño size x size (si ya lo tienen no se tocan).

    parámetros:
        paths: rutas de las imágenes.
        size: lado final en píxeles.

    devuelve:
        array de numpy uint8 con forma [n, size, size].
    """
    out = []
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"No se pudo leer la imagen {p}; ¿están los datos en data/raw (ver data/README.md)?")
        if img.shape != (size, size):
            img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        out.append(img)
    return np.stack(out)


class FaceDataset(Dataset):
    """
    dataset de pytorch con las imágenes ya cargadas en memoria. en train se aplican aumentos
    suaves (giro, desplazamiento, brillo y contraste).

    parámetros del constructor:
        images: array uint8 con forma [n, alto, ancho].
        labels: etiquetas de cada imagen.
        augment: si es true se aplican los aumentos (solo en train).
    """

    def __init__(self, images: np.ndarray, labels: np.ndarray, augment: bool):
        self.x = to_unit(images)  # valores entre 0 y 1, porque los aumentos se aplican antes de normalizar
        self.y = torch.as_tensor(np.array(labels), dtype=torch.long)
        self.aug = v2.Compose([
            v2.RandomHorizontalFlip(),
            v2.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.9, 1.1)),
            v2.ColorJitter(brightness=0.3, contrast=0.3),
        ]) if augment else None

    def __len__(self):
        """devuelve el número de imágenes del dataset."""
        return len(self.y)

    def __getitem__(self, i):
        """
        devuelve la imagen número i (con aumentos si toca) ya normalizada y su etiqueta.

        parámetros:
            i: posición de la imagen.

        devuelve:
            tupla (imagen normalizada entre -1 y 1, etiqueta).
        """
        x = self.x[i]
        if self.aug is not None:
            x = self.aug(x)
        return normalize(x), self.y[i]


@torch.no_grad()
def predict_logits(model, images: np.ndarray, device: str, batch_size: int = 256) -> np.ndarray:
    """
    calcula los logits del modelo para un conjunto de imágenes, por lotes para no llenar la memoria.

    parámetros:
        model: modelo de pytorch ya entrenado.
        images: array uint8 con forma [n, alto, ancho].
        device: "cuda" o "cpu".
        batch_size: número de imágenes que se procesan a la vez.

    devuelve:
        array de numpy con forma [n, número de clases] con un logit por clase.
    """
    model.eval()
    out = []
    for i in range(0, len(images), batch_size):
        out.append(model(to_tensor(images[i:i + batch_size]).to(device)).cpu().numpy())
    return np.concatenate(out)


def main():
    """
    entrena (o solo evalúa con --eval-only) el modelo indicado en --model y guarda los resultados.

    parámetros:
        ninguno. se leen de la línea de comandos: --config, --model, --epochs (opcional, para
        pruebas rápidas), --no-pretrained (no descargar pesos preentrenados) y --eval-only (no
        entrena, evalúa el modelo ya guardado en checkpoints/).

    devuelve:
        nada. los resultados se guardan en results/<modelo>/ y los pesos en checkpoints/.
    """
    parser = argparse.ArgumentParser(description="Entrenamiento y evaluación de un modelo")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model", required=True, help="nombre dentro de `models:` en la config")
    parser.add_argument("--epochs", type=int, help="sustituye a train.epochs (para pruebas rápidas)")
    parser.add_argument("--no-pretrained", action="store_true", help="no descargar pesos preentrenados")
    parser.add_argument("--eval-only", action="store_true",
                        help="no entrena: evalúa el modelo ya guardado en checkpoints/ (p. ej. tras cambiar el recorte de KDEF)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    mcfg, tcfg = cfg["models"][args.model], cfg["train"]
    size = cfg["data"]["image_size"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    epochs = args.epochs or tcfg["epochs"]
    print(f"Modelo: {args.model} ({mcfg['arch']}) · imagen {size}x{size} · dispositivo: {device}")

    # datos: fer2013 en train, val y test, y kdef si ya se ha preprocesado
    fer = load_dataset(
        "fer2013", cfg["data"]["raw_dir"], val_fraction=cfg["data"]["val_fraction"],
        seed=cfg["seed"], deduplicate=cfg["data"]["deduplicate"],
    )
    sets = {name: fer[fer["split"] == name].reset_index(drop=True) for name in ("train", "val", "test")}
    X = {name: read_images(df["path"], size) for name, df in sets.items()}
    y = {name: df["label"].to_numpy() for name, df in sets.items()}

    kdef_index = Path(cfg["data"]["processed_dir"]) / "kdef" / "index.csv"
    kdef = None
    if kdef_index.exists():
        kdef = pd.read_csv(kdef_index)
        kdef = kdef[kdef["usable"]].reset_index(drop=True)
        X["kdef"], y["kdef"] = read_images(kdef["path"], size), kdef["label"].to_numpy()
    else:
        print(f"AVISO: no existe {kdef_index}; se evalúa solo en FER2013 (ejecuta antes src.preprocess)")

    train_loader = DataLoader(FaceDataset(X["train"], y["train"], augment=True),
                              batch_size=tcfg["batch_size"], shuffle=True)

    # modelo, función de pérdida (con pesos por clase si se piden) y optimizador
    model = build_model(mcfg["arch"], len(CLASSES), pretrained=mcfg["pretrained"] and not args.no_pretrained and not args.eval_only).to(device)
    weights = None
    modo = tcfg["class_weighting"]  # false: sin pesos, "sqrt": pesos suaves, true: pesos completos
    if modo:
        counts = np.bincount(y["train"], minlength=len(CLASSES))
        w = counts.sum() / (len(CLASSES) * counts)
        if modo == "sqrt":
            w = np.sqrt(w)  # la clase más rara (disgust) pesa unas 3 veces más en vez de unas 10
        weights = torch.tensor(w, dtype=torch.float32, device=device)
        print("Pesos por clase:", dict(zip(CLASSES, np.round(w, 2).tolist())))
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=mcfg["lr"], weight_decay=tcfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    out = ensure_dir(Path(cfg["output_dir"]) / args.model)
    ckpt = ensure_dir(cfg["checkpoint_dir"]) / f"{args.model}.pt"

    # entrenamiento: se guarda la época con mejor macro-f1 en validación
    history, best_f1, bad_epochs = [], -1.0, 0
    if args.eval_only:
        if not ckpt.exists():
            raise FileNotFoundError(f"No existe {ckpt}; entrena primero el modelo sin --eval-only")
        hist_file = out / "history.csv"  # se conserva el historial del entrenamiento original
        history = pd.read_csv(hist_file).to_dict(orient="records") if hist_file.exists() else []
        print(f"Solo evaluación: se usa {ckpt}")
    for epoch in range(1, (0 if args.eval_only else epochs) + 1):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(yb)
        scheduler.step()

        # al acabar cada época se mide en validación (nunca en test)
        val_pred = predict_logits(model, X["val"], device).argmax(axis=1)
        val_acc = float((val_pred == y["val"]).mean())
        val_f1 = float(f1_score(y["val"], val_pred, average="macro"))
        secs = time.time() - t0
        history.append({"epoch": epoch, "train_loss": total_loss / len(y["train"]),
                        "val_acc": val_acc, "val_macro_f1": val_f1, "seconds": secs})
        print(f"Época {epoch:2d}/{epochs}  pérdida {history[-1]['train_loss']:.3f}  "
              f"val acc {val_acc:.3f}  val macro-F1 {val_f1:.3f}  ({secs:.0f} s)")

        # early stopping: se guarda el modelo si mejora y se para si pasan `patience` épocas sin mejorar
        if val_f1 > best_f1:
            best_f1, bad_epochs = val_f1, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad_epochs += 1
            if bad_epochs >= tcfg["patience"]:
                print(f"Sin mejora en {tcfg['patience']} épocas: se para el entrenamiento.")
                break
    if not args.eval_only:
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)

    # evaluación final con el mejor modelo (el de la mejor época en validación)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    metrics = {"model": args.model, "arch": mcfg["arch"], "image_size": size,
               "epochs_run": len(history), "seconds_per_epoch": float(np.mean([h["seconds"] for h in history])) if history else None}
    for name in ("val", "test", "kdef"):
        if name not in X:
            continue
        key = "fer_" + name if name != "kdef" else "kdef"
        logits = predict_logits(model, X[name], device)
        probs, preds = softmax(logits, axis=1), logits.argmax(axis=1)
        np.savez(out / f"{key}.npz", logits=logits, probs=probs, labels=y[name])
        metrics[key] = global_metrics(y[name], preds)
        save_confusion(y[name], preds, f"{args.model} · {key}", out / f"confusion_{key}.png")
        if name == "kdef":
            # en kdef se mide también por ángulo de la cabeza y por persona
            df = kdef.assign(pred=preds)
            metrics["kdef_by_angle"] = metrics_by_group(df, "angle").to_dict(orient="records")
            metrics["kdef_by_subject"] = metrics_by_group(df, "subject").to_dict(orient="records")
            df.to_csv(out / "kdef_predictions.csv", index=False)

    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    for key in ("fer_val", "fer_test", "kdef"):
        if key in metrics:
            print(f"{key:9s} acc={metrics[key]['accuracy']:.3f}  macro-F1={metrics[key]['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
