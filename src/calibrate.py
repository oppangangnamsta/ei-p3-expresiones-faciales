"""
calibración de las probabilidades con temperature scaling y medidas de fiabilidad (ece,
diagrama de fiabilidad y riesgo-cobertura).

la temperatura se ajusta solo con validación de fer2013 y después se aplica igual a test y a kdef.
el hog + svm no guarda logits (solo probabilidades), así que a ese modelo no se le aplica temperatura.

    python -m src.calibrate --config configs/default.yaml

guarda en results/: calibration.csv, fig_fiabilidad.png, fig_riesgo_cobertura.png, y en
results/<modelo>/ el calibration.json con la temperatura de cada modelo.
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

from src.utils import load_config, parse_args


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """
    busca la temperatura que minimiza la pérdida (nll) en validación (guo et al. 2017).

    parámetros:
        val_logits: logits del modelo sobre validación, forma [n, clases].
        val_labels: etiquetas reales de validación.

    devuelve:
        la temperatura t (un número positivo). con t > 1 el modelo se vuelve menos seguro de sí mismo.
    """

    def nll(t):
        # pérdida (negative log likelihood) que se quiere minimizar al variar t
        return -log_softmax(val_logits / t, axis=1)[np.arange(len(val_labels)), val_labels].mean()

    return minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded").x


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """
    calcula el ece: la diferencia media entre la confianza del modelo y su acierto real.
    cuanto más bajo, más fiables son las probabilidades.

    parámetros:
        probs: probabilidades del modelo, forma [n, clases].
        labels: etiquetas reales.
        n_bins: número de tramos de confianza en los que se divide el intervalo de 0 a 1.

    devuelve:
        el ece como número entre 0 y 1.
    """
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            # cada tramo pesa según la fracción de imágenes que tiene
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return ece


def risk_coverage(probs: np.ndarray, labels: np.ndarray):
    """
    calcula el error frente a la cobertura si el modelo se abstiene en las predicciones
    en las que está menos seguro.

    parámetros:
        probs: probabilidades del modelo, forma [n, clases].
        labels: etiquetas reales.

    devuelve:
        tupla (cobertura, riesgo): fracción de imágenes en las que el modelo responde y error
        cometido entre las que responde, ambos como arrays.
    """
    order = np.argsort(-probs.max(axis=1))  # de más a menos confianza
    errors = (probs.argmax(axis=1) != labels)[order]
    coverage = np.arange(1, len(labels) + 1) / len(labels)
    risk = np.cumsum(errors) / np.arange(1, len(labels) + 1)
    return coverage, risk


def apply_temperature(logits: np.ndarray, t: float) -> np.ndarray:
    """
    convierte logits en probabilidades dividiéndolos antes por la temperatura.

    parámetros:
        logits: logits del modelo, forma [n, clases].
        t: temperatura (1 = sin calibrar).

    devuelve:
        probabilidades calibradas, forma [n, clases].
    """
    return softmax(logits / t, axis=1)


def reliability_bins(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15):
    """
    calcula, para cada tramo de confianza, la confianza media y el acierto real
    (son los puntos del diagrama de fiabilidad).

    parámetros:
        probs: probabilidades del modelo.
        labels: etiquetas reales.
        n_bins: número de tramos.

    devuelve:
        tupla (xs, ys): listas con la confianza media y el acierto real de cada tramo.
    """
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    bins = np.linspace(0, 1, n_bins + 1)
    xs, ys = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.sum() >= 10:  # los tramos con muy pocas muestras no se dibujan porque no son fiables
            xs.append(conf[mask].mean())
            ys.append(correct[mask].mean())
    return xs, ys


MODELOS = {"baseline": "HOG + SVM", "cnn": "CNN", "mobilenet": "MobileNetV2", "resnet": "ResNet18"}
COLORES = {"baseline": "#999999", "cnn": "#0072B2", "mobilenet": "#E69F00", "resnet": "#009E73"}


def main():
    """
    calibra todos los modelos que tengan resultados en results/, calcula el ece antes y después
    y guarda la tabla, el diagrama de fiabilidad y la curva de riesgo-cobertura.

    parámetros:
        ninguno (usa --config de la línea de comandos).

    devuelve:
        nada. escribe los ficheros en results/ (ver el principio del fichero).
    """
    import json
    from pathlib import Path

    import matplotlib
    import pandas as pd

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args = parse_args("Calibración")
    cfg = load_config(args.config)
    out = Path(cfg["output_dir"])
    n_bins = cfg["calibration"]["n_bins"]

    filas, curvas = [], {}
    for clave, nombre in MODELOS.items():
        d = out / clave
        if not (d / "fer_val.npz").exists():
            print(f"AVISO: faltan resultados de {nombre}, se omite")
            continue
        val = np.load(d / "fer_val.npz")
        if clave == "baseline":  # el svm solo guarda probabilidades (no logits): no se le aplica temperatura
            t = None
        else:
            t = float(fit_temperature(val["logits"], val["labels"]))  # la temperatura se ajusta solo con validación
        resultado = {"temperature": t}
        for conjunto in ("fer_val", "fer_test", "kdef"):
            z = np.load(d / f"{conjunto}.npz")
            if t is None:
                antes = despues = z["probs"]
            else:
                antes, despues = softmax(z["logits"], axis=1), apply_temperature(z["logits"], t)
            ece0 = expected_calibration_error(antes, z["labels"], n_bins)
            ece1 = expected_calibration_error(despues, z["labels"], n_bins)
            resultado[conjunto] = {"ece_before": ece0, "ece_after": ece1}
            filas.append({"modelo": nombre, "conjunto": conjunto, "T": "-" if t is None else round(t, 3),
                          "ECE antes": round(ece0, 4), "ECE después": round(ece1, 4)})
            curvas[(clave, conjunto)] = (antes, despues, z["labels"])
        with open(d / "calibration.json", "w", encoding="utf-8") as f:
            json.dump(resultado, f, indent=2)
    if not filas:
        raise SystemExit("No hay logits en results/; entrena antes los modelos")
    tabla = pd.DataFrame(filas)
    tabla.to_csv(out / "calibration.csv", index=False)
    print(tabla.to_string(index=False))
    print("(HOG + SVM: sin temperatura, su ECE es el de sus probabilidades propias; ECE: más bajo = las confianzas del modelo se parecen más a su acierto real; fer_val se usó para ajustar T)")

    # diagrama de fiabilidad en fer test (antes y después de calibrar)
    modelos = [c for c in MODELOS if (c, "fer_test") in curvas]
    fig, axes = plt.subplots(1, len(modelos), figsize=(3.4 * len(modelos), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, c in zip(axes, modelos):
        antes, despues, y = curvas[(c, "fer_test")]
        ax.plot([0, 1], [0, 1], color="#bbb", ls="--", lw=1)  # la diagonal es la calibración perfecta
        for probs, etiqueta, estilo in ((antes, "antes", dict(color="#888", marker="o")),
                                       (despues, "después", dict(color=COLORES[c], marker="o"))):
            xs, ys = reliability_bins(probs, y, n_bins)
            ax.plot(xs, ys, label=etiqueta, lw=2, ms=4, **estilo)
        ax.set_title(MODELOS[c], loc="left", fontsize=10)
        ax.set_xlabel("confianza del modelo")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("acierto real")
    fig.tight_layout(); fig.savefig(out / "fig_fiabilidad.png", dpi=200); plt.close(fig)

    # riesgo-cobertura: error que se comete si el modelo se abstiene cuando duda
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True)
    for ax, (conjunto, titulo) in zip(axes, (("fer_test", "FER2013 (test)"), ("kdef", "KDEF"))):
        for c in modelos:
            _, despues, y = curvas[(c, conjunto)]
            cov, risk = risk_coverage(despues, y)
            ax.plot(cov, risk, color=COLORES[c], label=MODELOS[c], lw=2)
        ax.set_title(titulo, loc="left", fontsize=10)
        ax.set_xlabel("cobertura (fracción de fotos en las que se responde)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("error en lo que responde")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(out / "fig_riesgo_cobertura.png", dpi=200); plt.close(fig)
    print(f"Guardado en {out}: calibration.csv, fig_fiabilidad.png, fig_riesgo_cobertura.png y results/<modelo>/calibration.json")


if __name__ == "__main__":
    main()
