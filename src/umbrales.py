"""
tabla de umbrales: qué pasa con la cobertura y con los errores al exigir más o menos confianza.

    python -m src.umbrales --config configs/default.yaml

usa los logits guardados en results/<modelo>/ y la temperatura de calibration.json (antes hay
que ejecutar src.calibrate). no entrena ni ajusta nada. escribe results/umbrales.csv.

  cobertura: % de predicciones que el sistema acepta (confianza calibrada >= umbral)
  error aceptado: % de fallos entre las predicciones que acepta
  se abstiene: 100 % menos la cobertura (en esos casos la interfaz no haría nada o preguntaría)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.calibrate import apply_temperature
from src.utils import load_config, parse_args

NOMBRES = {"baseline": "HOG + SVM", "cnn": "CNN", "mobilenet": "MobileNetV2", "resnet": "ResNet18"}
UMBRALES = (0.5, 0.7, 0.9)


def main():
    """
    calcula, para cada modelo, conjunto y umbral, la cobertura y el error de lo que se acepta.

    parámetros:
        ninguno (usa --config de la línea de comandos).

    devuelve:
        nada. escribe results/umbrales.csv y enseña las tablas por pantalla.
    """
    args = parse_args("Tabla de umbrales")
    cfg = load_config(args.config)
    out = Path(cfg["output_dir"])
    filas = []
    for clave, nombre in NOMBRES.items():
        d = out / clave
        cal = d / "calibration.json"
        if clave == "baseline":
            t = None  # el SVM no tiene logits: se usan sus probabilidades propias, sin temperatura
        elif not cal.exists():
            print(f"AVISO: falta {cal} (ejecuta src.calibrate); se omite {nombre}")
            continue
        else:
            t = json.load(open(cal, encoding="utf-8"))["temperature"]
        # conjuntos que se evalúan: fer test, kdef con todos los ángulos y kdef solo de frente
        conjuntos = {}
        for fichero, etiqueta in (("fer_test", "FER2013 test"), ("kdef", "KDEF todos los ángulos")):
            z = np.load(d / f"{fichero}.npz")
            conjuntos[etiqueta] = (z["probs"] if t is None else apply_temperature(z["logits"], t), z["labels"])
        pred_csv = d / "kdef_predictions.csv"
        if pred_csv.exists():
            ang = pd.read_csv(pred_csv)["angle"].to_numpy()
            p, y = conjuntos["KDEF todos los ángulos"]
            conjuntos["KDEF frontal (0°)"] = (p[ang == 0], y[ang == 0])
        for etiqueta, (probs, y) in conjuntos.items():
            conf, pred = probs.max(axis=1), probs.argmax(axis=1)
            for u in UMBRALES:
                aceptadas = conf >= u  # predicciones cuya confianza llega al umbral
                n = int(aceptadas.sum())
                filas.append({
                    "modelo": nombre, "conjunto": etiqueta, "umbral": u,
                    "cobertura %": round(100 * n / len(y), 1),
                    "se abstiene %": round(100 * (1 - n / len(y)), 1),
                    "error aceptado %": round(100 * float((pred[aceptadas] != y[aceptadas]).mean()), 1) if n else float("nan"),
                    "error sin umbral %": round(100 * float((pred != y).mean()), 1),
                })
    if not filas:
        raise SystemExit("No hay resultados; entrena y calibra antes los modelos")
    tabla = pd.DataFrame(filas)
    tabla.to_csv(out / "umbrales.csv", index=False)
    for etiqueta, g in tabla.groupby("conjunto", sort=False):
        print(f"\n{etiqueta}")
        print(g.drop(columns="conjunto").to_string(index=False))
    print(f"\nGuardado en {out}/umbrales.csv")


if __name__ == "__main__":
    main()
