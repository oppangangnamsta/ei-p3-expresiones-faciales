"""
comparación de los modelos: tabla y figuras de resultados.

    python -m src.compare --config configs/default.yaml

lee results/<modelo>/metrics.json (lo escriben src.baseline y src.train) y guarda en results/:
comparison.csv, per_class_fer_test.csv y las figuras fig_*.png.
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.datasets import CLASSES
from src.utils import load_config, parse_args

MODELOS = {"baseline": "HOG + SVM", "cnn": "CNN", "mobilenet": "MobileNetV2", "resnet": "ResNet18"}
COLORES = {"baseline": "#8c8c8c", "cnn": "#0072B2", "mobilenet": "#E69F00", "resnet": "#009E73"}


def cargar(out: Path) -> dict:
    """
    lee el metrics.json de cada modelo que exista.

    parámetros:
        out: carpeta de resultados (results).

    devuelve:
        diccionario {clave del modelo: métricas}. los modelos sin metrics.json se omiten con un aviso.
    """
    datos = {}
    for clave in MODELOS:
        f = out / clave / "metrics.json"
        if f.exists():
            datos[clave] = json.load(open(f, encoding="utf-8"))
        else:
            print(f"AVISO: falta {f}, se omite {MODELOS[clave]}")
    return datos


def f1_por_angulo(m: dict) -> dict:
    """
    saca el macro-f1 de kdef de cada ángulo de las métricas de un modelo.

    parámetros:
        m: métricas de un modelo (el contenido de su metrics.json).

    devuelve:
        diccionario {ángulo en grados: macro-f1}.
    """
    return {int(r["angle"]): r["macro_f1"] for r in m["kdef_by_angle"]}


def tabla(datos: dict) -> pd.DataFrame:
    """
    crea la tabla resumen con una fila por modelo.

    parámetros:
        datos: métricas de cada modelo (resultado de cargar).

    devuelve:
        tabla con el acierto y el macro-f1 en fer y kdef, el macro-f1 de kdef por ángulo
        (0°, ±45° y ±90°) y los segundos por época.
    """
    filas = []
    for clave, m in datos.items():
        ang = f1_por_angulo(m)
        filas.append({
            "modelo": MODELOS[clave],
            "FER acierto": m["fer_test"]["accuracy"], "FER macro-F1": m["fer_test"]["macro_f1"],
            "KDEF acierto": m["kdef"]["accuracy"], "KDEF macro-F1": m["kdef"]["macro_f1"],
            # los ángulos negativo y positivo se promedian porque son simétricos
            "KDEF F1 a 0°": ang.get(0), "KDEF F1 a ±45°": np.nanmean([ang.get(-45, np.nan), ang.get(45, np.nan)]),
            "KDEF F1 a ±90°": np.nanmean([ang.get(-90, np.nan), ang.get(90, np.nan)]),
            "segundos/época": m.get("seconds_per_epoch"),
        })
    return pd.DataFrame(filas)


def barras_fer(datos: dict, ruta: Path):
    """
    dibuja el acierto y el macro-f1 de cada modelo en fer2013 test (gráfica de barras).

    parámetros:
        datos: métricas de cada modelo.
        ruta: fichero .png donde se guarda la figura.

    devuelve:
        nada, solo guarda la figura.
    """
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x, ancho = np.arange(len(datos)), 0.38
    for i, (nombre, clave_m) in enumerate((("Acierto", "accuracy"), ("Macro-F1", "macro_f1"))):
        vals = [m["fer_test"][clave_m] for m in datos.values()]
        barras = ax.bar(x + (i - 0.5) * ancho, vals, ancho, label=nombre, alpha=1 if i == 0 else 0.55,
                        color=[COLORES[c] for c in datos])
        ax.bar_label(barras, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(x, [MODELOS[c] for c in datos])
    ax.set_ylim(0, 0.8)
    ax.set_title("FER2013 (test): fotos de internet", loc="left", fontsize=11)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#555", alpha=a) for a in (1, 0.55)],
              labels=["Acierto (barra oscura)", "Macro-F1 (barra clara)"], frameon=False, fontsize=8, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(ruta, dpi=200); plt.close(fig)


def lineas_angulo(datos: dict, ruta: Path):
    """
    dibuja el macro-f1 de cada modelo en kdef según el ángulo de la cabeza.

    parámetros:
        datos: métricas de cada modelo.
        ruta: fichero .png donde se guarda la figura.

    devuelve:
        nada, solo guarda la figura.
    """
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for clave, m in datos.items():
        ang = f1_por_angulo(m)
        xs = sorted(ang)
        ax.plot(xs, [ang[a] for a in xs], marker="o", color=COLORES[clave], label=MODELOS[clave], lw=2)
    ax.axhline(1 / len(CLASSES), color="#bbb", ls="--", lw=1)  # línea del azar: 1 entre 7 clases
    ax.text(90, 1 / len(CLASSES) + 0.01, "azar (~0,14)", ha="right", fontsize=8, color="#888")
    ax.set_xticks([-90, -45, 0, 45, 90], ["−90°\n(perfil)", "−45°", "0°\n(frente)", "45°", "90°\n(perfil)"])
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("macro-F1")
    ax.set_title("KDEF: según el ángulo de la cabeza", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(ruta, dpi=200); plt.close(fig)


def f1_clases(datos: dict, ruta: Path) -> pd.DataFrame:
    """
    dibuja el f1 de cada expresión en fer2013 test para cada modelo.

    parámetros:
        datos: métricas de cada modelo.
        ruta: fichero .png donde se guarda la figura.

    devuelve:
        tabla con el f1 de cada clase (filas) y cada modelo (columnas).
    """
    df = pd.DataFrame({MODELOS[c]: [m["fer_test"]["report"][k]["f1-score"] for k in CLASSES] for c, m in datos.items()},
                      index=CLASSES)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x, ancho = np.arange(len(CLASSES)), 0.8 / len(datos)
    for i, c in enumerate(datos):
        ax.bar(x + (i - (len(datos) - 1) / 2) * ancho, df[MODELOS[c]], ancho, label=MODELOS[c], color=COLORES[c])
    ax.set_xticks(x, CLASSES)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1 de cada emoción")
    ax.set_title("FER2013 (test): qué emociones se reconocen mejor", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, ncol=len(datos))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(ruta, dpi=200); plt.close(fig)
    return df


def caja_personas(datos: dict, ruta: Path):
    """
    dibuja un diagrama de cajas con el macro-f1 de cada persona de kdef, para ver cuánto
    varía el resultado entre personas.

    parámetros:
        datos: métricas de cada modelo.
        ruta: fichero .png donde se guarda la figura.

    devuelve:
        nada, solo guarda la figura.
    """
    fig, ax = plt.subplots(figsize=(7, 3.8))
    vals = [[r["macro_f1"] for r in m["kdef_by_subject"]] for m in datos.values()]
    cajas = ax.boxplot(vals, patch_artist=True, medianprops={"color": "black"}, widths=0.5)
    for caja, c in zip(cajas["boxes"], datos):
        caja.set_facecolor(COLORES[c]); caja.set_alpha(0.7)
    ax.set_xticks(range(1, len(datos) + 1), [MODELOS[c] for c in datos])
    ax.set_ylabel("macro-F1 de cada persona")
    ax.set_title(f"KDEF: variación entre las {len(vals[0])} personas", loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(ruta, dpi=200); plt.close(fig)


def main():
    """
    carga los resultados de los modelos, guarda la tabla comparativa y dibuja las figuras.

    parámetros:
        ninguno (usa --config de la línea de comandos).

    devuelve:
        nada. escribe comparison.csv, per_class_fer_test.csv y 4 figuras en results/.
    """
    args = parse_args("Comparación de modelos")
    cfg = load_config(args.config)
    out = Path(cfg["output_dir"])
    datos = cargar(out)
    if not datos:
        raise SystemExit("No hay resultados en results/; entrena antes los modelos")

    t = tabla(datos)
    t.to_csv(out / "comparison.csv", index=False)
    print(t.round(3).to_string(index=False))
    f1_clases(datos, out / "fig_f1_por_clase.png").round(3).to_csv(out / "per_class_fer_test.csv")
    barras_fer(datos, out / "fig_fer.png")
    lineas_angulo(datos, out / "fig_kdef_angulo.png")
    caja_personas(datos, out / "fig_kdef_personas.png")
    print(f"\nGuardado en {out}: comparison.csv, per_class_fer_test.csv y 4 figuras fig_*.png")


if __name__ == "__main__":
    main()
