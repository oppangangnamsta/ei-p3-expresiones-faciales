"""
funciones comunes que usan casi todos los scripts: leer la configuración, fijar la semilla,
crear carpetas y leer los argumentos de la línea de comandos.
"""
import argparse
import random
from pathlib import Path

import numpy as np
import yaml


def parse_args(description: str) -> argparse.Namespace:
    """
    lee los argumentos de la línea de comandos. de momento solo hay uno: --config.

    parámetros:
        description: texto que se muestra al ejecutar el script con --help.

    devuelve:
        objeto con los argumentos leídos (args.config es la ruta del yaml de configuración).
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="configs/default.yaml")
    return parser.parse_args()


def load_config(path: str) -> dict:
    """
    carga el fichero de configuración yaml.

    parámetros:
        path: ruta del fichero yaml (por ejemplo configs/default.yaml).

    devuelve:
        diccionario con toda la configuración.
    """
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    """
    fija la semilla de python, numpy y pytorch para que los resultados se puedan repetir.

    parámetros:
        seed: número de la semilla (en la config es 42).

    devuelve:
        nada.
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        # si pytorch no está instalado solo se fijan las otras dos semillas
        pass


def ensure_dir(path: str | Path) -> Path:
    """
    crea una carpeta (y las que falten por el camino) si todavía no existe.

    parámetros:
        path: ruta de la carpeta.

    devuelve:
        la ruta como objeto Path, para poder seguir usándola.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
