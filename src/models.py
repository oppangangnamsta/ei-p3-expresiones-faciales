"""
modelos de clasificación de expresiones y preparación de la imagen de entrada.

todos los modelos reciben una cara en gris de image_size x image_size (48x48 por defecto) y
devuelven una puntuación (logit) por clase. la función to_tensor es la única que prepara los
píxeles para los modelos: la usan el entrenamiento, la evaluación y la demo. si se cambia aquí
hay que volver a entrenar los modelos.
"""
import numpy as np
import torch
import torch.nn as nn


def to_unit(images: np.ndarray) -> torch.Tensor:
    """
    pasa las imágenes de números enteros (0-255) a decimales entre 0 y 1.

    parámetros:
        images: array de numpy uint8 con forma [n, alto, ancho].

    devuelve:
        tensor float con forma [n, 1, alto, ancho] y valores entre 0 y 1.
    """
    return torch.from_numpy(np.ascontiguousarray(images)).float().div(255).unsqueeze(1)


def normalize(x: torch.Tensor) -> torch.Tensor:
    """
    pasa los valores de 0..1 a -1..1.

    parámetros:
        x: tensor con valores entre 0 y 1.

    devuelve:
        tensor con los mismos datos pero con valores entre -1 y 1.
    """
    return (x - 0.5) / 0.5


def to_tensor(images: np.ndarray) -> torch.Tensor:
    """
    prepara las imágenes para meterlas en un modelo (primero 0..1 y luego -1..1).

    parámetros:
        images: array de numpy uint8 con forma [n, alto, ancho].

    devuelve:
        tensor float con forma [n, 1, alto, ancho] y valores entre -1 y 1.
    """
    return normalize(to_unit(images))


def _bloque(entrada: int, salida: int) -> nn.Sequential:
    """
    bloque de la cnn: dos convoluciones seguidas y un maxpool que reduce la imagen a la mitad.

    parámetros:
        entrada: número de canales que entran al bloque.
        salida: número de canales que salen del bloque.

    devuelve:
        el bloque como nn.Sequential.
    """
    return nn.Sequential(
        nn.Conv2d(entrada, salida, 3, padding=1), nn.BatchNorm2d(salida), nn.ReLU(),
        nn.Conv2d(salida, salida, 3, padding=1), nn.BatchNorm2d(salida), nn.ReLU(),
        nn.MaxPool2d(2),
    )


class CNNBase(nn.Module):
    """
    cnn pequeña que se entrena desde cero: 3 bloques de 2 convoluciones y 2 capas finales
    que deciden la clase.

    parámetros del constructor:
        num_classes: número de clases que tiene que predecir (7 en nuestro caso).
    """

    def __init__(self, num_classes: int):
        super().__init__()
        # parte convolucional: saca las características de la imagen (bordes, formas, ojos, boca...)
        self.rasgos = nn.Sequential(
            _bloque(1, 32), _bloque(32, 64), _bloque(64, 128),
            nn.AdaptiveAvgPool2d(6),  # deja el mapa de características en 6x6 sea cual sea el tamaño de entrada
        )
        # parte final: a partir de las características decide la clase (dropout para evitar sobreajuste)
        self.decision = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 128), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        """
        pasa un lote de imágenes por la red.

        parámetros:
            x: tensor con forma [n, 1, alto, ancho].

        devuelve:
            tensor con forma [n, num_classes] con un logit por clase.
        """
        return self.decision(self.rasgos(x))


def build_model(arch: str, num_classes: int, pretrained: bool = False) -> nn.Module:
    """
    crea el modelo que se pide en la configuración.

    parámetros:
        arch: "cnn" para nuestra cnn, o el nombre de un modelo de timm (mobilenetv2_100, resnet18...).
        num_classes: número de clases de salida.
        pretrained: si es true, los modelos de timm empiezan con los pesos preentrenados.

    devuelve:
        el modelo (nn.Module) sin entrenar o preentrenado según pretrained.
    """
    if arch == "cnn":
        return CNNBase(num_classes)
    import timm

    # in_chans=1 adapta la primera capa a imágenes en gris (suma los pesos de los 3 canales de color)
    return timm.create_model(arch, pretrained=pretrained, num_classes=num_classes, in_chans=1)
