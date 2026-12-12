"""
dibujo sobre la imagen de la cámara: halo de color, animaciones y banda de texto.

son cambios visuales suaves y reversibles (el nivel "ambiente" de demo/adaptation.py).
"""
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# color (rgb) e intensidad del halo de cada expresión
COLORES = {"happy": (255, 190, 60), "angry": (70, 130, 235), "sad": (110, 150, 205), "surprise": (255, 255, 255)}
INTENSIDAD = {"happy": 0.6, "angry": 0.55, "sad": 0.4, "surprise": 0.7}
DURACION = {"surprise": 1.2}  # segundos que dura el destello aunque la expresión siga

_fuentes = {}  # fuentes ya cargadas, para no cargarlas en cada fotograma


def fuente(tam: int):
    """
    carga una fuente de pillow del tamaño pedido (admite acentos). prueba varias fuentes y,
    si no encuentra ninguna, usa la que trae pillow por defecto.

    parámetros:
        tam: tamaño de la fuente en píxeles.

    devuelve:
        objeto ImageFont listo para dibujar texto.
    """
    if tam not in _fuentes:
        for nombre in ("arial.ttf", "DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
            try:
                _fuentes[tam] = ImageFont.truetype(nombre, tam)
                break
            except OSError:
                continue
        else:
            try:
                _fuentes[tam] = ImageFont.load_default(tam)
            except TypeError:
                # en versiones antiguas de pillow load_default no admite tamaño
                _fuentes[tam] = ImageFont.load_default()
    return _fuentes[tam]


def envolver(texto: str, ancho: int, tam: int = 20) -> list:
    """
    parte un texto en líneas para que cada una quepa en el ancho indicado.

    parámetros:
        texto: texto que se quiere mostrar.
        ancho: ancho máximo de cada línea en píxeles.
        tam: tamaño de la fuente.

    devuelve:
        lista de líneas de texto.
    """
    medidor = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    lineas, actual = [], ""
    for palabra in texto.split():
        prueba = f"{actual} {palabra}".strip()
        if medidor.textlength(prueba, font=fuente(tam)) <= ancho:
            actual = prueba
        else:
            lineas.append(actual)
            actual = palabra
    return lineas + [actual]


def banda_texto(frame: np.ndarray, lineas: list, tam: int = 20) -> np.ndarray:
    """
    dibuja una banda oscura semitransparente en la parte de abajo de la imagen con el texto
    (se usa pillow para que salgan bien los acentos).

    parámetros:
        frame: fotograma en formato bgr de opencv. se modifica directamente.
        lineas: lista de líneas de texto.
        tam: tamaño de la fuente.

    devuelve:
        el mismo fotograma con la banda dibujada.
    """
    h, w = frame.shape[:2]
    alto = 14 + int(tam * 1.3) * len(lineas)
    y0 = h - alto
    frame[y0:h] = (frame[y0:h] * 0.35).astype(np.uint8)  # se oscurece la zona de la banda
    img = Image.fromarray(cv2.cvtColor(frame[y0:h], cv2.COLOR_BGR2RGB))
    dibujo = ImageDraw.Draw(img)
    for i, linea in enumerate(lineas):
        dibujo.text((12, 7 + int(tam * 1.3) * i), linea, font=fuente(tam), fill=(255, 255, 255))
    frame[y0:h] = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    return frame


class Halo:
    """
    halo de color en el borde de la imagen con transiciones suaves y un efecto distinto
    según la expresión (círculo de respiración, destellos...).
    """

    def __init__(self):
        self.color = np.zeros(3, dtype=np.float32)  # color bgr actual, que se acerca poco a poco al objetivo
        self.intensidad = 0.0
        self.clase, self.t_ini = None, 0.0  # expresión actual y momento en que empezó
        self._mascaras = {}  # máscaras del borde ya calculadas, una por tamaño de imagen
        rng = np.random.default_rng(0)
        self._destellos = rng.random((28, 3))  # posición a lo largo del borde, profundidad y fase de cada destello

    def actualizar(self, clase, ahora: float):
        """
        actualiza el color y la intensidad del halo para acercarlos a los de la expresión actual.

        parámetros:
            clase: expresión que activa el ambiente, o None si no hay ninguna.
            ahora: instante actual en segundos (time.time()).

        devuelve:
            nada.
        """
        if clase != self.clase:
            self.clase, self.t_ini = clase, ahora
        objetivo = 0.0
        if clase in COLORES and (clase not in DURACION or ahora - self.t_ini < DURACION[clase]):
            objetivo = INTENSIDAD[clase]
            self.color += (np.array(COLORES[clase][::-1], dtype=np.float32) - self.color) * 0.2  # [::-1] pasa de rgb a bgr
        self.intensidad += (objetivo - self.intensidad) * 0.12  # sube y baja poco a poco
        if self.intensidad < 0.01:
            self.intensidad = 0.0

    def _mascara(self, h: int, w: int):
        """
        calcula (y guarda) una máscara que vale 1 en el borde de la imagen y baja a 0 hacia el centro.

        parámetros:
            h: alto de la imagen.
            w: ancho de la imagen.

        devuelve:
            array con forma [h, w, 1] con valores entre 0 y 1.
        """
        if (h, w) not in self._mascaras:
            y, x = np.arange(h)[:, None], np.arange(w)[None, :]
            dist = np.minimum(np.minimum(x, w - 1 - x), np.minimum(y, h - 1 - y)).astype(np.float32)  # distancia al borde más cercano
            self._mascaras[(h, w)] = (np.clip(1 - dist / (0.16 * min(h, w)), 0, 1) ** 2)[..., None]
        return self._mascaras[(h, w)]

    def dibujar(self, frame: np.ndarray, ahora: float) -> np.ndarray:
        """
        dibuja el halo sobre el fotograma, con una pequeña pulsación y la animación de la expresión.

        parámetros:
            frame: fotograma en formato bgr.
            ahora: instante actual en segundos.

        devuelve:
            el fotograma con el halo dibujado (sin cambios si el halo no está activo).
        """
        if self.intensidad <= 0:
            return frame
        h, w = frame.shape[:2]
        pulso = 0.85 + 0.15 * math.sin(2 * math.pi * ahora / 3.0)  # el halo late suavemente cada 3 segundos
        a = self._mascara(h, w) * self.intensidad * pulso
        frame = (frame * (1 - a) + self.color * a).astype(np.uint8)
        if self.intensidad > 0.25:
            if self.clase == "angry":
                self._respiracion(frame, ahora)
            elif self.clase == "happy":
                self._destellos_dorados(frame, ahora)
        return frame

    def _respiracion(self, frame, ahora, ciclo=8.0):
        """
        dibuja un círculo que crece (inspira) y se encoge (espira) para acompañar la respiración
        guiada.

        parámetros:
            frame: fotograma en bgr, se modifica directamente.
            ahora: instante actual en segundos.
            ciclo: segundos que dura una respiración completa.

        devuelve:
            nada.
        """
        h, w = frame.shape[:2]
        fase = (ahora % ciclo) / ciclo  # de 0 a 1 dentro de cada ciclo
        radio = int(26 + 26 * (0.5 - 0.5 * math.cos(2 * math.pi * fase)))
        centro = (w - 75, 75)
        capa = frame.copy()
        cv2.circle(capa, centro, radio, (255, 255, 255), -1, cv2.LINE_AA)
        frame[:] = cv2.addWeighted(capa, 0.25, frame, 0.75, 0)  # círculo relleno semitransparente
        cv2.circle(frame, centro, radio, (255, 255, 255), 2, cv2.LINE_AA)
        texto = "Inspira" if fase < 0.5 else "Expira"
        cv2.putText(frame, texto, (centro[0] - 32, centro[1] + 72), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)

    def _destellos_dorados(self, frame, ahora):
        """
        dibuja puntitos que brillan y se apagan cerca del borde de la imagen.

        parámetros:
            frame: fotograma en bgr, se modifica directamente.
            ahora: instante actual en segundos.

        devuelve:
            nada.
        """
        h, w = frame.shape[:2]
        for pos, prof, fase in self._destellos:
            brillo = max(0.0, math.sin(2 * math.pi * (ahora / 1.6 + fase)))
            if brillo < 0.2:
                continue  # el destello está apagado en este momento
            borde = int(prof * 0.1 * min(h, w))
            lado = int(pos * 4)  # lado del borde (0 arriba, 1 derecha, 2 abajo, 3 izquierda)
            t = (pos * 4) % 1  # posición dentro de ese lado
            x, y = [(int(t * w), borde), (w - 1 - borde, int(t * h)), (int(t * w), h - 1 - borde), (borde, int(t * h))][lado % 4]
            cv2.circle(frame, (x, y), 1 + int(4 * brillo), (200, 240, 255), -1, cv2.LINE_AA)
