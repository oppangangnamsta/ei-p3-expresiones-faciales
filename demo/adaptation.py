"""
lógica de adaptación prudente del espejo.

hay dos niveles, según lo molesto que sería equivocarse:
  1. ambiente: cambios suaves y reversibles (el color de un halo, una animación). se activan solos
     cuando una expresión se mantiene `ambient_seconds` segundos.
  2. pregunta: se ofrece algo (música, respiración...) y siempre se pregunta antes. hace falta que
     la expresión se mantenga `suggest_seconds` segundos.
solo funciona si el usuario lo activa (por defecto está desactivado). los textos describen la
expresión observada, no la emoción de la persona, y siempre se pueden ignorar, rechazar o desactivar.
"""
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

# expresiones que cambian el ambiente (las demás, incluida la neutra, dejan la interfaz como está)
AMBIENTE = ("happy", "angry", "sad", "surprise")

SI, NO, NUNCA = ("Sí", "si"), ("No, gracias", "no"), ("No volver a sugerir", "nunca")

"""
preguntas opcionales de cada expresión. cada botón es (texto del botón, acción). las acciones "si"
y "ayuda" ejecutan lo que dice "accion", que en este prototipo está simulado.
"""
PREGUNTAS = {
    "angry": {"texto": "Se observa el ceño fruncido. ¿Quieres un minuto de respiración guiada?",
              "botones": [SI, NO, NUNCA], "accion": "Respiración guiada de un minuto"},
    "sad": {"texto": "Se observa una expresión seria desde hace un rato. ¿Ponemos tu lista de música relajante?",
            "botones": [SI, NO, NUNCA], "accion": "Lista de música relajante"},
    "surprise": {"texto": "Parece que algo te ha sorprendido. ¿Deshacemos el último cambio de la pantalla?",
                 "botones": [SI, NO, NUNCA], "accion": "Último cambio deshecho",
                 "requiere_cambio_reciente": True},  # solo tiene sentido justo después de un cambio
    "fear": {"texto": "Se observa una expresión de miedo. ¿Todo bien?",
             "botones": [("Estoy bien", "no"), ("Necesito ayuda", "ayuda"), ("No volver a preguntar", "nunca")],
             "accion": "Se avisaría a tu contacto de confianza (nunca se avisa sin que tú lo elijas)"},
    "disgust": {"texto": "Se observa una expresión de desagrado. ¿Cambiamos el contenido que se muestra?",
                "botones": [SI, NO, NUNCA], "accion": "Contenido cambiado"},
}


@dataclass
class Decision:
    """
    resultado de la política en un fotograma.

    atributos:
        ambiente: expresión que activa el ambiente ahora mismo (o None).
        pregunta: expresión por la que toca preguntar (o None).
        actual: expresión que se mantiene ahora mismo en la ventana corta, sea cual sea (o None).
    """

    ambiente: str | None = None
    pregunta: str | None = None
    actual: str | None = None


@dataclass
class AdaptationPolicy:
    """
    decide cuándo se cambia el ambiente y cuándo se hace una pregunta, mirando las probabilidades
    de los últimos fotogramas (no solo el último, para no reaccionar a un gesto suelto).

    atributos (parámetros del constructor):
        classes: lista con los nombres de las clases, en el mismo orden que las probabilidades.
        threshold: confianza calibrada media mínima para aceptar una expresión.
        ambient_seconds: segundos que debe mantenerse una expresión para cambiar el ambiente.
        suggest_seconds: segundos que debe mantenerse para hacer una pregunta.
        ambient_release_seconds: segundos sin una expresión clara antes de quitar el ambiente.
        min_agreement: fracción de fotogramas que deben coincidir (y con cara visible).
        enabled: si está en false no hace nada (el usuario tiene que activarlo).
    """

    classes: list
    threshold: float = 0.5
    ambient_seconds: float = 1.0
    suggest_seconds: float = 3.0
    ambient_release_seconds: float = 2.0
    min_agreement: float = 0.7
    enabled: bool = False

    def __post_init__(self):
        self.history = deque()  # lista de (instante, probabilidades o None si no hay cara)
        self.ambient = None
        self._last_ok = 0.0  # último instante en que hubo una expresión clara

    def _sostenida(self, seconds: float, now: float):
        """
        mira si una misma expresión se ha mantenido durante un tiempo con confianza suficiente.

        parámetros:
            seconds: tiempo que tiene que mantenerse la expresión.
            now: instante actual en segundos.

        devuelve:
            el nombre de la expresión que se ha mantenido, o None si no hay ninguna.
        """
        ventana = [(t, p) for t, p in self.history if now - t <= seconds]
        if not ventana or now - self.history[0][0] < 0.9 * seconds:
            return None  # todavía no hay tanto historial
        frames = [p for _, p in ventana if p is not None]
        if len(frames) < self.min_agreement * len(ventana):
            return None  # hay poca información (muchos fotogramas sin cara): mejor abstenerse
        mean = np.mean(frames, axis=0)
        top = int(mean.argmax())
        acuerdo = np.mean([p.argmax() == top for p in frames])  # fracción de fotogramas que coinciden con la clase ganadora
        if mean[top] < self.threshold or acuerdo < self.min_agreement:
            return None
        return self.classes[top]

    def update(self, probs: np.ndarray | None, now: float | None = None) -> Decision:
        """
        añade las probabilidades de un fotograma y decide qué hay que hacer.

        parámetros:
            probs: probabilidades de las 7 clases, o None si en este fotograma no hay cara.
            now: instante del fotograma en segundos. si no se indica se usa time.time().

        devuelve:
            una Decision con el ambiente activo, la pregunta pendiente y la expresión actual.
        """
        now = time.time() if now is None else now
        if not self.enabled:
            self.history.clear()
            self.ambient = None
            return Decision()
        self.history.append((now, probs))
        # se borra del historial lo que ya es más antiguo que la ventana más larga que se usa
        while self.history and now - self.history[0][0] > max(self.ambient_seconds, self.suggest_seconds) + 1.0:
            self.history.popleft()

        candidata = self._sostenida(self.ambient_seconds, now)
        if candidata is not None:
            self._last_ok = now
            self.ambient = candidata if candidata in AMBIENTE else None
        elif now - self._last_ok > self.ambient_release_seconds:
            self.ambient = None  # el ambiente se quita solo si pasa un rato sin expresión clara

        pregunta = self._sostenida(self.suggest_seconds, now)
        return Decision(self.ambient, pregunta if pregunta in PREGUNTAS else None, candidata)
