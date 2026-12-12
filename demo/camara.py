"""
webcam que siempre entrega el fotograma más reciente.

si el procesamiento va más lento que la cámara, el buffer de opencv se llena de fotogramas viejos y
la imagen llega con retraso. aquí un hilo lee la cámara sin parar y se descartan los fotogramas que
no da tiempo a procesar.
"""
import os
import threading
import time

import cv2


class Camara:
    """
    abre la webcam y lanza un hilo que va guardando siempre el último fotograma.

    parámetros del constructor:
        indice: número de la webcam (0 es la primera).
    """

    def __init__(self, indice: int = 0):
        # en windows se usa directshow (cap_dshow), que suele abrir la cámara más rápido
        self.cap = cv2.VideoCapture(indice, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(indice)
        self._frame, self._n, self._visto = None, 0, 0  # último fotograma, nº de fotogramas leídos y último entregado
        self._lock, self._parar = threading.Lock(), False  # el lock evita leer y escribir el fotograma a la vez
        if self.cap.isOpened():
            self._hilo = threading.Thread(target=self._bucle, daemon=True)
            self._hilo.start()

    def _bucle(self):
        """
        bucle del hilo: lee la cámara sin parar y se queda solo con el último fotograma.

        parámetros:
            ninguno.

        devuelve:
            nada. termina cuando se llama a release().
        """
        while not self._parar:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.02)
                continue
            with self._lock:
                self._frame, self._n = frame, self._n + 1

    def isOpened(self) -> bool:
        """
        indica si la webcam se ha podido abrir.

        parámetros:
            ninguno.

        devuelve:
            true si la cámara está abierta y false si no.
        """
        return self.cap.isOpened()

    def read(self):
        """
        espera a que haya un fotograma nuevo y lo devuelve (igual que cap.read de opencv).

        parámetros:
            ninguno.

        devuelve:
            tupla (true, fotograma) con un fotograma nuevo, o (false, None) si pasa 1 segundo
            sin recibir ninguno.
        """
        t0 = time.time()
        while time.time() - t0 < 1.0:
            with self._lock:
                if self._frame is not None and self._n != self._visto:
                    self._visto = self._n
                    return True, self._frame.copy()
            time.sleep(0.003)
        return False, None

    def release(self):
        """
        para el hilo y libera la webcam (así se apaga su luz).

        parámetros:
            ninguno.

        devuelve:
            nada.
        """
        self._parar = True
        if hasattr(self, "_hilo"):
            self._hilo.join(timeout=1.0)
        self.cap.release()
