"""
prototipo del espejo inteligente (streamlit + webcam).

todo se procesa en local y no se guarda ninguna imagen.
se ejecuta desde la raíz del repositorio con: streamlit run demo/app.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # para poder importar src y demo

import cv2
import pandas as pd
import streamlit as st

from demo.adaptation import PREGUNTAS, AdaptationPolicy
from demo.camara import Camara
from demo.overlay import Halo, banda_texto, envolver
from demo.pipeline import Reconocedor
from src.datasets import CLASSES
from src.utils import load_config

# nombres de las expresiones en español para mostrarlos en pantalla
ES = {"angry": "enfado", "disgust": "asco", "fear": "miedo", "happy": "alegría",
      "neutral": "neutra", "sad": "tristeza", "surprise": "sorpresa"}

st.set_page_config(page_title="Espejo inteligente", layout="centered")
st.title("Espejo inteligente")
cfg = load_config("configs/default.yaml")
dc = cfg["demo"]  # parámetros de la demo (umbral, tiempos, modelo...)


@st.cache_resource(show_spinner="Cargando modelos...")
def cargar():
    """
    carga el reconocedor (yolo y el modelo de expresiones). con cache_resource solo se hace
    una vez aunque streamlit vuelva a ejecutar el script.

    parámetros:
        ninguno.

    devuelve:
        el objeto Reconocedor ya listo.
    """
    return Reconocedor(cfg)


try:
    rec = cargar()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

# barra lateral: privacidad y control del usuario
st.sidebar.header("Privacidad y control")
enabled = st.sidebar.toggle("Activar adaptación por expresión facial", value=False)  # apagado por defecto
show_debug = st.sidebar.checkbox("Mostrar probabilidades (modo demo)")
st.sidebar.caption(
    "El sistema reconoce expresiones observables, no emociones. "
    "Las imágenes se procesan en este dispositivo y no se guardan."
)
st.sidebar.caption(f"Modelo: {dc['model']} · temperatura {rec.temperature:.2f} · {rec.device}")

# streamlit vuelve a ejecutar todo el script cada vez que se toca un control, así que lo que tiene
# que sobrevivir entre ejecuciones se guarda en session_state
ss = st.session_state
if "policy" not in ss:
    ss.policy = AdaptationPolicy(
        CLASSES, threshold=dc["threshold"], ambient_seconds=dc["ambient_seconds"],
        suggest_seconds=dc["suggest_seconds"], ambient_release_seconds=dc["ambient_release_seconds"],
        min_agreement=dc["min_agreement"])
    ss.silenciadas, ss.pausa_hasta, ss.pendiente = set(), 0.0, None  # preguntas silenciadas, fin de la pausa y pregunta abierta
    ss.cap, ss.suave, ss.foto = None, None, None  # webcam abierta, probabilidades suavizadas y fotograma congelado
    ss.halo, ss.ambiente_prev, ss.ultimo_cambio = Halo(), None, 0.0
policy = ss.policy
policy.enabled = enabled
if not enabled:
    ss.pendiente = None


def abrir_camara():
    """
    abre la webcam una sola vez y la mantiene entre ejecuciones del script. si se reabriera en
    cada ejecución, la anterior todavía podría estar ocupada y no daría imagen.

    parámetros:
        ninguno.

    devuelve:
        el objeto Camara abierto.
    """
    if ss.cap is None or not ss.cap.isOpened():
        ss.cap = Camara(dc["camera"])
    return ss.cap


def cerrar_camara():
    """
    libera la webcam si estaba abierta.

    parámetros:
        ninguno.

    devuelve:
        nada.
    """
    if ss.cap is not None:
        ss.cap.release()
        ss.cap = None


def leer_fotograma(cap):
    """
    lee un fotograma de la cámara y, si todavía no hay imagen, lo reintenta durante un momento.

    parámetros:
        cap: objeto Camara.

    devuelve:
        tupla (ok, fotograma). ok es false si no se ha conseguido imagen.
    """
    ok, frame = cap.read()
    fallos = 0
    while not ok and fallos < 20:
        time.sleep(0.05)
        ok, frame = cap.read()
        fallos += 1
    return ok, frame


def mostrar_foto(foto):
    """
    muestra el análisis de un solo fotograma congelado, sin promediar y sin guardar nada en disco.

    parámetros:
        foto: diccionario con "imagen" (fotograma en rgb) y "res" (resultado del reconocedor, o None
            si no se detectó cara).

    devuelve:
        nada, dibuja los elementos en la página.
    """
    st.image(foto["imagen"])
    res = foto["res"]
    if res is None:
        st.info("No se detectó ninguna cara en este fotograma.")
        return
    probs = res["probs"]
    top = int(probs.argmax())
    if probs[top] >= dc["threshold"]:
        st.success(f"**{ES[CLASSES[top]]}** ({probs[top]:.0%})")
    else:
        st.info(f"Sin confianza suficiente (lo más probable: {ES[CLASSES[top]]}, {probs[top]:.0%})")
    c1, c2 = st.columns([1, 2])
    c1.image(cv2.resize(res["crop"], (192, 192), interpolation=cv2.INTER_NEAREST),
             caption="Lo que ve el modelo (48×48 en gris)", clamp=True)
    c2.bar_chart(pd.DataFrame({"probabilidad": probs}, index=[ES[c] for c in CLASSES]))
    st.caption("Un solo fotograma, sin promediar. No se guarda en el disco.")


def dibujar_botones(zona):
    """
    dibuja los botones de la pregunta pendiente debajo del vídeo.

    parámetros:
        zona: hueco de la página (st.empty) donde se dibujan los botones.

    devuelve:
        la acción del botón pulsado ("si", "no", "nunca" o "ayuda"), o None si no se ha pulsado ninguno.
    """
    botones = PREGUNTAS[ss.pendiente["clase"]]["botones"]
    with zona.container():
        for col, (i, (texto, accion)) in zip(st.columns(len(botones)), enumerate(botones)):
            if col.button(texto, key=f"resp_{ss.pendiente['desde']}_{i}"):  # la clave es única por pregunta
                return accion
    return None


# cámara
run = st.toggle("Cámara encendida", key="camara")
if not enabled:
    st.caption("La adaptación está desactivada: solo se muestra lo detectado, no se cambia nada.")
quiere_foto = run and ss.foto is None and st.button("Analizar un fotograma")
marco, estado, depurar, zona = st.empty(), st.empty(), st.empty(), st.empty()  # huecos que se van actualizando

# pregunta pendiente: siempre se pregunta, nunca se aplica nada solo
if ss.pendiente:
    accion = dibujar_botones(zona)
    if accion:
        clase = ss.pendiente["clase"]
        if accion in ("si", "ayuda"):
            st.toast(f"Hecho (en este prototipo la acción es simulada): {PREGUNTAS[clase]['accion']}")
        elif accion == "nunca":
            ss.silenciadas.add(clase)
        ss.pausa_hasta = time.time() + dc["pause_seconds"]  # tras responder no se vuelve a preguntar durante un rato
        ss.pendiente = None
        policy.history.clear()
        zona.empty()

if not run:
    ss.foto = None
    cerrar_camara()  # con el interruptor apagado la webcam queda libre (se apaga su luz)
elif ss.foto is not None:
    # modo fotograma congelado
    cerrar_camara()
    mostrar_foto(ss.foto)
    if st.button("Volver a la cámara en directo"):
        ss.foto = None
        st.rerun()
elif quiere_foto:
    # se ha pulsado "analizar un fotograma": se hace una captura, se analiza y se congela
    cap = abrir_camara()
    for _ in range(4):  # los primeros fotogramas de una cámara recién abierta suelen salir oscuros
        ok, frame = leer_fotograma(cap)
    if not ok:
        st.error("La webcam no devuelve imagen. Apaga y vuelve a encender «Cámara encendida».")
        cerrar_camara()
        st.stop()
    frame = cv2.flip(frame, 1)
    res = rec.procesar(frame)
    if res is not None:
        x1, y1, x2, y2 = (int(v) for v in res["box"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 200, 80), 2)
    ss.foto = {"imagen": cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), "res": res}
    cerrar_camara()
    st.rerun()
else:
    # modo cámara en directo
    cap = abrir_camara()
    if not cap.isOpened():
        st.error("No se pudo abrir la webcam. Comprueba que no la usa otra aplicación (demo.camera en la config).")
        cerrar_camara()
        st.stop()
    n, t_ini = 0, time.time()  # número de fotogramas y momento de inicio, para calcular los fps
    fps_texto = st.sidebar.empty()  # un solo elemento que se actualiza (si no, se acumularían en la barra)
    while True:  # termina solo cuando streamlit vuelve a ejecutar el script (al tocar cualquier control)
        ok, frame = leer_fotograma(cap)
        if not ok:
            st.error("La webcam no devuelve imagen. Apaga y vuelve a encender «Cámara encendida».")
            cerrar_camara()
            break
        frame = cv2.flip(frame, 1)  # efecto espejo
        res = rec.procesar(frame)
        probs = None if res is None else res["probs"]
        ahora = time.time()

        if res is not None:
            x1, y1, x2, y2 = (int(v) for v in res["box"])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 200, 80), 2)

        # decisión de adaptación (solo hace algo si el usuario la ha activado)
        decision = policy.update(probs, ahora)
        if ss.pendiente:
            if ahora - ss.pendiente["desde"] > dc["question_timeout_seconds"]:
                ss.pausa_hasta = ahora + dc["pause_seconds"]  # ignorar la pregunta cuenta como un "no"
                ss.pendiente = None
                zona.empty()
            elif decision.actual is not None and decision.actual != ss.pendiente["clase"]:
                ss.pendiente = None  # la expresión ha cambiado, así que la pregunta ya no viene a cuento
                zona.empty()
        if decision.ambiente != ss.ambiente_prev:
            if decision.ambiente not in (None, "surprise"):
                ss.ultimo_cambio = ahora  # instante del último cambio de la interfaz
            ss.ambiente_prev = decision.ambiente
        ss.halo.actualizar(decision.ambiente, ahora)
        frame = ss.halo.dibujar(frame, ahora)
        if ss.pendiente:
            frame = banda_texto(frame, envolver(PREGUNTAS[ss.pendiente["clase"]]["texto"], frame.shape[1] - 24))
        marco.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")

        # lo que se muestra debajo va suavizado con una media móvil para que no salte tanto
        if probs is None:
            ss.suave = None
            estado.info("No se ve ninguna cara.")
        else:
            ss.suave = probs if ss.suave is None else 0.7 * ss.suave + 0.3 * probs
            top = int(ss.suave.argmax())
            if n % 5 == 0:  # si la interfaz se actualiza en cada fotograma va a tirones
                if ss.suave[top] >= dc["threshold"]:
                    estado.success(f"**{ES[CLASSES[top]]}** ({ss.suave[top]:.0%})")
                else:
                    estado.info(f"Sin confianza suficiente (lo más probable: {ES[CLASSES[top]]}, {ss.suave[top]:.0%})")
            if show_debug and n % 8 == 0:
                depurar.bar_chart(pd.DataFrame({"probabilidad": ss.suave}, index=[ES[c] for c in CLASSES]))
        n += 1
        if show_debug and n % 15 == 0:
            fps_texto.caption(f"{n / (time.time() - t_ini):.1f} fotogramas/s")

        # ¿toca preguntar? solo si no hay otra pregunta abierta, ni pausa, ni está silenciada
        clase = decision.pregunta
        if (clase and not ss.pendiente and ahora >= ss.pausa_hasta and clase not in ss.silenciadas
                and (not PREGUNTAS[clase].get("requiere_cambio_reciente")
                     or ahora - ss.ultimo_cambio <= dc["recent_change_seconds"])):
            ss.pendiente = {"clase": clase, "desde": ahora}
            dibujar_botones(zona)  # los botones salen debajo del vídeo sin parar la cámara
