import streamlit as st
import numpy as np
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
from keras.models import load_model

st.set_page_config(
    page_title="Clasificador de Dígitos MNIST",
    page_icon="🔢",
    layout="centered",
)

st.title("🔢 Clasificador de Dígitos Manuscritos (MNIST)")
st.write(
    "Sube una imagen de un dígito del **0 al 9** para predecirlo con el modelo "
    "entrenado (`modelMNIST.h5`) y ver la confianza para cada clase."
)


@st.cache_resource
def cargar_modelo():
    return load_model("modelMNIST.h5")


def preprocesar_imagen(imagen: Image.Image, invertir: bool = False) -> np.ndarray:
    # Convertir a escala de grises y redimensionar a 28x28 como en MNIST
    img_gray = imagen.convert("L")
    if invertir:
        img_gray = ImageOps.invert(img_gray)
    img_resized = img_gray.resize((28, 28), Image.Resampling.LANCZOS)

    # Normalizar igual que en el entrenamiento: [0, 255] -> [-0.5, 0.5]
    arr = np.asarray(img_resized, dtype="float32")
    arr = (arr / 255.0) - 0.5
    return arr.reshape(1, 784)


try:
    modelo = cargar_modelo()
except Exception as e:
    st.error(f"No se pudo cargar `modelMNIST.h5`: {e}")
    st.stop()

invertir_colores = st.checkbox(
    "Invertir colores (activar si el dígito es oscuro sobre fondo claro)",
    value=False,
)

archivo_subido = st.file_uploader(
    "Sube una imagen del dígito (PNG, JPG, JPEG)",
    type=["png", "jpg", "jpeg"],
)

if archivo_subido is not None:
    imagen_original = Image.open(archivo_subido)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Imagen subida")
        st.image(imagen_original, use_container_width=True)

    x_input = preprocesar_imagen(imagen_original, invertir=invertir_colores)

    with col2:
        st.subheader("Vista 28x28 (entrada)")
        # Devolver de [-0.5, 0.5] a [0.0, 1.0] solo para visualizar
        vista_28x28 = np.clip(x_input.reshape(28, 28) + 0.5, 0.0, 1.0)
        st.image(vista_28x28, clamp=True, use_container_width=True)

    # Predicción de probabilidades para cada dígito (0-9)
    probabilidades = modelo.predict(x_input, verbose=0)[0]
    digito_predicho = int(np.argmax(probabilidades))
    confianza_max = float(probabilidades[digito_predicho]) * 100

    st.divider()
    st.metric(
        label="Dígito predicho",
        value=f"{digito_predicho}",
        delta=f"{confianza_max:.2f}% de confianza",
    )

    # Gráfica de confianzas del 0 al 9
    clases = [str(i) for i in range(10)]
    porcentajes = probabilidades * 100

    fig, ax = plt.subplots(figsize=(8, 4))
    colores = ["#4C78A8" if i != digito_predicho else "#E45756" for i in range(10)]
    barras = ax.bar(clases, porcentajes, color=colores)

    ax.set_xlabel("Dígito")
    ax.set_ylabel("Confianza (%)")
    ax.set_title("Distribución de confianza por dígito")
    ax.set_ylim(0, 105)
    ax.set_xticks(range(10))
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for barra, pct in zip(barras, porcentajes):
        ax.text(
            barra.get_x() + barra.get_width() / 2,
            barra.get_height() + 1.5,
            f"{pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    st.pyplot(fig)