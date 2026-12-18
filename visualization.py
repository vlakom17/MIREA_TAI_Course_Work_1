import streamlit as st
import plotly.graph_objects as go
from PIL import Image, ImageOps
from preprocessing import pad_to_square
from model import THRESHOLDS, ENSEMBLE_WEIGHTS

MODEL_NAMES = {
    "convnext": "ConvNeXt-Tiny",
    "msk": "MSK-SigLIP",
    "ensemble": "Ансамбль"
}

def show_probabilities(result):
    model_name = result.get("model", "convnext")
    threshold = result.get(
        "threshold", THRESHOLDS[model_name]
    )

    classes = ["Эрозия", "Нет эрозии"]

    probabilities = [
        result["abnormal"] * 100,
        result["normal"] * 100
    ]

    fig = go.Figure(go.Bar(
        x=probabilities,
        y=classes,
        orientation="h",
        marker_color=["#E76F51", "#2A9D8F"],
        text=[f"{p:.1f}%" for p in probabilities],
        textposition="auto"
    ))

    fig.update_layout(
        title=f"Оценки классов — {MODEL_NAMES[model_name]}",
        xaxis_title="Оценка модели (%)",
        xaxis_range=[0, 100],
        height=280,
        margin=dict(l=10, r=10, t=50, b=30),
        showlegend=False
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        f"Изображение относится к классу «Эрозия», "
        f"если оценка этого класса не ниже {threshold * 100:.1f}%. "
        "Оценки модели не являются клинически "
        "подтверждёнными вероятностями."
    )

    if model_name == "ensemble":
        st.markdown("#### Результаты отдельных моделей")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "ConvNeXt-Tiny",
                f"{result['components']['convnext'] * 100:.2f}%"
            )
            st.caption(
                f"Вес в ансамбле: "
                f"{ENSEMBLE_WEIGHTS['convnext'] * 100:.0f}%"
            )

        with col2:
            st.metric(
                "MSK-SigLIP",
                f"{result['components']['msk'] * 100:.2f}%"
            )
            st.caption(
                f"Вес в ансамбле: "
                f"{ENSEMBLE_WEIGHTS['msk'] * 100:.0f}%"
            )

        st.info(
            "Итоговая оценка ансамбля рассчитывается "
            "как взвешенная сумма оценок класса «Эрозия» "
            "двух моделей."
        )

def prepare_preview(image, model_name):
    image = image.convert("L")
    if model_name == "msk":
        image = image.transpose(Image.Transpose.TRANSPOSE)

    return pad_to_square(image).resize(
        (224, 224),
        Image.Resampling.BILINEAR
    ).convert("RGB")


def make_preview(img):
    preview = ImageOps.contain(
        img.convert("RGB"), (320, 300)
    )

    canvas = Image.new("RGB", (320, 300), "#152331")
    x = (320 - preview.width) // 2
    y = (300 - preview.height) // 2
    canvas.paste(preview, (x, y))
    return canvas

def show_preview(image, title, caption):
    with st.container(border=True):

        st.markdown(f"#### {title}")
        st.image(
            make_preview(image),
            width="stretch"
        )

        st.caption(caption)


def show_image_comparison(image, model_name="convnext"):
    if model_name == "ensemble":
        col1, col2, col3 = st.columns(3, gap="medium")

        with col1:
            show_preview(
                image,
                "Исходное изображение",
                f"Размер: {image.width} × {image.height} пикселей"
            )

        with col2:
            show_preview(
                prepare_preview(image, "convnext"),
                "ConvNeXt-Tiny",
                "224 × 224 | Без транспонирования"
            )

        with col3:
            show_preview(
                prepare_preview(image, "msk"),
                "MSK-SigLIP",
                "224 × 224 | С транспонированием"
            )

        st.info(
            "Для ансамбля используются два отдельных "
            "пайплайна предобработки. ConvNeXt-Tiny "
            "использует нормализацию ImageNet, а MSK-SigLIP — "
            "собственные параметры нормализации и "
            "транспонирование изображения."
        )
        
    else:
        col1, col2 = st.columns(2, gap="medium")

        with col1:
            show_preview(
                image,
                "Исходное изображение",
                f"Размер: {image.width} × {image.height} пикселей"
            )

        with col2:
            show_preview(
                prepare_preview(image, model_name),
                "После подготовки",
                "Размер: 224 × 224 пикселя"
            )

        if model_name == "convnext":
            st.info(
                "Изображение преобразуется в оттенки серого, "
                "дополняется до квадрата с сохранением пропорций "
                "и масштабируется до 224 × 224 пикселей. "
                "Затем формируется трёхканальный тензор "
                "и выполняется нормализация с использованием "
                "параметров ImageNet."
            )

        elif model_name == "msk":
            st.info(
                "Изображение преобразуется в оттенки серого, "
                "транспонируется, дополняется до квадрата "
                "и масштабируется до 224 × 224 пикселей. "
                "Затем формируется трёхканальный тензор "
                "и выполняется нормализация MSK-SigLIP."
            )