import streamlit as st
import pandas as pd
from pathlib import Path
from PIL import Image, UnidentifiedImageError, ImageOps
from datetime import datetime
import time
import hashlib
from model import load_model, predict, THRESHOLDS
from gradcam import make_gradcam
from preprocessing import prepare_image
from visualization import show_probabilities, show_image_comparison, MODEL_NAMES

st.set_page_config(
    page_title="Erosion Scope",
    page_icon="🩻",
    layout="wide"
)

MODELS_DIR = Path(__file__).resolve().parent / "models"

MODEL_PATHS = {
    "convnext": MODELS_DIR / "convnext_tiny_optimized.ckpt",
    "msk": MODELS_DIR / "msk_siglip_full.pth"
}

MODEL_METRICS = {
    "convnext": {
        "roc_auc": 0.8208,
        "recall": 0.7624,
        "specificity": 0.7338,
        "f1": 0.6262
    },

    "msk": {
        "roc_auc": 0.7981,
        "recall": 0.7691,
        "specificity": 0.6779,
        "f1": 0.5955
    },

    "ensemble": {
        "roc_auc": 0.8320,
        "recall": 0.7615,
        "specificity": 0.7526,
        "f1": 0.6381
    }
}

@st.cache_resource(show_spinner=False)
def get_single_model(model_name):
    return load_model(
        MODEL_PATHS[model_name],
        model_name
    )

def get_model(model_name="convnext"):
    if model_name == "ensemble":
        return (
            get_single_model("convnext"),
            get_single_model("msk")
        )
    return get_single_model(model_name)

def prepare_input(image, model_name):
    if model_name == "ensemble":
        return (
            prepare_image(image, "convnext"),
            prepare_image(image, "msk")
        )
    return prepare_image(image, model_name)

def make_preview(image):
    preview = ImageOps.contain(image.convert("RGB"), (420, 320))
    canvas = Image.new("RGB", (420, 320), "#152331")

    x = (420 - preview.width) // 2
    y = (320 - preview.height) // 2

    canvas.paste(preview, (x, y))
    return canvas

if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if "last_file_hash" not in st.session_state:
    st.session_state.last_file_hash = None

if "last_cam" not in st.session_state:
    st.session_state.last_cam = None

if "last_elapsed" not in st.session_state:
    st.session_state.last_elapsed = None

def reset_analysis():
    st.session_state.last_result = None
    st.session_state.last_file_hash = None
    st.session_state.last_cam = None
    st.session_state.last_elapsed = None

st.title("🩻 Erosion Scope")

st.markdown(
    "**Приложение для выявления костных эрозий "
    "на рентгенографических фрагментах кисти**"
)

st.warning(
    "Приложение является исследовательским прототипом "
    "и не предназначено для самостоятельной медицинской диагностики."
)

tab1, tab2, tab3, tab4 = st.tabs([
    "Анализ изображения",
    "Визуализация",
    "История",
    "О приложении"
])

# Вкладка 1 — Загрузка и анализ
image = None
with tab1:
    st.subheader("Выбор модели")

    model_name = st.radio(
        "Модель классификации",
        options=["convnext", "msk", "ensemble"],
        format_func=lambda name: MODEL_NAMES[name],
        horizontal=True,
        key="selected_model",
        on_change=reset_analysis
    )

    metrics = MODEL_METRICS[model_name]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
    col2.metric("Полнота", f"{metrics['recall'] * 100:.2f}%")
    col3.metric("Специфичность", f"{metrics['specificity'] * 100:.2f}%")
    col4.metric("F1-score", f"{metrics['f1']:.4f}")

    st.caption("Метрики выбранной модели на тестовой выборке RAM-H1200.")

    st.divider()

    st.subheader("Загрузка изображения")

    st.caption(
        "Загрузите рентгенографический фрагмент анатомической области кисти. "
        "Для проверки приложения можно использовать изображения из папки examples."
    )

    uploaded_file = st.file_uploader(
        "Выберите изображение",
        type=["bmp", "png", "jpg", "jpeg"],
        accept_multiple_files=False,
        key="xray_upload",
        width=320
    )

    st.caption(
        "Форматы: BMP, PNG, JPG, JPEG. Максимальный размер: 10 МБ."
    )

    if uploaded_file is not None:

        if uploaded_file.size > 10 * 1024 * 1024:
            st.error("Размер файла не должен превышать 10 МБ.")

        else:
            try:
                with Image.open(uploaded_file) as img:
                    if img.format not in ("BMP", "PNG", "JPEG"):
                        raise ValueError("Неподдерживаемый формат")
                    
                    img.load()
                    image = img.copy()

            except (UnidentifiedImageError, OSError, ValueError):
                st.error(
                    "Не удалось открыть изображение. Проверьте файл."
                )
                
    if image is None:
        reset_analysis()
    else:
        file_hash = hashlib.sha256(uploaded_file.getvalue()).hexdigest()

        if st.session_state.last_file_hash != file_hash:
            reset_analysis()
            st.session_state.last_file_hash = file_hash

        left, right = st.columns(2, gap="medium")

        with left:
            with st.container(border=True):

                st.markdown("#### Исходное изображение")

                st.image(
                    make_preview(image),
                    use_container_width=True
                )

                st.caption(
                    f"Исходный размер: "
                    f"{image.width} × {image.height} пикселей"
                )

        with right:
            with st.container(border=True):

                st.markdown("#### Параметры анализа")

                st.success("Изображение успешно загружено")

                st.markdown(
                    f"**Модель:** {MODEL_NAMES[model_name]}"
                )

                st.markdown("**Область исследования:** фрагмент кисти")
                st.markdown("**Классы:** нет эрозии / эрозия")
                st.markdown("**Входное разрешение:** 224 × 224")

                st.markdown(
                    f"**Порог классификации:** "
                    f"{THRESHOLDS[model_name]:.3f}"
                )

                if model_name == "ensemble":
                    st.markdown(
                        "**Состав ансамбля:** "
                        "ConvNeXt-Tiny + MSK-SigLIP"
                    )

                st.divider()

                st.caption(
                    "Для получения предсказания запустите анализ "
                    "загруженного изображения."
                )

                analyze_clicked = st.button(
                    "Анализировать",
                    type="primary",
                    use_container_width=True
                )

        if analyze_clicked:
            st.session_state.last_result = None
            st.session_state.last_cam = None
            st.session_state.last_elapsed = None

            if model_name == "ensemble":
                required_models = ["convnext", "msk"]
            else:
                required_models = [model_name]

            missing_models = [
                MODEL_NAMES[name]
                for name in required_models
                if not MODEL_PATHS[name].is_file()
            ]

            if missing_models:

                st.error(
                    "Не найдены файлы моделей: "
                    + ", ".join(missing_models)
                )

            else:
                try:
                    start = time.perf_counter()
                    with st.spinner("Выполняется анализ...", show_time=True):
                        tensor = prepare_input(image, model_name)
                        model = get_model(model_name)

                        result = predict(
                            model,
                            tensor,
                            model_name
                        )

                        try:
                            cam_image = make_gradcam(
                                model,
                                tensor,
                                image,
                                model_name
                            )

                        except Exception as error:
                            cam_image = None

                            st.warning(
                                "Не удалось построить карту Grad-CAM."
                            )

                            with st.expander("Подробности ошибки"):
                                st.code(str(error))

                    elapsed = time.perf_counter() - start

                    st.session_state.last_elapsed = elapsed
                    st.session_state.last_cam = cam_image
                    st.session_state.last_result = result

                    st.session_state.history.append({
                        "Дата и время": datetime.now().strftime(
                            "%d.%m.%Y %H:%M:%S"
                        ),
                        "Файл": uploaded_file.name,
                        "Модель": MODEL_NAMES[model_name],
                        "Результат": result["class"],
                        "Нет эрозии (%)": round(
                            result["normal"] * 100, 2
                        ),
                        "Эрозия (%)": round(
                            result["abnormal"] * 100, 2
                        ),
                        "Порог": result["threshold"]
                    })

                    st.success("Анализ завершён")

                    st.toast(
                        "Анализ завершён. Результат — ниже",
                        duration=5
                    )

                except Exception as error:
                    st.error(
                        "Не удалось выполнить анализ изображения. "
                        "Проверьте файл и повторите попытку."
                    )

                    with st.expander("Подробности ошибки"):
                        st.code(str(error))

        if st.session_state.last_result is not None:
            result = st.session_state.last_result
            with st.container(border=True):

                st.markdown("#### Результат классификации")

                st.markdown(
                    f"**Использованная модель:** "
                    f"{MODEL_NAMES[result['model']]}"
                )

                if st.session_state.last_elapsed is not None:

                    st.caption(
                        f"Общее время обработки: "
                        f"{st.session_state.last_elapsed:.3f} с"
                    )

                st.metric(
                    label="Предсказанный класс",
                    value=result["class"]
                )

                if result["class"] == "Нет эрозии":
                    st.write(
                        "Модель отнесла представленный фрагмент "
                        "к классу изображений без костных эрозий."
                    )
                else:
                    st.write(
                        "Модель отнесла представленный фрагмент "
                        "к классу изображений с костными эрозиями."
                    )

                st.info(
                    'Дополнительная информация — '
                    'во вкладке "Визуализация".'
                )

                st.caption(
                    "Результат носит ознакомительный "
                    "характер и не заменяет заключение врача."
                )

# Вкладка 2 — Визуализация
with tab2:
    st.subheader("Визуализация результатов")

    if image is not None and st.session_state.last_result is not None:

        result = st.session_state.last_result
        result_model = result["model"]
        cam = st.session_state.last_cam

        st.markdown(
            f"**Модель:** {MODEL_NAMES[result_model]}"
        )

        show_probabilities(result)

        st.divider()

        st.subheader("Сравнение изображений")

        show_image_comparison(image, result_model)

        st.divider()

        st.markdown("#### Карта важных признаков Grad-CAM")

        if cam is not None:
            if result_model == "ensemble":
                col1, col2 = st.columns(2, gap="medium")

                with col1:
                    with st.container(border=True):

                        st.markdown("#### ConvNeXt-Tiny")

                        st.image(
                            cam["convnext"],
                            width=350
                        )

                with col2:
                    with st.container(border=True):

                        st.markdown("#### MSK-SigLIP")

                        st.image(
                            cam["msk"],
                            width=350
                        )

                st.info(
                    "Тепловые карты обеих моделей построены "
                    "относительно итогового класса ансамбля: "
                    f"«{result['class']}»."
                )

            else:
                with st.container(border=True):

                    st.image(
                        cam,
                        caption=(
                            f"{MODEL_NAMES[result_model]} — "
                            f"класс «{result['class']}»"
                        ),
                        width=350
                    )

            st.caption(
                "Цветом выделены области изображения, "
                "оказывающие положительное влияние "
                "на оценку рассматриваемого класса. "
                "Тепловые карты не являются точной "
                "локализацией костных эрозий."
            )

        else:
            st.info("Карта Grad-CAM недоступна.")

    else:
        st.info(
            "Сначала загрузите и проанализируйте изображение."
        )

# Вкладка 3 — История
with tab3:
    st.subheader("История анализов")
    st.caption("Результаты классификации за текущую сессию.")

    if st.session_state.history:
        history_df = pd.DataFrame(st.session_state.history)

        selected_filter = st.selectbox(
            "Фильтр по модели",
            options=[
                "Все модели",
                "ConvNeXt-Tiny",
                "MSK-SigLIP",
                "Ансамбль"
            ]
        )

        if selected_filter == "Все модели":
            filtered_df = history_df.copy()
        else:
            filtered_df = history_df[history_df["Модель"] == selected_filter].copy()
            
        total = len(filtered_df)

        normal = (
            filtered_df["Результат"] == "Нет эрозии"
        ).sum()

        abnormal = (
            filtered_df["Результат"] == "Эрозия"
        ).sum()

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Всего анализов", total)

        with col2:
            st.metric("Предсказано: нет эрозии", normal)

        with col3:
            st.metric("Предсказано: эрозия", abnormal)

        st.markdown("#### Журнал классификаций")

        with st.container(border=True):
            if filtered_df.empty:

                st.info(
                    "Для выбранной модели пока нет результатов."
                )

            else:
                st.dataframe(
                    filtered_df.iloc[::-1],
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Нет эрозии (%)": st.column_config.NumberColumn(
                            format="%.2f%%"
                        ),
                        "Эрозия (%)": st.column_config.NumberColumn(
                            format="%.2f%%"
                        ),
                        "Порог": st.column_config.NumberColumn(
                            format="%.3f"
                        )
                    }
                )

        st.markdown("#### Управление историей")
        with st.container(border=True):
            st.caption(
                "История хранится только в текущей сессии."
            )

            csv_data = filtered_df.to_csv(
                index=False,
                sep=";"
            ).encode("utf-8-sig")

            col1, col2 = st.columns(2)
            
            with col1:
                st.download_button(
                    "Скачать историю CSV",
                    data=csv_data,
                    file_name="history.csv",
                    mime="text/csv",
                    use_container_width=True,
                    disabled=filtered_df.empty
                )

            with col2:
                if st.button(
                    "Очистить всю историю",
                    use_container_width=True
                ):
                    st.session_state.history = []
                    st.rerun()
    else:
        st.info(
            "История пока пуста. Загрузите изображение "
            "и выполните первый анализ."
        )

# Вкладка 4 — О приложении
with tab4:
    st.subheader("О приложении")

    st.caption(
        "Информация о моделях и методике классификации."
    )

    with st.container(border=True):
        st.markdown("#### Назначение")

        st.write(
            "Erosion Scope — исследовательское веб-приложение "
            "для автоматического выявления костных эрозий "
            "на рентгенографических фрагментах кисти "
            "с использованием методов глубокого обучения."
        )

        st.markdown("### Используемые модели")

    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        with st.container(border=True, height=380):

            st.markdown("#### ConvNeXt-Tiny")

            st.caption("Оптимизированная модель")

            st.markdown("**Архитектура:** ConvNeXt-Tiny")
            st.markdown("**Предварительное обучение:** ImageNet")
            st.markdown("**Адаптация:** полное дообучение")
            st.markdown("**Функция потерь:** Weighted Focal Loss")
            st.markdown("**Аугментация:** применялась")

            st.markdown(
                f"**Порог классификации:** "
                f"{THRESHOLDS['convnext']:.3f}"
            )

    with col2:
        with st.container(border=True, height=380):

            st.markdown("#### MSK-SigLIP")

            st.caption("Специализированная модель")

            st.markdown("**Энкодер:** ConvNeXt-Large")

            st.markdown(
                "**Предварительное обучение:** "
                "изображения опорно-двигательного аппарата"
            )

            st.markdown("**Адаптация:** частичное дообучение")
            st.markdown("**Классификатор:** MLP (1536 → 256 → 1)")
            st.markdown("**Функция потерь:** Weighted Focal Loss")
            st.markdown("**Аугментация:** применялась")

            st.markdown(
                f"**Порог классификации:** "
                f"{THRESHOLDS['msk']:.3f}"
            )

    with col3:
        with st.container(border=True, height=380):

            st.markdown("#### Ансамбль")

            st.caption("Комбинация двух моделей")

            st.markdown(
                "**Метод:** взвешенное усреднение оценок"
            )

            st.markdown("**Вес ConvNeXt-Tiny:** 0.59")
            st.markdown("**Вес MSK-SigLIP:** 0.41")

            st.latex(
                r"p = 0.59 \cdot p_{ConvNeXt}"
                r" + 0.41 \cdot p_{MSK}"
            )

            st.markdown(
                f"**Порог классификации:** "
                f"{THRESHOLDS['ensemble']:.3f}"
            )

    st.info(
        "Объединение предсказаний двух моделей позволило "
        "повысить ROC-AUC и специфичность относительно "
        "отдельных моделей при сохранении полноты выше 75%."
    )

    with st.container(border=True):

        st.markdown("#### Набор данных и методика исследования")

        st.markdown("**Набор данных:** RAM-H1200")

        st.markdown(
            "**Задача:** бинарная классификация "
            "рентгенографических фрагментов кисти"
        )

        st.markdown(
            "**Классы:** отсутствие эрозии (BE = 0) / "
            "наличие эрозии (BE > 0)"
        )

        st.markdown("**Входное разрешение:** 224 × 224 пикселей")

        st.markdown(
            "**Размер очищенного набора данных:** "
            "17 504 изображения"
        )

        st.markdown(
            "**Размер тестовой выборки:** 3 696 изображений"
        )

    st.markdown(
        """
        <p style="color: #808892; font-size: 0.95rem;">
        Разделение данных выполнено на уровне пациентов.
        При подготовке данных исключены повторяющиеся рентгенограммы.
        Веса ансамбля и пороги классификации подобраны
        на валидационной выборке.
        </p>
        """,
        unsafe_allow_html=True
    )

    st.markdown("### Результаты оценки моделей")

    metrics_df = pd.DataFrame([
        {
            "Модель": MODEL_NAMES[name],
            "ROC-AUC": metrics["roc_auc"],
            "Recall (%)": metrics["recall"] * 100,
            "Specificity (%)": metrics["specificity"] * 100,
            "F1-score": metrics["f1"],
            "Порог": THRESHOLDS[name]
        }
        for name, metrics in MODEL_METRICS.items()
    ])

    st.dataframe(
        metrics_df,
        hide_index=True,
        use_container_width=True,
        column_config={
            "ROC-AUC": st.column_config.NumberColumn(
                format="%.4f"
            ),
            "Recall (%)": st.column_config.NumberColumn(
                format="%.2f%%"
            ),
            "Specificity (%)": st.column_config.NumberColumn(
                format="%.2f%%"
            ),
            "F1-score": st.column_config.NumberColumn(
                format="%.4f"
            ),
            "Порог": st.column_config.NumberColumn(
                format="%.3f"
            )
        }
    )

    st.caption(
        "Метрики получены на выделенной тестовой выборке "
        "очищенного набора данных RAM-H1200."
    )

    with st.container(border=True):
        st.markdown("#### Как работает классификация")

        st.markdown(
            "1. Пользователь выбирает модель классификации "
            "и загружает рентгенографический фрагмент кисти.\n"

            "2. Изображение преобразуется в оттенки серого, "
            "дополняется до квадрата и масштабируется "
            "до 224 × 224 пикселей.\n"

            "3. Выполняется предобработка с учётом особенностей "
            "выбранной модели. Для MSK-SigLIP "
            "применяется транспонирование изображения.\n"

            "4. Нейросеть формирует оценку наличия "
            "костной эрозии. При выборе ансамбля "
            "объединяются оценки двух моделей.\n"

            "5. На основании соответствующего порога "
            "классификации определяется предсказанный класс.\n"

            "6. Приложение отображает результат классификации, "
            "оценки классов и тепловые карты Grad-CAM."
        )

    st.warning(
        "Приложение является исследовательским прототипом. "
        "Модели могут ошибаться, а результаты классификации "
        "не заменяют заключение врача. "
        "Приложение не предназначено для самостоятельной "
        "медицинской диагностики."
    )