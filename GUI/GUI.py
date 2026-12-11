import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "part_b_images"))

from ScratchLogisticRegression import ScratchLogisticRegression


import streamlit as st
from pathlib import Path
import base64
import json
import numpy as np
import image_preprocessing as ip
import joblib
import sys
import html as html_lib
import pandas as pd
import numerical_preprocessing as npp

BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR.parent))

BG_DIR = BASE_DIR / "Backgrounds"


@st.cache_data(show_spinner=False)
def encode_background(file_name):
    path = BG_DIR / file_name
    return base64.b64encode(path.read_bytes()).decode() if path.exists() else ""


encoded_image = encode_background("Background.jpg")

st.set_page_config(
    page_title="ML Multi-Model System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed",
)


TEAL = "#7896B5"
SLATE = "#AFC3D9"
INK = "#1f2d3d"
MUTED = "#6b7c8c"

CSS = """
<style>

[data-testid="stAppViewContainer"] {
    background-image: url("data:image/jpeg;base64,IMAGE_BASE64");
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
    background-attachment: fixed;
    font-family: "Segoe UI", sans-serif;
}


/* Top Header */
[data-testid="stHeader"] {
    background-color: #F5F0E6 !important;
}

/* Toolbar */
[data-testid="stToolbar"] {
    background-color: #F5F0E6 !important;
}

/* Header Decoration */
[data-testid="stDecoration"] {
    background-color: #F5F0E6 !important;
}

/* Tabs Container */
[data-testid="stTabs"] [role="tablist"] {
    gap: 12px;
    border-bottom: none !important;
}

/* All Tabs */
[data-testid="stTab"] {
    background-color: #7896B5 !important;
    border-radius: 999px !important;
    padding: 12px 25px !important;
    border: none !important;
    box-shadow: none !important;
    transition: all 0.25s ease !important;
    width: 500px;
    height: 50px;
    justify-content: center;
}

/* Tab Text */
[data-testid="stTab"] p {
    color: #F5F0E6 !important;
    font-size: 20px !important;
    font-weight: 600 !important;
    transition: color 0.25s ease;
}

/* Active Tab */
[data-testid="stTab"][aria-selected="true"] {
    background-color: #91ABC8 !important;
    box-shadow: 0 4px 18px rgba(91, 125, 165, 0.35) !important;
}

/* Remove Red Underline */
[data-testid="stTabs"] [data-testid="stTabHighlight"] {
    display: none !important;
}

[data-testid="stTabs"] [role="tablist"]::after {
    display: none !important;
}

/* Hover Effect */
[data-testid="stTab"]:hover {
    background-color: #849FBE !important;
    box-shadow: 0 4px 18px rgba(91, 125, 165, 0.35) !important;
}

/* Active Tab Hover */
[data-testid="stTab"][aria-selected="true"]:hover {
    background: #849FBE !important;
    box-shadow: 0 4px 18px rgba(91, 125, 165, 0.35) !important;
}

/* Remove Focus Outline */
[data-testid="stTab"]:focus {
    outline: none !important;
}

[data-testid="stTabs"] .react-aria-SelectionIndicator {
    background-color: transparent !important;
    height: 0 !important;
}

/* Sidebar Background */
[data-testid="stSidebar"] {
    background-color: #F5F0E6 !important;
}


html:has([data-testid="stTab"][aria-selected="true"]) {


/* File Uploader */
[data-testid="stFileUploaderDropzone"] {
    background-color: #F5F0E6 !important;
    border: 1px dashed #AFC3D9 !important;
    border-radius: 12px !important;
}

[data-testid="stFileUploader"] button {
    background-color: #FAF7F1 !important;
    color: #435B75 !important;
    border: 1px solid #E8E0D4 !important;
    transition: all 0.25s ease !important;
}


/* Upload Button - All States */
[data-testid="stFileUploader"] button,
[data-testid="stFileUploader"] button:focus,
[data-testid="stFileUploader"] button:active {
    background-color: #FAF7F1 !important;
    color: #435B75 !important;
    border: 1px solid #E8E0D4 !important;
    box-shadow: none !important;
}

/* Uploaded File Chip */
[data-testid="stFileChip"] {
    background-color: #FAF7F1 !important;
    background: #FAF7F1 !important;
    border: 1px solid #E8E0D4 !important;
    border-radius: 10px !important;
    transition: all 0.25s ease !important;
}

/* File Name */
[data-testid="stFileChipName"] {
    color: #435B75 !important;
    background: transparent !important;
}

/* File Size */
[data-testid="stFileChip"] div:not([data-testid="stFileChipName"]) {
    background: transparent !important;
}

/* Remove Button */
[data-testid="stFileChipDeleteBtn"] button {
    background-color: transparent !important;
    color: #435B75 !important;
    border: none !important;
}

/* Hover */
[data-testid="stFileChip"]:hover {
    background-color: #F7F3EB !important;
    background: #F7F3EB !important;
}

/* Selectbox Main Button */
[data-testid="stSelectbox"] .st-emotion-cache-nxw8e2 {
    background-color: #F5F0E6 !important;
    background: #F5F0E6 !important;
}

/* Selectbox Arrow Container */
[data-testid="stSelectbox"] .st-emotion-cache-1v3jgis {
    background-color: #F5F0E6 !important;
    background: #F5F0E6 !important;
}

/* Selectbox Border */
[data-testid="stSelectbox"] [data-baseweb="select"] > div {
    border-color: #D6CDBF !important;
}

/* Dropdown Menu Background */
[data-baseweb="popover"] {
    background-color: #F5F0E6 !important;
}

[data-baseweb="popover"] > div {
    background-color: #F5F0E6 !important;
}

/* Dropdown List */
[data-baseweb="menu"],
[data-baseweb="menu"] ul,
[data-baseweb="popover"] ul {
    background-color: #F5F0E6 !important;
}

/* Dropdown Options */
[data-baseweb="menu"] li,
[role="option"] {
    background-color: #F5F0E6 !important;
    color: #435B75 !important;
}

/* Dropdown Option Text */
[role="option"] *,
[data-baseweb="menu"] li * {
    color: #435B75 !important;
}

/* Dropdown Hover */
[role="option"]:hover,
[data-baseweb="menu"] li:hover {
    background-color: #EAE2D5 !important;
}

/* Selectbox Placeholder */
[data-testid="stSelectbox"] input {
    color: #435B75 !important;
    -webkit-text-fill-color: #435B75 !important;
}

/* Selectbox Selected Text */
[data-testid="stSelectbox"] [data-baseweb="select"] {
    color: #435B75 !important;
}

/* Dropdown Scrollbar */
[data-baseweb="popover"] ::-webkit-scrollbar-thumb {
    background-color: #AFC3D9 !important;
    border-radius: 10px;
}

}

</style>
"""
CSS = CSS.replace("IMAGE_BASE64", encoded_image)

TAB23 = 'html:has([data-testid="stTab"]:is(:nth-of-type(2), :nth-of-type(3))[aria-selected="true"])'


def scoped(selectors, body):
    return ",\n".join(f"{TAB23} {s}" for s in selectors) + " {\n" + body + "\n}\n"


EXTRA_CSS = ""
for position, file_name in ((2, "Background 2.jpg"), (3, "Background 3.jpg")):
    encoded = encode_background(file_name)
    if encoded:
        EXTRA_CSS += (
            f'html:has([data-testid="stTab"]:nth-of-type({position})[aria-selected="true"]) '
            f'[data-testid="stAppViewContainer"] {{\n'
            f'    background-image: url("data:image/jpeg;base64,{encoded}") !important;\n}}\n'
        )

EXTRA_CSS += scoped(
    ['[data-testid="stTextInput"] [data-baseweb="input"]',
     '[data-testid="stTextInput"] [data-baseweb="base-input"]',
     '[data-testid="stNumberInput"] [data-baseweb="input"]',
     '[data-testid="stNumberInput"] [data-baseweb="base-input"]',
     '[data-testid="stTextArea"] [data-baseweb="textarea"]',
     '[data-testid="stTextArea"] [data-baseweb="base-input"]',
     '[data-testid="stSelectbox"] [data-baseweb="select"] > div'],
    "    background-color: #F5F0E6 !important;\n    border-color: #D6CDBF !important;")
EXTRA_CSS += scoped(
    ['[data-testid="stTextInput"] input',
     '[data-testid="stNumberInput"] input',
     '[data-testid="stTextArea"] textarea'],
    "    background-color: #F5F0E6 !important;\n    color: #435B75 !important;\n"
    "    -webkit-text-fill-color: #435B75 !important;")
EXTRA_CSS += scoped(
    ['[data-testid="stNumberInput"] button'],
    "    background-color: #F5F0E6 !important;\n    color: #435B75 !important;")
EXTRA_CSS += scoped(
    ['[data-testid="stButton"] button'],
    "    background-color: #7896B5 !important;\n    border: none !important;\n"
    "    border-radius: 999px !important;\n    padding: 6px 28px !important;\n"
    "    box-shadow: none !important;\n    transition: all 0.25s ease !important;")
EXTRA_CSS += scoped(
    ['[data-testid="stButton"] button:hover'],
    "    background-color: #849FBE !important;\n    box-shadow: 0 4px 18px rgba(91, 125, 165, 0.35) !important;")
EXTRA_CSS += scoped(
    ['[data-testid="stButton"] button p'],
    "    color: #F5F0E6 !important;\n    font-size: 18px !important;\n    font-weight: 600 !important;")

CSS += "<style>\n" + EXTRA_CSS + "</style>\n"
st.markdown(CSS, unsafe_allow_html=True)

MODELS_DIR = BASE_DIR.parent / "models" / "part_b_images"
if not (MODELS_DIR / "meta.json").exists():
    st.error(f"Saved models not found in: {MODELS_DIR}")
    st.stop()


@st.cache_resource(show_spinner="Loading models...")
def load_models():
    with open(MODELS_DIR / "meta.json") as f:
        art = {"meta": json.load(f)}
    art["pca"] = joblib.load(MODELS_DIR / "pca.joblib")
    art["Logistic Regression"] = joblib.load(MODELS_DIR / "logistic_regression.joblib")
    art["KNN"] = joblib.load(MODELS_DIR / "knn.joblib")
    art["K-Means"] = joblib.load(MODELS_DIR / "kmeans.joblib")
    art["SVM"] = joblib.load(MODELS_DIR / "svm.joblib")
    art["Ensemble (Voting)"] = joblib.load(MODELS_DIR / "ensemble_voting.joblib")
    art["Scratch Logistic Regression"] = joblib.load(MODELS_DIR / "scratch_lr.joblib")
    return art


def predict(name, art, feats):
    n = len(ip.categories)
    z = art["pca"].transform(feats.reshape(1, -1))
    c2l = {int(k): int(v) for k, v in art["meta"]["cluster_to_label"].items()}
    kmeans_label = lambda: c2l[int(art["K-Means"].predict(z)[0])]
    note = None

    if name in ("Logistic Regression", "KNN", "SVM"):
        probs = art[name].predict_proba(z)[0]
        label = int(art[name].predict(z)[0])

    elif name == "K-Means":
        d = art["K-Means"].transform(z)[0]
        w = (1.0 / (d + 1e-8))
        w = w / w.sum()
        probs = np.zeros(n)
        for c, wc in enumerate(w):
            probs[c2l[c]] += wc
        label = kmeans_label()
        note = ("K-Means is unsupervised: the image goes to the nearest cluster, and the cluster is "
                "mapped to its most frequent training label. Bars show closeness to the centroids, "
                "not probabilities.")

    elif name == "Scratch Logistic Regression":
        m = art[name]
        p = m.predict_probability(z)[0]
        probs = p / p.sum()
        label = int(m.predict(z)[0])

    elif name == "Ensemble (Voting)":
        ens = art[name]
        label = int(ens.predict(z)[0])
        if ens.voting == "soft":
            probs = ens.predict_proba(z)[0]
        else:
            votes = [int(e.predict(z)[0]) for e in ens.estimators_]
            probs = np.bincount(votes, minlength=n) / len(votes)
            note = "Hard voting: each base model votes and the majority wins."

    return {"probs": probs, "label": label, "confidence": float(probs[label]), "note": note}


art = load_models()
meta = art["meta"]
val_acc = meta["val_acc"]
test_acc = meta["test_acc"]


TEXT_MODELS_DIR = BASE_DIR.parent / "models" / "part_c_text"
NUM_MODELS_DIR = BASE_DIR.parent / "models" / "part_a_numerical"

TEXT_FILES = ["text_lr.joblib", "text_svm.joblib", "text_best.joblib", "arabic_text_lr.joblib", "arabic_text_svm.joblib", "arabic_text_best.joblib", "arabic_text_metadata.joblib"]
NUM_FILES = ["lr_model.pkl", "knn_model.pkl", "metrics.pkl"]


@st.cache_resource(show_spinner="Loading text models...")
def load_text_models():
    from text_cleaning_english import clean_text as english_preprocess
    from arabic_text_preprocessing import preprocess as arabic_preprocess

    english = {"Logistic Regression": joblib.load(TEXT_MODELS_DIR / "text_lr.joblib"),
               "Linear SVM": joblib.load(TEXT_MODELS_DIR / "text_svm.joblib")}
    best_clf = joblib.load(TEXT_MODELS_DIR / "text_best.joblib").named_steps["classifier"]
    english_best = "Logistic Regression" if hasattr(best_clf, "predict_proba") else "Linear SVM"

    ar_meta = joblib.load(TEXT_MODELS_DIR / "arabic_text_metadata.joblib")
    arabic = {"Logistic Regression": joblib.load(TEXT_MODELS_DIR / "arabic_text_lr.joblib"),
              "Linear SVM": joblib.load(TEXT_MODELS_DIR / "arabic_text_svm.joblib")}
    return {
        "English": {
            "models": english,
            "best": english_best,
            "stemmer": None
        },
        "Arabic": {
            "models": arabic,
            "best": ar_meta["best_model"],
            "stemmer": ar_meta["stemmer"]
        },
        "english_preprocess": english_preprocess,
        "arabic_preprocess": arabic_preprocess,
    }


@st.cache_resource(show_spinner="Loading models...")
def load_numeric_models():
    return {
        "Linear Regression": joblib.load(NUM_MODELS_DIR / "lr_model.pkl"),
        "KNN Regressor": joblib.load(NUM_MODELS_DIR / "knn_model.pkl"),
        "metrics": joblib.load(NUM_MODELS_DIR / "metrics.pkl"),
    }


def classify_text(language, model_name, message, art):
    entry = art[language]
    pipe = entry["models"][model_name]
    if language == "English":
        text = art["english_preprocess"](message)
    else:
        text = art["arabic_preprocess"](message, entry["stemmer"])

    note = None
    if hasattr(pipe, "predict_proba"):
        probs = pipe.predict_proba([text])[0]
    else:
        margin = float(pipe.decision_function([text])[0])
        p_spam = 1.0 / (1.0 + np.exp(-margin))
        probs = np.array([1.0 - p_spam, p_spam])
        note = ("Linear SVM has no probabilities: the bars show a sigmoid of the distance "
                "from the decision boundary, not true probabilities.")
    return int(pipe.predict([text])[0]), probs, note


def predict_price(model, listing, metrics):
    X = npp.build_features(pd.DataFrame([listing], dtype=object))[metrics["model_columns"]]
    return float(np.clip(model.predict(X)[0], metrics["price_min"], metrics["price_max"]))


def label(text):
    st.markdown(
        f'<p style="font-size:20px; font-weight:400; padding:0; margin:0; line-height:1.2;">{text}</p>',
        unsafe_allow_html=True
    )


st.title("🤖 ML Multi-Model System")

st.sidebar.header("Project Overview")
st.sidebar.subheader("1. Image Classification")
st.sidebar.write("Classes: (Daisy, Rose, Sunflower)")
st.sidebar.divider()
st.sidebar.subheader("2. Text Classification")
st.sidebar.write("Classify Text into Spam & Not Spam")
st.sidebar.divider()
st.sidebar.subheader("3. Numerical Regression")
st.sidebar.write("Car price Prediction")


t1, t2, t3 = st.tabs([
    "🌼 Flower Image Classification",
    "📩 Spam Text Detection",
    "🚗 Car Price Prediction"
])

with t1:
    left_column, right_column = st.columns([1.25, 1], gap="large")

    with left_column:
        st.header("Input & Preprocessing")
        st.markdown(
            '<p style="font-size:20px; font-weight:400; padding:0; line-height:1.2;">Select a Model</p>',
            unsafe_allow_html=True
        )


        model_names = ["Logistic Regression", "KNN", "K-Means", "Scratch Logistic Regression", "SVM", "Ensemble (Voting)"]
        model = st.selectbox("Select a Model",
                             model_names,
                             label_visibility="collapsed",
                             index=max(range(len(model_names)),
                             key=lambda i: val_acc[model_names[i]]),
        )


        original_image = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png", "webp", "bmp"], label_visibility="collapsed", max_upload_size=200)


        resized, feats = None, None
        if original_image is not None:
            resized, feats = ip.preprocess_image(original_image.getvalue())
            if resized is None:
                st.error("Could not read this image.")


        left, right = st.columns([1, 1], gap="large")
        with left:
            st.markdown(
                '<p style="font-size:25px; font-weight:600;">Original Image</p>',
                unsafe_allow_html=True
            )
            if original_image is not None:
                st.image(original_image, caption="Original Image")
        with right:
            st.markdown(
                '<p style="font-size:25px; font-weight:600;">Center Cropped Image</p>',
                unsafe_allow_html=True
            )
            if resized is not None:
                st.image(resized, caption=f"Center Cropped ({ip.img_size}x{ip.img_size})", use_container_width=True)
    

    with right_column:
        result = predict(model, art, feats) if feats is not None else None

        st.header("Prediction Results")
        with st.container():
            st.subheader("Predicted Class:")
            if result is None:
                st.write("Upload an image to see the prediction.")
            else:
                conf = result["confidence"] * 100
                st.markdown(
                    f'<p style="font-size:48px; font-weight:800; color:{TEAL}; margin:0; '
                    f'text-transform:uppercase;">{ip.categories[result["label"]]}</p>'
                    f'<p style="font-size:18px; margin:6px 0;">Confidence Score: {conf:.2f}%</p>'
                    f'<div style="background:#e6edf1; border-radius:99px; height:9px;">'
                    f'<div style="width:{conf:.1f}%; height:100%; border-radius:99px; background:{TEAL};"></div></div>',
                    unsafe_allow_html=True
                )

        with st.container():
            st.subheader("Prediction Probabilities")
            if result is not None:
                rows = ""
                for i, p in enumerate(result["probs"]):
                    top = i == result["label"]
                    rows += (
                        '<div style="display:flex; align-items:center; gap:12px; margin:10px 0;">'
                        f'<div style="width:110px; text-align:right; font-weight:{800 if top else 400};">'
                        f'{ip.categories[i].upper() if top else ip.categories[i].capitalize()}</div>'
                        '<div style="flex:1; height:20px;">'
                        f'<div style="width:{p * 100:.1f}%; height:100%; border-radius:3px; '
                        f'background:{TEAL if top else SLATE};"></div></div>'
                        f'<div style="width:60px;">{p * 100:.1f}%</div></div>'
                    )
                st.markdown(rows, unsafe_allow_html=True)
                if result["note"]:
                    st.caption(result["note"])


with t2:
    text_missing = [f for f in TEXT_FILES if not (TEXT_MODELS_DIR / f).exists()]
    text_art = None
    if text_missing:
        st.error(f"Saved text models not found in: {TEXT_MODELS_DIR}  (missing: {', '.join(text_missing)})")
    else:
        try:
            text_art = load_text_models()
        except Exception as e:
            st.error(f"Could not load the text models: {e}")

    if text_art is not None:
        left_column, right_column = st.columns([1, 1], gap="large")

        with left_column:
            with st.container():
                st.header("Text Input")
                label("Enter Message:")
                message = st.text_area("Enter Message", label_visibility="collapsed", height=130, key="txt_message")

                label("Select a Language")
                language = st.selectbox("Select a Language", ["English", "Arabic"],
                                        label_visibility="collapsed", key="txt_language")

                label("Select a Model")
                text_model_names = list(text_art[language]["models"])
                text_model = st.selectbox("Select a Model", text_model_names,
                                          label_visibility="collapsed", key=f"txt_model_{language}",
                                          index=text_model_names.index(text_art[language]["best"]),
                                          )

                classify = st.button("Classify Message", key="btn_classify")

        if language == "Arabic":
            st.markdown(
                '<style>[data-testid="stTextArea"] textarea {direction: rtl; text-align: right;}</style>',
                unsafe_allow_html=True
            )

        with right_column:
            text_result = None
            if classify:
                if not message.strip():
                    st.warning("Please enter a message first.")
                else:
                    text_result = classify_text(language, text_model, message, text_art)

            st.header("Prediction Results")
            with st.container():
                st.subheader("Classification Results:")
                if text_result is None:
                    st.write("Enter a message and press Classify Message to see the prediction.")
                else:
                    t_label, t_probs, t_note = text_result
                    t_conf = float(t_probs[t_label]) * 100
                    st.markdown(
                        f'<p style="font-size:48px; font-weight:800; color:{TEAL}; margin:0; '
                        f'text-transform:uppercase;">{"Spam Message" if t_label == 1 else "Not Spam"}</p>'
                        f'<p style="font-size:18px; margin:6px 0;">Confidence Score: {t_conf:.2f}%</p>'
                        f'<div style="background:#e6edf1; border-radius:99px; height:9px;">'
                        f'<div style="width:{t_conf:.1f}%; height:100%; border-radius:99px; background:{TEAL};"></div></div>',
                        unsafe_allow_html=True
                    )

            with st.container():
                st.subheader("Prediction Probabilities")
                if text_result is not None:
                    rows = ""
                    for i, name in ((1, "Spam"), (0, "Not Spam")):
                        top = i == t_label
                        rows += (
                            '<div style="display:flex; align-items:center; gap:12px; margin:10px 0;">'
                            f'<div style="width:110px; text-align:right; font-weight:{800 if top else 400};">'
                            f'{name.upper() if top else name}</div>'
                            '<div style="flex:1; height:20px;">'
                            f'<div style="width:{t_probs[i] * 100:.1f}%; height:100%; border-radius:3px; '
                            f'background:{TEAL if top else SLATE};"></div></div>'
                            f'<div style="width:60px;">{t_probs[i] * 100:.1f}%</div></div>'
                        )
                    st.markdown(rows, unsafe_allow_html=True)
                    if t_note:
                        st.caption(t_note)


with t3:
    num_missing = [f for f in NUM_FILES if not (NUM_MODELS_DIR / f).exists()]
    num_art = None
    if num_missing:
        st.error(f"Saved car-price models not found in: {NUM_MODELS_DIR}  (missing: {', '.join(num_missing)})")
    else:
        try:
            num_art = load_numeric_models()
        except Exception as e:
            st.error(f"Could not load the car-price models: {e}")

    if num_art is not None:
        num_metrics = num_art["metrics"]
        MAKES = ["Toyota", "Honda", "Ford", "Chevrolet", "BMW", "Mercedes", "Nissan", "Hyundai", "Kia", "Jeep",
                 "Dodge", "Ram", "GMC", "Subaru", "Volkswagen", "Lexus", "Audi", "Mazda", "Volvo", "Tesla",
                 "Cadillac", "Buick", "Chrysler", "Infiniti", "Acura", "Porsche", "Land Rover", "Mini",
                 "Mitsubishi", "Lincoln", "Genesis", "Suzuki", "Pontiac", "Saturn", "Scion", "Fiat", "Jaguar",
                 "Mercury", "Isuzu"]
        UNKNOWN = "Unknown"

        with st.container(border=True):
            h1, h2, h3, h4 = st.columns(4, gap="large")
            h1.header("1. Car (required)")
            h2.header("2. Usage and condition")
            h3.header("3. Technical specifications")
            h4.header("4. Listing info")

            row1 = st.columns(4, gap="large")
            with row1[0]:
                label("Year")
                year = st.number_input("Year", min_value=1950, max_value=2026, value=2016, step=1, label_visibility="collapsed", key="car_year")
            with row1[1]:
                label("Odometer (0 = unknown)")
                odometer = st.number_input("Odometer", min_value=0, max_value=500000, value=0, step=1000, label_visibility="collapsed", key="car_odometer")
            with row1[2]:
                label("Body type")
                car_type = st.selectbox("Body type", [UNKNOWN, "SUV", "sedan", "pickup", "truck", "hatchback", "coupe", "convertible", "van", "minivan", "wagon", "offroad", "bus", "other"], label_visibility="collapsed", key="car_type")
            with row1[3]:
                label("Photos (0 = unknown)")
                image_count = st.number_input("Number of photos", min_value=0, max_value=24, value=0, step=1, label_visibility="collapsed", key="car_photos")

            row2 = st.columns(4, gap="large")
            with row2[0]:
                label("Make")
                make = st.selectbox("Make", MAKES, label_visibility="collapsed", key="car_make")
            with row2[1]:
                label("Condition")
                condition = st.selectbox("Condition", [UNKNOWN, "excellent", "good", "like new", "fair", "new", "salvage"], label_visibility="collapsed", key="car_condition")
            with row2[2]:
                label("Cylinders")
                cylinders = st.selectbox("Cylinders", [UNKNOWN, "3 cylinders", "4 cylinders", "5 cylinders", "6 cylinders", "8 cylinders", "10 cylinders", "12 cylinders", "other"], label_visibility="collapsed", key="car_cylinders")

            row3 = st.columns(4, gap="large")
            with row3[0]:
                label("Model")
                model_name = st.text_input("Model", placeholder="e.g. camry, f150, grand cherokee", max_chars=25, label_visibility="collapsed", key="car_model")
            with row3[1]:
                label("Title status")
                title_status = st.selectbox("Title status", [UNKNOWN, "clean", "salvage", "rebuilt", "lien", "parts only"], label_visibility="collapsed", key="car_title_status")
            with row3[2]:
                label("Drive")
                drive = st.selectbox("Drive", [UNKNOWN, "fwd", "rwd", "4wd"], label_visibility="collapsed", key="car_drive")

            row4 = st.columns(4, gap="large")
            with row4[0]:
                label("Extra details (optional)")
                extra = st.text_input("Extra details", placeholder="e.g. 4x4 v8 limited", max_chars=35, label_visibility="collapsed", key="car_extra")
            with row4[2]:
                label("Fuel")
                fuel = st.selectbox("Fuel", [UNKNOWN, "gas", "hybrid", "diesel", "electric", "other"], label_visibility="collapsed", key="car_fuel")

            row5 = st.columns(4, gap="large")
            with row5[2]:
                label("Transmission")
                transmission = st.selectbox("Transmission", [UNKNOWN, "automatic", "manual", "other"], label_visibility="collapsed", key="car_transmission")
                

            _, button_column, _ = st.columns([1, 1, 1])
            with button_column:
                label("Select a Model")
                num_model_names = ["Linear Regression", "KNN Regressor"]
                r2_of = {"Linear Regression": num_metrics["LR_val_R2"], "KNN Regressor": num_metrics["KNN_val_R2"]}
                num_model = st.selectbox("Select a Model", num_model_names, label_visibility="collapsed",
                                         key="car_algorithm",
                                         index=max(range(2), key=lambda i: r2_of[num_model_names[i]]),
                                        )
                predict_clicked = st.button("Predict Car Price", key="btn_predict_price", use_container_width=True)

        def pick(value):
            return np.nan if value == UNKNOWN else value

        listing = {
            "title": f"{int(year)} {make} {model_name} {extra}".strip(),
            "odometer": odometer if odometer > 0 else np.nan,
            "image_count": image_count if image_count > 0 else np.nan,
            "condition": pick(condition),
            "title_status": pick(title_status),
            "type": pick(car_type),
            "cylinders": pick(cylinders),
            "drive": pick(drive),
            "fuel": pick(fuel),
            "transmission": pick(transmission),
        }

        if 0 < odometer < 1000:
            st.warning("Odometer values below 1,000 miles are treated as unknown by the model (use 0 for unknown, or 1,000+).")

        price = None
        if predict_clicked:
            if not model_name.strip():
                st.warning("Please enter the car model (for example: camry, f150, grand cherokee).")
            else:
                price = predict_price(num_art[num_model], listing, num_metrics)

        with st.container():
            left_column, right_column = st.columns([1, 1], gap="large")

            with left_column:
                st.header("Prediction Results")

                with st.container():
                    st.subheader("Estimated Price:")
                    if price is None:
                        st.write("Fill in the car details and press Predict Car Price.")
                    else:
                        st.markdown(
                            f'<p style="font-size:48px; font-weight:800; margin:0;">${price:,.0f}</p>'
                            f'<p style="font-size:18px; margin:6px 0;">Estimated by {num_model}</p>',
                            unsafe_allow_html=True
                        )

            with right_column:
                st.header("Summary of entered features")
                if price is not None:
                    summary = [
                        ("Year", int(year)), ("Make", make), ("Model", model_name.strip()),
                        ("Extra details", extra.strip() or "-"),
                        ("Odometer (miles)", f"{odometer:,}" if odometer > 0 else UNKNOWN),
                        ("Condition", condition), ("Title status", title_status),
                        ("Body type", car_type), ("Cylinders", cylinders), ("Drive", drive),
                        ("Fuel", fuel), ("Transmission", transmission),
                        ("Number of photos", int(image_count) if image_count > 0 else UNKNOWN),
                    ]
                    cells = "".join(
                        '<tr>'
                        f'<td style="padding:6px 12px; font-weight:600; border-bottom:1px solid #E8E0D4;">{html_lib.escape(k)}</td>'
                        f'<td style="padding:6px 12px; border-bottom:1px solid #E8E0D4;">{html_lib.escape(str(v))}</td>'
                        '</tr>'
                        for k, v in summary
                    )
                    st.markdown(
                        '<table style="width:100%; border-collapse:collapse; background:#F5F0E6; color:#435B75; '
                        f'border:1px solid #D6CDBF;">{cells}</table>',
                        unsafe_allow_html=True
                    )
