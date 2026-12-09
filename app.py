
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import json
from PIL import Image
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Page configuration
st.set_page_config(
    page_title="Plant Disease Prediction",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS STYLING
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #f0f7f2 !important;
    color: #163b24 !important;
}

[data-testid="stHeader"] {
    background-color: #f0f7f2 !important;
}

[data-testid="stMain"] {
    background-color: #f0f7f2 !important;
}

.block-container {
    max-width: 1100px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Text visibility */

h1, h2, h3, h4, h5, h6 {
    color: #14532d !important;
}

[data-testid="stMain"] p,
[data-testid="stMain"] label,
[data-testid="stMain"] small,
[data-testid="stMain"] li {
    color: #234532 !important;
}

/* Header banner */

.hero-banner {
    background: linear-gradient(
        135deg, #14532d, #228b22
    );
    padding: 35px;
    border-radius: 18px;
    text-align: center;
    margin-bottom: 25px;
    box-shadow: 0 5px 15px rgba(0,0,0,0.12);
}

.hero-banner h1 {
    color: #ffffff !important;
    font-size: 38px;
    margin-bottom: 10px;
}

.hero-banner p {
    color: #e0f5e5 !important;
    font-size: 17px;
    margin: 0;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background-color: #123d26 !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] li,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] small {
    color: #ffffff !important;
}

[data-testid="stSidebar"] hr {
    border-color: #56866a !important;
}

/* File uploader */

[data-testid="stFileUploaderDropzone"] {
    background-color: #ffffff !important;
    border: 2px dashed #40916c !important;
    border-radius: 12px;
    padding: 25px;
    color: #163b24 !important;
}

[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] p {
    color: #234532 !important;
}

[data-testid="stFileUploader"] button {
    background-color: #e0f2e5 !important;
    color: #14532d !important;
    border: 1px solid #40916c !important;
    border-radius: 8px;
}

/* Prediction button */

.stButton > button {
    background: linear-gradient(
        135deg, #228b22, #14532d
    ) !important;
    color: white !important;
    border: none !important;
    width: 100%;
    border-radius: 10px;
    font-size: 18px;
    font-weight: bold;
    padding: 12px;
}

.stButton > button p {
    color: white !important;
}

.stButton > button:hover {
    background: #0b4724 !important;
    color: white !important;
    box-shadow: 0 4px 12px rgba(0,0,0,0.15);
}

/* Metric cards */

[data-testid="stMetric"] {
    background-color: #ffffff !important;
    border: 1px solid #b7dfc3;
    border-radius: 14px;
    padding: 18px;
    box-shadow: 0 3px 8px rgba(0,0,0,0.06);
}

[data-testid="stMetricValue"] {
    color: #14532d !important;
    font-size: 28px;
    font-weight: bold;
}

[data-testid="stMetricLabel"] p {
    color: #234532 !important;
}

[data-testid="stSidebar"] [data-testid="stMetric"] {
    background-color: #205c39 !important;
    border: 1px solid #56866a;
}

[data-testid="stSidebar"] [data-testid="stMetricValue"] {
    color: #ffffff !important;
}

/* Information cards */

.info-card {
    background-color: #ffffff;
    border-left: 5px solid #228b22;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 15px;
    box-shadow: 0 3px 8px rgba(0,0,0,0.06);
}

.info-card h3 {
    color: #14532d !important;
    margin-top: 0;
}

.info-card p {
    color: #234532 !important;
    line-height: 1.7;
}

/* Result boxes */

.healthy-result {
    background-color: #dcfce7;
    color: #166534 !important;
    border: 1px solid #86efac;
    padding: 18px;
    border-radius: 12px;
    text-align: center;
    font-size: 21px;
    font-weight: bold;
    margin-bottom: 20px;
}

.disease-result {
    background-color: #fff1e0;
    color: #9a3412 !important;
    border: 1px solid #fdba74;
    padding: 18px;
    border-radius: 12px;
    text-align: center;
    font-size: 21px;
    font-weight: bold;
    margin-bottom: 20px;
}

.warning-result {
    background-color: #fef3c7;
    color: #854d0e !important;
    border: 1px solid #facc15;
    padding: 18px;
    border-radius: 12px;
    text-align: center;
    font-size: 18px;
    margin-bottom: 20px;
}

/* Progress bars */

.stProgress > div > div > div > div {
    background-color: #228b22 !important;
}

/* Uploaded image */

[data-testid="stImage"] img {
    border-radius: 12px;
}

/* Footer */

.footer {
    text-align: center;
    background-color: #e0f0e4;
    padding: 20px;
    border-radius: 12px;
    margin-top: 30px;
}

.footer h4 {
    color: #14532d !important;
}

.footer p {
    color: #38634a !important;
    font-size: 14px;
}

/* Hide unnecessary menu and footer */

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

if not (BASE_DIR / "plant_model.keras").exists():
    st.error(
        "Trained model not found. "
        "Please execute train.py first."
    )
    st.stop()

if not (BASE_DIR / "classes.json").exists():
    st.error("Disease class file not found.")
    st.stop()


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        BASE_DIR / "plant_model.keras"
    )


model = load_model()

with open(BASE_DIR / "classes.json", "r") as file:
    class_names = json.load(file)


# ==========================================
# DISEASE INFORMATION
# ==========================================

disease_info = {

    "Healthy": {
        "description": (
            "The uploaded plant leaf appears healthy "
            "and does not show significant signs of "
            "the supported diseases."
        ),

        "symptoms": (
            "Normal leaf color, healthy appearance "
            "and absence of characteristic disease spots."
        ),

        "recommendation": (
            "Maintain regular watering, adequate sunlight, "
            "balanced soil nutrients and routine monitoring."
        )
    },

    "Early_Blight": {
        "description": (
            "Early Blight is a fungal disease that affects "
            "plant leaves and may reduce plant growth "
            "and crop productivity."
        ),

        "symptoms": (
            "Brown circular spots, concentric rings, "
            "yellowing of leaves and gradual drying "
            "of affected areas."
        ),

        "recommendation": (
            "Avoid excessive leaf wetness, improve air "
            "circulation, monitor affected plants and "
            "consult an agricultural specialist."
        )
    },

    "Late_Blight": {
        "description": (
            "Late Blight is a serious plant disease "
            "that can spread rapidly under humid "
            "and favorable environmental conditions."
        ),

        "symptoms": (
            "Dark brown lesions, water-soaked patches, "
            "leaf discoloration and rapid deterioration "
            "of affected leaves."
        ),

        "recommendation": (
            "Monitor nearby plants, avoid overhead "
            "watering and seek professional agricultural "
            "advice promptly."
        )
    }
}


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image):

    image = image.convert("RGB")

    image = np.array(image)

    image = cv2.resize(image, (128, 128))

    image = image.astype(np.float32)

    image = np.expand_dims(image, axis=0)

    return image


# ==========================================
# DISEASE PREDICTION
# ==========================================

def predict_disease(image):

    processed_image = preprocess_image(image)

    predictions = model.predict(
        processed_image,
        verbose=0
    )

    predicted_index = np.argmax(predictions[0])

    disease = class_names[predicted_index]

    confidence = float(
        predictions[0][predicted_index] * 100
    )

    return disease, confidence, predictions[0]


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("🌿 Plant Health AI")

st.sidebar.write(
    "An intelligent plant disease prediction "
    "system powered by deep learning."
)

st.sidebar.divider()

st.sidebar.subheader("About the Project")

st.sidebar.write(
    "This application uses a Convolutional Neural "
    "Network to analyze leaf images and identify "
    "possible disease patterns."
)

st.sidebar.divider()

st.sidebar.subheader("Model Performance")

st.sidebar.metric(
    "Validation Accuracy",
    "93.49%"
)

st.sidebar.divider()


st.sidebar.subheader("Technologies Used")

st.sidebar.markdown("""
- Python
- TensorFlow
- Keras
- Convolutional Neural Network
- OpenCV
- NumPy
- Streamlit
""")

st.sidebar.divider()

st.sidebar.subheader("How to Use")

st.sidebar.markdown("""
1. Upload a clear leaf image.
2. Click Predict Disease.
3. View the prediction result.
4. Check the confidence score.
5. Read the recommended actions.
""")

st.sidebar.caption(
    "Current model scope: potato leaf diseases. "
    "Other plant species are not yet supported."
)


# ==========================================
# MAIN HEADER
# ==========================================

st.markdown("""
<div class="hero-banner">
    <h1>🌿 Plant Disease Prediction</h1>
    <p>
        Intelligent Plant Health Monitoring Using
        Artificial Intelligence and Deep Learning
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# PROJECT STATISTICS
# ==========================================

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Validation Accuracy",
        "93.49%"
    )

with col2:
    st.metric(
        "Model Architecture",
        "CNN"
    )

st.divider()

# ==========================================
# IMAGE UPLOAD
# ==========================================

st.subheader("📤 Upload Plant Leaf Image")

st.write(
    "Select a clear plant leaf image to analyze "
    "its condition and identify possible diseases."
)

uploaded_file = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png"],
    help="Supported formats: JPG, JPEG and PNG."
)


# ==========================================
# PROCESS IMAGE
# ==========================================

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")

    except Exception:
        st.error("Unable to read the uploaded image.")
        st.stop()

    st.divider()

    image_col, details_col = st.columns([1, 1])

    with image_col:

        st.subheader("Uploaded Image")

        st.image(
            image,
            caption="Plant Leaf Image",
            use_container_width=True
        )

    with details_col:

        st.subheader("Image Details")

        st.write(
            f"**File Name:** {uploaded_file.name}"
        )

        st.write(
            f"**Image Width:** {image.width} pixels"
        )

        st.write(
            f"**Image Height:** {image.height} pixels"
        )

        st.write(
            f"**File Size:** "
            f"{uploaded_file.size / 1024:.2f} KB"
        )

        st.markdown("""
        <div class="info-card">
            <h3>Ready for Analysis</h3>
            <p>
                Your image has been uploaded successfully.
                Click the prediction button to analyze
                the plant leaf.
            </p>
        </div>
        """, unsafe_allow_html=True)

    # Prediction button

    if st.button("🔍 Predict Disease"):

        with st.spinner(
            "Analyzing plant leaf image..."
        ):

            disease, confidence, probabilities = (
                predict_disease(image)
            )

        st.divider()

        st.subheader("📊 Prediction Result")

        display_name = disease.replace("_", " ")

        # Display prediction status

        if confidence < 70:

            st.markdown("""
            <div class="warning-result">
                ⚠ Low-confidence prediction.
                Try a clearer leaf image.
            </div>
            """, unsafe_allow_html=True)

        elif disease == "Healthy":

            st.markdown("""
            <div class="healthy-result">
                ✓ The plant leaf appears healthy!
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown(f"""
            <div class="disease-result">
                ⚠ Possible Disease: {display_name}
            </div>
            """, unsafe_allow_html=True)

        # Prediction metrics

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            st.metric(
                "Predicted Class",
                display_name
            )

        with result_col2:

            st.metric(
                "Model Confidence",
                f"{confidence:.2f}%"
            )

        st.progress(
            min(1.0, max(0.0, confidence / 100))
        )

        st.divider()

        # Probability distribution

        st.subheader("📈 Prediction Probability")

        for name, probability in zip(
            class_names, probabilities
        ):

            percentage = float(probability * 100)

            st.write(
                f"**{name.replace('_', ' ')}**"
                f" — {percentage:.2f}%"
            )

            st.progress(
                min(1.0, max(0.0, float(probability)))
            )

        st.divider()

        # Disease information

        information = disease_info.get(disease, {})

        description = information.get(
            "description",
            "Information unavailable."
        )

        symptoms = information.get(
            "symptoms",
            "Information unavailable."
        )

        recommendation = information.get(
            "recommendation",
            "Consult an agricultural specialist."
        )

        st.subheader("🌱 Plant Health Information")

        st.markdown(f"""
        <div class="info-card">
            <h3>Disease Description</h3>
            <p>{description}</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="info-card">
            <h3>Common Symptoms</h3>
            <p>{symptoms}</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="info-card">
            <h3>Recommended Actions</h3>
            <p>{recommendation}</p>
        </div>
        """, unsafe_allow_html=True)

        st.caption(
            "This result is generated by a machine learning "
            "model and is not a confirmed agricultural diagnosis."
        )


# ==========================================
# DEFAULT SCREEN
# ==========================================

else:

    st.markdown("""
    <div class="info-card">
        <h3>🌿 Begin Plant Health Analysis</h3>
        <p>
            Upload a clear plant leaf image to begin.
            The trained deep learning model will analyze
            the image and display the predicted class,
            confidence score and recommended actions.
        </p>
    </div>
    """, unsafe_allow_html=True)


