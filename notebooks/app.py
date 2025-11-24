
import cv2
from tensorflow.keras.applications.vgg16 import preprocess_input
import streamlit as st
import tensorflow as tf
import numpy as np
import base64
from PIL import Image
from pyngrok import ngrok
from pathlib import Path

MODEL_PATH = Path("D:/computerVision_ImageClassification_Project/models/vgg16_transfer_model_91.h5")
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    return model


def apply_CLAHE_filter(image):
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l = clahe.apply(l)
    lab = cv2.merge((l,a,b))
    img = cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)
    return img


def apply_bilateral_filter(image):
    img = cv2.bilateralFilter(image, d=9, sigmaColor=75, sigmaSpace=75)
    return img


def set_background_image(image_path):
    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    st.markdown(
        f'''
        <style>
        .stApp {{
            background-image: url("data:image/png;base64,{encoded}");
            background-size: cover;
            background-position: center;
        }}
        </style>
        ''',
        unsafe_allow_html=True
    )


class_names = ["building", "forest", "glacier", "mountain", "sea", "street"]
IMAGE_SIZE = (224,224)
model = load_model()


image_path = "D:/computerVision_ImageClassification_Project/notebooks/background_image.jpg"
set_background_image(image_path)

st.markdown(
    '''
    <style>
    .stApp h1, .stApp h2, .stApp h3, .stApp p, .stButton, .stFileUpload {
        text-align: center;
        margin-left: 0px;
        color: rgb(255, 255, 255);
    }

    .css-18e3th9 { 
        padding-left: 2rem;
        padding-right: 2rem;
    }
    </style>
    ''',
    unsafe_allow_html=True
)

st.set_page_config(page_title="Image Classification", layout="wide")
st.title("🏞️ Image Classification App")
st.write("Upload an image and the model will classify it as one of the following:")
st.write(", ".join(class_names))

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    pil_image = Image.open(uploaded_file).convert("RGB")
    st.image(pil_image, caption="Uploaded Image", width = 600)

    img = np.array(pil_image)

    img = cv2.resize(img, IMAGE_SIZE)

    img = apply_bilateral_filter(img)
    img = apply_CLAHE_filter(img)

    img = preprocess_input(img)

    img_batch = np.expand_dims(img, axis=0)

    prediction = model.predict(img_batch)[0]
    predicted_class = class_names[np.argmax(prediction)]
    confidence = np.max(prediction)

    st.write("### Prediction:")
    st.write(f"**{predicted_class.capitalize()}** ({confidence*100:.2f}% confidence)")

