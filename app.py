import streamlit as st
import tensorflow as tf
import numpy as np
import joblib
import os
import gdown
from PIL import Image

MODEL_PATH = "mask_model.h5"
LABEL_PATH = "labels.pkl"

# Download model if not exists
if not os.path.exists(MODEL_PATH):
    url = "https://drive.google.com/uc?id=15bpAFolSNjnLRHVTvG6-2MejMHvI7mth"
    gdown.download(url, MODEL_PATH, quiet=False)

model = tf.keras.models.load_model(MODEL_PATH)
class_names = joblib.load(LABEL_PATH)

IMG_SIZE = 100

st.title("😷 Face Mask Detection App")

uploaded_file = st.file_uploader("Upload an image", type=["jpg","png","jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file).resize((IMG_SIZE, IMG_SIZE))
    st.image(image, caption="Uploaded Image", use_column_width=True)

    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    predicted_class = class_names[np.argmax(prediction)]

    st.success(f"Prediction: {predicted_class}")
