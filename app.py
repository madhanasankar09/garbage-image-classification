import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load trained model
model = tf.keras.models.load_model("models/mobilenet_model.h5")

classes = ['cardboard','glass','metal','paper','plastic','trash']

st.title("RecycleVision - Garbage Classification AI")

uploaded_file = st.file_uploader("Upload a garbage image", type=["jpg","png","jpeg"])

if uploaded_file is not None:

    image = Image.open(uploaded_file).resize((224,224))

    st.image(image, caption="Uploaded Image", use_container_width=True)

    img_array = np.array(image)/255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)

    predicted_class = classes[np.argmax(prediction)]

    confidence = np.max(prediction) * 100

    st.success(f"Prediction: {predicted_class}")
    st.write(f"Confidence: {confidence:.2f}%")