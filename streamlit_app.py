import streamlit as st
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

# Load the trained model
model = tf.keras.models.load_model('waste_classifier_model.h5')
class_names = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

def predict(img):
    img = img.resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    prediction = model.predict(img_array)[0]
    predicted_class = class_names[np.argmax(prediction)]
    confidence = float(np.max(prediction)) * 100
    return predicted_class, confidence, prediction

# Streamlit UI
st.title(" Waste Classification")
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", use_column_width=True)

    pred_class, conf, probs = predict(img)
    st.subheader(f"Predicted Class: {pred_class}")
    st.write(f"Confidence: {conf:.2f}%")
    st.write("Class Probabilities:")
    st.json({c: round(p * 100, 2) for c, p in zip(class_names, probs)})
