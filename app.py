import streamlit as st
import numpy as np
import joblib

# Load trained model
model = joblib.load("decision_tree_iris_model.pkl")

# Page configuration
st.set_page_config(
    page_title="Iris Flower Prediction",
    page_icon="🌸"
)

# Title
st.title("🌸 Iris Flower Prediction App")

st.write("Enter flower measurements to predict its species.")

# Input sliders
sepal_length = st.slider("Sepal Length", 4.0, 8.0, 5.1)
sepal_width = st.slider("Sepal Width", 2.0, 4.5, 3.5)

petal_length = st.slider("Petal Length", 1.0, 7.0, 1.4)
petal_width = st.slider("Petal Width", 0.1, 2.5, 0.2)

# Prediction button
if st.button("Predict Flower"):

    input_data = np.array([[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]])

    prediction = model.predict(input_data)

    flower_names = [
        "Setosa",
        "Versicolor",
        "Virginica"
    ]

    result = flower_names[prediction[0]]

    st.success(f"Predicted Flower: {result}")

    st.balloons()