import streamlit as st
import pickle

# Load model
DT = pickle.load(open("model.pkl", "rb"))

# Title
st.title("Boston House Price Prediction")

# User Inputs
cr = st.number_input("Enter crime rate", value=0.05)
zn = st.number_input("Enter zn value", value=18.0)
ind = st.number_input("Enter indus value", value=2.31)
ch = st.number_input("Enter chas value (0 or 1)", value=0)
nx = st.number_input("Enter nox value", value=0.538)
ag = st.number_input("Enter age value", value=65.0)

# Prediction
if st.button("Predict House Price"):

    pred = DT.predict([[cr, zn, ind, ch, nx, ag]])

    st.success(f"Predicted House Price: {pred[0]}")
