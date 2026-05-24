import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeRegressor
from sklearn.tree import plot_tree

# Title
st.title("Boston Housing Prediction using Decision Tree")

# Load Dataset
df = pd.read_csv("BostonHousing.csv")

# Show Dataset
st.subheader("Dataset")
st.write(df.head())

# Features and Target
feature = df[['crim','zn','indus','chas','nox','age']]
Target = df['medv']

# Create Model
DT = DecisionTreeRegressor(max_depth=3)

# Train Model
DT.fit(feature, Target)

# Model Score
st.subheader("Model Score")
st.write(DT.score(feature, Target))

# User Inputs
st.subheader("Enter Input Values")

cr = st.number_input("Enter crime rate", value=0.05)
zn = st.number_input("Enter zn value", value=18.0)
ind = st.number_input("Enter indus value", value=2.31)
ch = st.number_input("Enter chas value (0 or 1)", value=0)
nx = st.number_input("Enter nox value", value=0.538)
ag = st.number_input("Enter age value", value=65.0)

# Prediction Button
if st.button("Predict House Price"):

    pred = DT.predict([[cr, zn, ind, ch, nx, ag]])

    st.success(f"Predicted House Price: {pred[0]}")

# Decision Tree Diagram
st.subheader("Decision Tree Diagram")

fig, ax = plt.subplots(figsize=(15,10))

plot_tree(
    DT,
    feature_names=['crim','zn','indus',
                   'chas','nox','age'],
    filled=True,
    ax=ax
)

st.pyplot(fig)
