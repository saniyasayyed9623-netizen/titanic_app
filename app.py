import streamlit as st
import pickle
import numpy as np
import os
# Load trained model
model = pickle.load(open("titanic_model.pkl","rb"))

st.title("Titanic Survival Prediction App")

pclass = st.selectbox("Passenger Class", [1,2,3])
sex = st.selectbox("Gender", ["Male","Female"])
age = st.slider("Age", 1, 80)
sibsp = st.number_input("No. of Siblings/Spouse",0,10)
parch = st.number_input("No. of Parents/Children",0,10)
fare = st.number_input("Fare",0.0,600.0)

sex = 0 if sex=="Male" else 1

if st.button("Predict"):
    input_data = np.array([[pclass, sex, age, sibsp, parch, fare]])
    prediction = model.predict(input_data)
    if prediction == 1:
        st.success("Passenger is Likely to Survive 🙂")
    else:
        st.error("Passenger is Not Likely to Survive ☹️")
