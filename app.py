import streamlit as st
import numpy as np
import pickle


@st.cache_resource
def load_model():
    with open('rfc_model.pkl', 'rb') as file:
         model = pickle.load(file)
    return model


def preprocess_input(Education,JoiningYear,City,PaymentTier,Age,Gender,EverBenched,ExperienceInCurrentDomain):
    education_encoded={"Bachelors":0,"Masters":1,"Phd":2}[Education]
    city_encoded={"Bangalore":0,"New Delhi":1,"Pune":2}[City]
    gender_encoded={"Male":0,"Female":1}[Gender]
    benched_encoded={"No":0,"Yes":1}[EverBenched]

    features = np.array([[gender_encoded,
                          city_encoded,
                          education_encoded,
                          benched_encoded,
                          JoiningYear,
                          PaymentTier,
                          Age,
                          ExperienceInCurrentDomain]])
    return features

st.title("Employee Leave Prediction System")
model=load_model()
col1, col2 = st.columns(2)
with col1:
    Education = st.selectbox("Education Level", options=["Bachelors", "Masters", "Phd"])
    JoiningYear = st.slider("Joining Year", min_value=2012, max_value=2018, value=2015)
    City = st.selectbox("City",options= ["Bangalore", "New Delhi", "Pune"])
    PaymentTier = st.selectbox("Payment Tier",options= [1, 2, 3],help="Employee Payment Tier ( 1=highest, 3=lowest )")


with col2:
    Age = st.slider("Age", min_value=20, max_value=60, value=30)    
    Gender = st.selectbox("Gender", options=["Male", "Female"])
    EverBenched = st.selectbox("Ever Benched", options=["No", "Yes"])
    ExperienceInCurrentDomain = st.slider("Experience In Current Domain", min_value=0, max_value=10, value=2)

if st.button("Predict Leave probability"):
    input_feature = preprocess_input(Education,JoiningYear,City,PaymentTier,Age,Gender,EverBenched,ExperienceInCurrentDomain)
    prediction = model.predict(input_feature)[0]

    if prediction == 1:
        st.error("The Employee is likely to Leave the Company.")
    else:
        st.success("The Employee is likely to Stay in the Company.")