import streamlit as st
import joblib
import pandas as pd

model = joblib.load('model.pkl')
feature_cols = joblib.load('feature_cols.pkl')

st.title("Candidate Match Predictor")
st.write("Enter candidate details to predict hiring likelihood")

experience = st.number_input("Years of Experience", min_value=0, max_value=40, value=2)
salary = st.number_input("Salary Expectation ($)", min_value=0, max_value=300000, value=60000)
projects = st.number_input("Number of Projects Completed", min_value=0, max_value=30, value=3)
skills_count = st.number_input("Number of Skills Listed", min_value=0, max_value=30, value=3)
has_cert = st.selectbox("Has Certification?", ["Yes", "No"])
education = st.selectbox("Education", ["B.Sc", "B.Tech", "M.Tech", "MBA", "PhD"])
job_role = st.selectbox("Job Role", ["AI Researcher", "Cybersecurity Analyst", "Data Scientist", "Software Engineer"])

if st.button("Predict"):
    education_order = ['B.Sc', 'B.Tech', 'M.Tech', 'MBA', 'PhD']
    education_encoded = education_order.index(education)

    input_dict = {
        'Experience (Years)': experience,
        'Salary Expectation ($)': salary,
        'Projects Count': projects,
        'Skills_Count': skills_count,
        'Has_Certification': 1 if has_cert == "Yes" else 0,
        'Education_encoded': education_encoded,
        'Job Role_Cybersecurity Analyst': 1 if job_role == "Cybersecurity Analyst" else 0,
        'Job Role_Data Scientist': 1 if job_role == "Data Scientist" else 0,
        'Job Role_Software Engineer': 1 if job_role == "Software Engineer" else 0,
    }

    input_df = pd.DataFrame([input_dict])[feature_cols]  # ensures correct column order
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    if prediction == 1:
        st.success(f"Prediction: Hire (confidence: {probability:.1%})")
    else:
        st.error(f"Prediction: Reject (confidence: {1-probability:.1%})")