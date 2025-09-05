import streamlit as st
import joblib
import numpy as np

# Load model
with open("churn_25_model.pkl", "rb") as f:
    model = joblib.load(f)


st.markdown("<h1 style='text-align: center; color: #1E90FF;'>📊 Customer Churn Prediction App</h1>", unsafe_allow_html=True)
st.subheader("Predict whether a customer will churn or stay based on their profile and service usage.")



# example inputs

tenure=st.slider("Tenure (Months)",0,72,32)
MonthlyCharges=st.slider("Monthly Charges",18,118,64)
TotalCharges =st.slider("Total Charges",18,8684,2283)         
gender_Male=st.selectbox("Gender('1' for Male,'0' for Female)",[1,0])
SeniorCitizen_Yes=st.selectbox("Senior Citizen",[1,0])
Partner_Yes=st.selectbox("Partner ('1' if Married ,'0' if not married)",[1,0])
Dependents_Yes=st.selectbox("Dependent ",[1,0])
PhoneService_Yes=st.selectbox("Phone service",[1,0])
MultipleLines_Yes=st.selectbox("Multiple Lines",[1,0])
InternetService_Fiber_optic =st.selectbox("Internet Fiber optic service",[1,0])
InternetService_No=st.selectbox("Internet Service not using",[1,0])
OnlineSecurity_Yes=st.selectbox("Online security services",[1,0])
OnlineBackup_Yes=st.selectbox("Online Backup services",[1,0])
DeviceProtection_Yes =st.selectbox("Device protection services",[1,0])     
TechSupport_Yes=st.selectbox("Technical Support services",[1,0])
StreamingTV_Yes=st.selectbox("Streaming tv services",[1,0])
StreamingMovies_Yes=st.selectbox("Streaming Movies services",[1,0])
Contract_One_year=st.selectbox("One year Contract",[1,0])
Contract_Two_year =st.selectbox("More than One year Contract",[1,0])                        
PaperlessBilling_Yes=st.selectbox("Paperless Billing",[1,0])
PaymentMethod_Credit_card =st.selectbox("Payment using Credit card",[1,0])
PaymentMethod_Electronic_check=st.selectbox("Payment using Electronic cheque",[1,0])
PaymentMethod_Mailed_check=st.selectbox("Payment using Mailed cheque",[1,0])             


features = np.array([[ 
    tenure,
    MonthlyCharges,
    TotalCharges,
    gender_Male,
    SeniorCitizen_Yes,
    Partner_Yes,
    Dependents_Yes,
    PhoneService_Yes,
    MultipleLines_Yes,
    InternetService_Fiber_optic,
    InternetService_No,
    OnlineSecurity_Yes,
    OnlineBackup_Yes,
    DeviceProtection_Yes,
    TechSupport_Yes,
    StreamingTV_Yes,
    StreamingMovies_Yes,
    Contract_One_year,
    Contract_Two_year,
    PaperlessBilling_Yes,
    PaymentMethod_Credit_card,
    PaymentMethod_Electronic_check,
    PaymentMethod_Mailed_check
]])


if st.button("Predict"):
    prediction = model.predict(features)[0]
    if prediction == 1:
        st.error("⚠️ This customer is likely to churn")
    else:
        st.success("✅ This customer is likely to stay")


proba = model.predict_proba(features)[0][1] * 100

st.metric(label="Churn Probability", value=f"{proba:.2f}%")

