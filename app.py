import os
import streamlit as st
import numpy as np
import pandas as pd
import pickle
import base64
import plotly.express as px


# Function to create a download link for a DataFrame as a CSV file
def get_binary_file_downloader_html(df):
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="predictions.csv">Download Predictions CSV</a>'
    return href

st.title("Heart Disease Predictor")

# Create tabs
tab1, tab2, tab3 = st.tabs(['Predict','Bulk Predict','Model Information'])

# ----------------------- TAB 1: Single Prediction -----------------------
with tab1:
    st.header("Predict Heart Disease for a Single Patient")

    # User Inputs
    age = st.number_input("Age")
    sex = st.selectbox("Sex", ["Male", "Female"])
    chest_pain = st.selectbox("Chest Pain Type", ["Typical Angina", "Atypical Angina", "Non-Anginal Pain", "Asymptomatic"])
    resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", min_value=0, max_value=300)
    cholesterol = st.number_input("Serum Cholesterol (mg/dl)", min_value=0)
    fasting_bs = st.selectbox("Fasting Blood Sugar", ["<= 120 mg/dl", "> 120 mg/dl"])
    resting_ecg = st.selectbox("Resting ECG Results", ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"])
    max_hr = st.number_input("Maximum Heart Rate Achieved", min_value=60, max_value=202)
    exercise_angina = st.selectbox("Exercise-Induced Angina", ["Yes", "No"])
    oldpeak = st.number_input("Oldpeak (ST Depression)", min_value=0.0, max_value=10.0)
    st_slope = st.selectbox("Slope of Peak Exercise ST Segment", ["Upsloping", "Flat", "Downsloping"])

    # Convert categorical inputs to numeric
    sex = 0 if sex == "Male" else 1
    chest_pain = ["Atypical Angina", "Non-Anginal Pain", "Asymptomatic", "Typical Angina"].index(chest_pain)
    fasting_bs = 1 if fasting_bs == "> 120 mg/dl" else 0
    resting_ecg = ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"].index(resting_ecg)
    exercise_angina = 1 if exercise_angina == "Yes" else 0
    st_slope = ["Upsloping", "Flat", "Downsloping"].index(st_slope)

    # Create input DataFrame
    input_data = pd.DataFrame({
        'Age': [age],
        'Sex': [sex],
        'ChestPainType': [chest_pain],
        'RestingBP': [resting_bp],
        'Cholesterol': [cholesterol],
        'FastingBS': [fasting_bs],
        'RestingECG': [resting_ecg],
        'MaxHR': [max_hr],
        'ExerciseAngina': [exercise_angina],
        'Oldpeak': [oldpeak],
        'ST_Slope': [st_slope]
    })

    # Model files and names
    algonames = ["Decision Tree","Logistic Regression","Random Forest","Support Vector Machine"]
    modelnames = ["Ctree.pkl","LogisticR.pkl","rf.pkl","svc.pkl"]

    def predict_heart_disease(data):
        predictions = []
        for modelname in modelnames:
            if not os.path.exists(modelname):
                st.error(f"Model file {modelname} not found!")
                predictions.append([None])
                continue
            with open(modelname,'rb') as f:
                model = pickle.load(f)
                prediction = model.predict(data)
                predictions.append(prediction)
        return predictions

    if st.button("Submit"):
        st.subheader('Results')
        st.markdown('-------------------------------------------')
        result = predict_heart_disease(input_data)

        for i in range(len(algonames)):
            st.subheader(algonames[i])
            if result[i][0] == 0:
                st.write("No heart disease detected.")
            elif result[i][0] == 1:
                st.write("Heart disease detected.")
            else:
                st.write("Prediction not available due to missing model.")
            st.markdown('-------------------------------------------')

# ----------------------- TAB 2: Bulk CSV Prediction -----------------------
with tab2:
    st.header("Bulk Prediction from CSV File")

    st.subheader('Instructions:')
    st.info("""
    1. No NaN values allowed.
    2. Features must be in this order: 
       ('Age', 'Sex', 'ChestPainType', 'RestingBP', 'Cholesterol', 
        'FastingBS', 'RestingECG', 'MaxHR', 'ExerciseAngina', 'Oldpeak', 'ST_Slope').
    3. Check column names and spelling.
    4. Value conventions: 
       - Sex: 0=Male, 1=Female
       - ChestPainType: 3=Typical Angina, 0=Atypical, 1=Non-Anginal, 2=Asymptomatic
       - FastingBS: 1 if >120 mg/dl, else 0
       - RestingECG: 0=Normal, 1=ST-T Abnormality, 2=LV Hypertrophy
       - ExerciseAngina: 1=Yes, 0=No
       - ST_Slope: 0=Upsloping, 1=Flat, 2=Downsloping
    """)

    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

    if uploaded_file is not None:
        input_data = pd.read_csv(uploaded_file)
        expected_columns = ['Age', 'Sex', 'ChestPainType', 'RestingBP', 'Cholesterol', 
                            'FastingBS', 'RestingECG', 'MaxHR', 'ExerciseAngina', 'Oldpeak', 'ST_Slope']

        if set(expected_columns).issubset(input_data.columns):
            model_path = 'LogisticR.pkl'
            if not os.path.exists(model_path):
                st.error(f"Model file {model_path} not found!")
            else:
                with open(model_path, 'rb') as f:
                    model = pickle.load(f)
                
                input_data['Prediction LR'] = ''
                for i in range(len(input_data)):
                    arr = input_data[expected_columns].iloc[i].values
                    input_data.at[i, 'Prediction LR'] = model.predict([arr])[0]

                # Save predictions CSV
                input_data.to_csv('PredictedHeartLR.csv', index=False)

                st.subheader("Predictions:")
                st.write(input_data)
                st.markdown(get_binary_file_downloader_html(input_data), unsafe_allow_html=True)
        else:
            st.warning("Please make sure the uploaded CSV file has the correct columns.")
    else:
        st.info("Upload a CSV file to get predictions.")

# ----------------------- TAB 3: Model Information -----------------------
with tab3:
    st.header("Model Accuracy Information")

    data = {
        "Decision Tree": 80.97,
        "Logistic Regression": 85.86,
        "Random Forest": 84.23,
        "Support Vector Machine": 84.22
    }

    Models = list(data.keys())
    Accuracies = list(data.values())
    df = pd.DataFrame(list(zip(Models, Accuracies)), columns=['Models', 'Accuracies'])

    fig = px.bar(df, x='Models', y='Accuracies', text='Accuracies', color='Models')
    fig.update_layout(yaxis_title='Accuracy (%)', xaxis_title='Model', title='Model Accuracies')

    st.plotly_chart(fig)