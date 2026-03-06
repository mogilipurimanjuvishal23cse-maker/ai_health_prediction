#!/usr/bin/env python3
import joblib
import pandas as pd
import numpy as np

print("🩺 HEALTH RISK PREDICTOR - 94.8% ACCURACY")
print("=" * 55)

model = joblib.load('models/healthriskmodel.pkl')
scaler = joblib.load('models/scaler.pkl')
feature_cols = joblib.load('models/featurecolumns.pkl')
gender_encoder = joblib.load('models/genderencoder.pkl')

def safe_gender(gender_input):
    gender = str(gender_input).strip().title()
    return 0 if gender not in ['Male', 'Female'] else gender_encoder.transform([gender])[0]

print("\n📊 ENTER HEALTH DATA")
data = {}
data['Glucose'] = float(input("Glucose (100): ") or 100)
data['BloodPressure'] = float(input("Blood Pressure (80): ") or 80)
data['SkinThickness'] = float(input("Skin Thickness (20): ") or 20)
data['Insulin'] = float(input("Insulin (0): ") or 0)
data['BMI'] = float(input("BMI (25.0): ") or 25.0)
data['DiabetesPedigreeFunction'] = float(input("Diabetes Pedigree (0.5): ") or 0.5)
data['Age'] = float(input("Age (30): ") or 30)

gender = input("Gender (Male/Female): ") or "Male"
data['Gender'] = safe_gender(gender)
data['Pregnancies'] = float(input("Pregnancies (0): ") or 0) if data['Gender'] == 1 else 0

print("\n🤒 SYMPTOMS (y/n):")
symptoms = ['Fever', 'Cold', 'Cough', 'Fatigue', 'Headache']
data['SymptomCount'] = sum(1 for s in symptoms if input(f"{s}? ").lower() in ['y','yes','1'])
data['BMIAge'] = data['BMI'] * data['Age']

# Predict (94.8% model)
input_df = pd.DataFrame([data]).reindex(columns=feature_cols, fill_value=0)
num_cols = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI','DiabetesPedigreeFunction','Age','SymptomCount','BMIAge','Pregnancies']
input_df[num_cols] = scaler.transform(input_df[num_cols])

pred = model.predict(input_df)[0]
conf = model.predict_proba(input_df)[0].max() * 100
risk_num = int(pred)

if data['SymptomCount'] >= 3 and risk_num == 0:
    risk_num = 1
    print("🔄 3+ symptoms → Moderate override")

risks = ['🟢 LOW', '🟡 MODERATE', '🔴 HIGH']
print("\n" + "="*55)
print(f"{risks[risk_num]} RISK")
print(f"Confidence: {conf:.1f}% (94.8% model)")
print(f"Score: {risk_num}/2 | Symptoms: {data['SymptomCount']}/5")
print(f"Glucose: {data['Glucose']:.0f} | BMI: {data['BMI']:.1f}")
