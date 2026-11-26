# ==========================================
# 1. Loading a Saved Model
# ==========================================

import joblib
import pandas as pd

model = joblib.load("churn_model.pkl")

print("Model bol úspešne načítaný!")


# ==========================================
# 2. Creating a New Customer
# ==========================================

new_customer = pd.DataFrame([{
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 5,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 89.50,
    "TotalCharges": 450.00
}])


# ==========================================
# 3. Prediction
# ==========================================

prediction = model.predict(new_customer)

if prediction[0] == 1:
    print("Prediction: The customer is likely to leave.")
else:
    print("Prediction: The customer is likely to stay.")


# ==========================================
# 4. Probability of leaving
# ==========================================

probability = model.predict_proba(new_customer)[0][1]

print(f"Pravdepodobnosť odchodu: {probability:.2%}")