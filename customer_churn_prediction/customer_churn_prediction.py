import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
import joblib

# ==========================================
# 1. Loading data
# ==========================================

df = pd.read_csv("customer-data.csv")

# ==========================================
# 2. Data Cleaning
# ==========================================

df_clean = df.copy()

# We'll remove the ID column,,
# which is not useful for predicting churn.
df_clean = df_clean.drop(columns=["customerID"])

# Convert the “TotalCharges” from text to numbers.
# Invalid values will be converted to NaN..
df_clean["TotalCharges"] = pd.to_numeric(
    df_clean["TotalCharges"],
    errors="coerce"
)

# Remove the rows with a missing TotalCharges value.
df_clean = df_clean.dropna(subset=["TotalCharges"])

# ==========================================
# 3. Separation of features (X) and the target (y)
# ==========================================

# X contains customer attributes.
X = df_clean.drop(columns=["Churn"])

# y contains the target variable:
# 0 = the customer stays
# 1 = the customer leaves
y = df_clean["Churn"].map({
    "No": 0,
    "Yes": 1
})

# ==========================================
# 4. Splitting Data into Training and Test Sets
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==========================================
# 5. Data Preprocessing
# ==========================================

# Group the columns by data type.
numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

# Scale the numerical values.
# Encode the categorical values using OneHotEncoder.
preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            numerical_features
        ),
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore",
                drop="first"
            ),
            categorical_features
        )
    ]
)

# ==========================================
# 6. A) Create and train Random Forest
# ==========================================

# model = Pipeline(
#     steps=[
#         ("preprocessor", preprocessor),
#         (
#             "classifier",
#             RandomForestClassifier(
#                 n_estimators=100,
#                 random_state=42
#             )
#         )
#     ]
# )

# ==========================================
# 6. B) Create and train Logistic Regression
# ==========================================
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ]
)

# The model learns the relationships between features and churn.
model.fit(X_train, y_train)

# ==========================================
# 7. Prediction
# ==========================================

# Predict churn for the test data,
# which the model did not see during training.
y_pred = model.predict(X_test)

# ==========================================
# 8. Model Evaluation
# ==========================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("Accuracy:", round(accuracy, 3))
print("Precision:", round(precision, 3))
print("Recall:", round(recall, 3))
print("F1 Score:", round(f1, 3))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ==========================================
# 9. Saving the trained model
# ==========================================

joblib.dump(model, "churn_model.pkl")

print("The model was successfully trained!")
