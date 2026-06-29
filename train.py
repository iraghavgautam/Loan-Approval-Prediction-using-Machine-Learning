import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

# 1. Load the dataset
data_path = r"c:\Users\gauta\Downloads\loan_approval_data.csv"
df = pd.read_csv(data_path)

# Copy dataset to workspace for self-containment
workspace_data_path = "loan_approval_data.csv"
df.to_csv(workspace_data_path, index=False)
print("Copied dataset to workspace.")

# 2. Impute missing values
categorical_cols = df.select_dtypes(include=["object"]).columns
numerical_cols = df.select_dtypes(include=["float64"]).columns

num_imp = SimpleImputer(strategy="mean")
df[numerical_cols] = num_imp.fit_transform(df[numerical_cols])

cat_imp = SimpleImputer(strategy="most_frequent")
df[categorical_cols] = cat_imp.fit_transform(df[categorical_cols])

# 3. Drop Applicant_ID
df = df.drop("Applicant_ID", axis=1)

# 4. Encoding categorical columns
le_edu = LabelEncoder()
df["Education_Level"] = le_edu.fit_transform(df["Education_Level"])

le_approved = LabelEncoder()
df["Loan_Approved"] = le_approved.fit_transform(df["Loan_Approved"])

# One Hot Encoding
cols_to_ohe = ["Employment_Status", "Marital_Status", "Loan_Purpose", "Property_Area", "Gender", "Employer_Category"]
ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
encoded = ohe.fit_transform(df[cols_to_ohe])

encoded_df = pd.DataFrame(encoded, columns=ohe.get_feature_names_out(cols_to_ohe), index=df.index)
df = pd.concat([df.drop(columns=cols_to_ohe), encoded_df], axis=1)

# 5. Feature Engineering
df["DTI_Ratio_sq"] = df["DTI_Ratio"] ** 2
df["Credit_Score_sq"] = df["Credit_Score"] ** 2
df["Applicant_Income_log"] = np.log1p(df["Applicant_Income"])

# Split into X and y
X = df.drop(columns=["Loan_Approved", "Credit_Score", "DTI_Ratio", "Applicant_Income"])
y = df["Loan_Approved"]

feature_names = list(X.columns)

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train the model
model = LogisticRegression(random_state=42)
model.fit(X_train_scaled, y_train)

# Evaluate model
train_acc = model.score(X_train_scaled, y_train)
test_acc = model.score(X_test_scaled, y_test)
print(f"Training Accuracy: {train_acc:.4f}")
print(f"Testing Accuracy: {test_acc:.4f}")

# Save the models and transformers as pickle files
os.makedirs("models", exist_ok=True)
with open("loan_model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
with open("ohe.pkl", "wb") as f:
    pickle.dump(ohe, f)
with open("le_edu.pkl", "wb") as f:
    pickle.dump(le_edu, f)
with open("feature_names.pkl", "wb") as f:
    pickle.dump(feature_names, f)

print("Saved model, scaler, encoders, and feature names to workspace directory.")
