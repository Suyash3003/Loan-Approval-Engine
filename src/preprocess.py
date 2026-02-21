# ==========================================
# Loan Approval ML Project - Preprocessing
# ==========================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib


# ------------------------------------------
# 1. Load Dataset
# ------------------------------------------

DATA_PATH = "../data/loan_data.csv"
df = pd.read_csv(DATA_PATH)

print("\n✅ Dataset Loaded")


# ------------------------------------------
# 2. Drop useless columns
# ------------------------------------------

df.drop("Loan_ID", axis=1, inplace=True)


# ------------------------------------------
# 3. Handle Missing Values
# ------------------------------------------

# categorical → mode
cat_cols = ["Gender", "Married", "Dependents", "Self_Employed"]

for col in cat_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

# numeric → median
num_cols = ["LoanAmount", "Loan_Amount_Term", "Credit_History"]

for col in num_cols:
    df[col].fillna(df[col].median(), inplace=True)


print("\nMissing values after cleaning:")
print(df.isnull().sum())


# ------------------------------------------
# 4. Encode categorical columns
# ------------------------------------------

le = LabelEncoder()

for col in df.select_dtypes(include="object").columns:
    df[col] = le.fit_transform(df[col])


print("\nCategorical encoding done")


# ------------------------------------------
# 5. Split features & target
# ------------------------------------------

X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]


# ------------------------------------------
# 6. Train Test Split
# ------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("\nTrain shape:", X_train.shape)
print("Test shape:", X_test.shape)


# ------------------------------------------
# 7. Scaling
# ------------------------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# ------------------------------------------
# 8. Save processed data + scaler
# ------------------------------------------

joblib.dump(scaler, "../models/scaler.pkl")

np.save("../models/X_train.npy", X_train)
np.save("../models/X_test.npy", X_test)
np.save("../models/y_train.npy", y_train)
np.save("../models/y_test.npy", y_test)


print("\n✅ Preprocessing completed")
print("Files saved inside models/")
