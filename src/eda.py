# ==========================================
# Loan Approval ML Project - EDA Script
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------------------
# 1. Load Dataset
# ------------------------------------------

DATA_PATH = "../data/loan_data.csv"

df = pd.read_csv(DATA_PATH)

print("\n✅ Dataset Loaded Successfully\n")

# ------------------------------------------
# 2. Basic Info
# ------------------------------------------

print("Shape of dataset:", df.shape)
print("\nColumns:\n", df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nFirst 5 rows:")
print(df.head())


# ------------------------------------------
# 3. Missing Values
# ------------------------------------------

print("\nMissing Values Count:")
print(df.isnull().sum())


# ------------------------------------------
# 4. Statistical Summary
# ------------------------------------------

print("\nStatistical Summary:")
print(df.describe())


# ------------------------------------------
# 5. Class Distribution (Target)
# ------------------------------------------

print("\nTarget Distribution:")
print(df['Loan_Status'].value_counts())


# ------------------------------------------
# 6. Simple Visualizations
# ------------------------------------------

sns.countplot(x='Loan_Status', data=df)
plt.title("Loan Approval Distribution")
plt.savefig("../data/loan_status_distribution.png")
plt.close()


# ------------------------------------------
# 7. Correlation Heatmap
# ------------------------------------------

numeric_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(8,6))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("../data/correlation_heatmap.png")
plt.close()


print("\n✅ EDA Completed.")
print("Plots saved inside data/ folder.")
