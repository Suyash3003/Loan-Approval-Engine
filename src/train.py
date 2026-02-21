# ==========================================
# Loan Approval ML Project - Model Training
# ==========================================

import numpy as np
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# ------------------------------------------
# 1. Load processed data
# ------------------------------------------

X_train = np.load("../models/X_train.npy")
X_test = np.load("../models/X_test.npy")
y_train = np.load("../models/y_train.npy")
y_test = np.load("../models/y_test.npy")

print("✅ Data Loaded")


# ------------------------------------------
# 2. Define models
# ------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(n_estimators=200)
}


best_model = None
best_score = 0


# ------------------------------------------
# 3. Train & Evaluate
# ------------------------------------------

for name, model in models.items():

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)

    print("\n===========================")
    print(name)
    print("Accuracy:", acc)
    print(confusion_matrix(y_test, preds))
    print(classification_report(y_test, preds))

    if acc > best_score:
        best_score = acc
        best_model = model


# ------------------------------------------
# 4. Save best model
# ------------------------------------------

joblib.dump(best_model, "../models/best_model.pkl")

print("\n🏆 Best Accuracy:", best_score)
print("✅ Best model saved as models/best_model.pkl")
