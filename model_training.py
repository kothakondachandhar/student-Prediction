
import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# --------------------------------
# STEP 1: Load Dataset
# --------------------------------

data = pd.read_csv("data.csv")

print("Dataset Loaded Successfully!")
print(data.head())

# --------------------------------
# STEP 2: Separate Input and Output
# --------------------------------

X = data[[
    "Attendance_Percentage",
    "Study_Hours_Per_Day",
    "Practice_Papers"
]]

y = data["Result"].map({
    "Pass": 1,
    "Fail": 0
})

# --------------------------------
# STEP 3: Split Dataset
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# --------------------------------
# STEP 4: Create Logistic Regression
# --------------------------------

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(random_state=42)
)

# --------------------------------
# STEP 5: Train the Model
# --------------------------------

model.fit(X_train, y_train)

print("\nModel Training Completed!")

# --------------------------------
# STEP 6: Evaluate Model
# --------------------------------

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Evaluation")
print("-------------------------")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    target_names=["Fail", "Pass"]
))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# --------------------------------
# STEP 7: Train Final Model
# --------------------------------

model.fit(X, y)

print("\nFinal Model Training Completed!")

# --------------------------------
# STEP 8: Save Model as Pickle File
# --------------------------------

with open("student_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("\nModel Saved Successfully!")
print("File Name: student_model.pkl")

# --------------------------------
# END
# --------------------------------

print("\nStudent Pass/Fail Prediction Model Created!")
