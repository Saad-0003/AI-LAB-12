import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

df = pd.DataFrame({
    "sweetness": [2, 3, 3, 4, 4, 5, 3, 4, 6, 7, 7, 8,
                  8, 9, 6, 7, 5, 6, 7, 8, 8, 9, 7, 6],

    "sourness": [9, 8, 7, 8, 7, 6, 9, 6, 3, 2, 3, 2,
                 1, 1, 4, 3, 4, 3, 2, 3, 2, 1, 4, 2],

    "weight_g": [85, 90, 100, 110, 95, 105, 115, 120,
                 140, 150, 155, 160, 170, 180, 135, 145,
                 170, 190, 200, 210, 220, 230, 195, 185],

    "fruit": ["Lemon"] * 8 + ["Orange"] * 8 + ["Apple"] * 8
})

X = df[["sweetness", "sourness", "weight_g"]]
y = df["fruit"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred) * 100

print("Test Accuracy:", round(accuracy, 2), "%")

cm = confusion_matrix(
    y_test, y_pred, labels=["Apple", "Lemon", "Orange"]
)

print("Confusion Matrix:")
print(cm)

os.makedirs("model", exist_ok=True)

joblib.dump(
    {"model": model, "accuracy": accuracy},
    "model/model.joblib"
)

print("Model saved successfully!")
