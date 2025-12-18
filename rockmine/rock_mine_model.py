import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

# Load data

df = pd.read_csv("sonar data.csv", header=None)

# Use only one feature, e.g., column 35
X = df[[35]]  # Double brackets to keep it as a DataFrame
y = df[60]    # Label column (either "R" or "M")

# Convert labels to binary: R -> 0, M -> 1
y = y.map({'R': 0, 'M': 1})

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy with one feature (column 35): {accuracy:.2f}")
model = joblib.load('rock_mine_model.pkl')

