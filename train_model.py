import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pickle

# STEP 1: Load data
df = pd.read_csv("diabetes.csv")

print("First rows:\n", df.head())

# STEP 2: Define target
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# STEP 3: Data Cleaning
cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

for col in cols:
    df[col] = df[col].replace(0, df[col].median())

# STEP 4: Visualization
df["Outcome"].value_counts().plot(kind="bar")
plt.title("Target Distribution")
plt.show()

sns.heatmap(df.corr(), annot=True)
plt.title("Correlation Heatmap")
plt.show()

# STEP 5: Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# STEP 6: Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# STEP 7: Train models
lr = LogisticRegression(max_iter=1000)
rf = RandomForestClassifier()

lr.fit(X_train, y_train)
rf.fit(X_train, y_train)

# STEP 8: Evaluate
for name, model in {"LR": lr, "RF": rf}.items():
    preds = model.predict(X_test)
    print(name, "Accuracy:", accuracy_score(y_test, preds))

# STEP 9: Save best model
pickle.dump(rf, open("model.pkl", "wb"))

print("Model saved as model.pkl")