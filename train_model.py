import pandas as pd
import numpy as np
import pickle

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# -----------------------------
# 1. Load dataset
# -----------------------------
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["target"] = data.target

# -----------------------------
# 2. Select top correlated features
# -----------------------------
correlations = df.corr()["target"].abs().sort_values(ascending=False)
top_features = correlations.index[1:5].tolist()  # top 4 features

X = df[top_features]
y = df["target"]

print("Selected features:", top_features)

# -----------------------------
# 3. Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 4. Build pipeline
# -----------------------------
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])

# -----------------------------
# 5. Train model
# -----------------------------
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)
print(f"Model accuracy: {accuracy:.2f}")

# -----------------------------
# 6. Save model
# -----------------------------
with open("model.pkl", "wb") as f:
    pickle.dump((model, top_features), f)

print("Model saved as model.pkl")
