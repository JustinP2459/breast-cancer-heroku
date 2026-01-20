import pickle
import numpy as np
from flask import Flask, render_template, request

app = Flask(__name__)

# Load model and features
with open("model.pkl", "rb") as f:
    model, features = pickle.load(f)

@app.route("/")
def home():
    return render_template("index.html", features=features)

@app.route("/predict", methods=["POST"])
def predict():
    values = [float(request.form[f"f{i}"]) for i in range(len(features))]
    prediction = model.predict([values])[0]
    result = "Malignant" if prediction == 0 else "Benign"
    return render_template("result.html", prediction=result)


if __name__ == "__main__":
    app.run(debug=True)
