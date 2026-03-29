from flask import Flask, request, render_template
import joblib
import numpy as np

# Load model
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Create app
app = Flask(__name__)

# UI route
@app.route("/")
def ui():
    return render_template("index.html")

# Prediction route (UI)
@app.route("/predict-ui", methods=["POST"])
def predict_ui():
    text = request.form["skills"]

    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]
    prob = np.max(model.predict_proba(vec))

    result = f"{pred} ({round(prob * 100, 2)}%)"

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
