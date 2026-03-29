import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

# Dataset
data = {
    "skills": [
        "python machine learning tensorflow",
        "java spring backend api",
        "marketing sales communication",
        "data analysis pandas numpy"
    ],
    "role": [
        "AI Engineer",
        "Backend Developer",
        "Marketing",
        "Data Analyst"
    ]
}

df = pd.DataFrame(data)

# Convert text → numbers
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["skills"])
y = df["role"]

# Train model
model = LogisticRegression()
model.fit(X, y)

# Save model
joblib.dump(model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("Model and vectorizer saved ✅")
