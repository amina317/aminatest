import pandas as pd
from flask import Flask, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

app = Flask(__name__)

# 1. Chargement des données [cite: 14, 15]
df = pd.read_csv("emails_dataset.csv")

# 2. Prétraitement et Entraînement [cite: 20, 21]
# TF-IDF transforme le texte en nombres pour le modèle [cite: 24]
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["email"])
y = df["label"]

# Utilisation de l'apprentissage supervisé (Naive Bayes) [cite: 23]
model = MultinomialNB()
model.fit(X, y)

# 3. Création de l'API [cite: 26, 27]
@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    text = data["email"]
    vector = vectorizer.transform([text])
    prediction = model.predict(vector)
    return jsonify({"classe": prediction[0]})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)