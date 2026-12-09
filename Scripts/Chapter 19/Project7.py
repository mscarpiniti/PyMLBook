# -*- coding: utf-8 -*-
"""
This example extends the SMS spam-detection project by deploying the trained
text-classification pipeline through a simple Flask web application.
The user can submit a message through an HTML form, obtain a spam/ham prediction
and probability, and store prediction information for basic logging and monitoring.

Created on Thu Jul 23 18:42:09 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

from pathlib import Path
import sqlite3

from flask import Flask, render_template, request
from joblib import load

app = Flask(__name__)

MODEL_PATH = Path("../data/saved/spam_pipeline.joblib")
DATABASE_PATH = Path("../data/emails.sqlite")

model = load(MODEL_PATH)


def initialise_database():
    with sqlite3.connect(DATABASE_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                predicted_label INTEGER NOT NULL,
                probability REAL NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)


def log_prediction(
    text,
    predicted_label,
    probability
):
    with sqlite3.connect(DATABASE_PATH) as conn:
        conn.execute(
            """
            INSERT INTO predictions
                (text, predicted_label, probability)
            VALUES (?, ?, ?)
            """,
            (
                text,
                predicted_label,
                probability
            )
        )


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("emailform.html")

    text = request.form.get("emailtext", "").strip()

    if not text:
        return render_template("emailform.html", error="Please enter a message.")

    predicted_label = int(model.predict([text])[0])

    probability = float(model.predict_proba([text])[0, 1])

    log_prediction(text, predicted_label, probability)

    return render_template(
        "results.html",
        content=text,
        prediction=("spam" if predicted_label == 1 else "ham"),
        probability=100 * probability
    )



if __name__ == "__main__":
    initialise_database()
    app.run(debug=False)
