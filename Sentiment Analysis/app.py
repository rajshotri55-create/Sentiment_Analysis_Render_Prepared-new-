# STEP 1: IMPORT LIBRARIES

from flask import Flask, render_template, request

import joblib
import re
import nltk
import os

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


# STEP 2: CREATE FLASK APP

app = Flask(__name__)
# PROJECT BASE DIRECTORY

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# STEP 3: LOAD TRAINED MODEL
model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
vectorizer = joblib.load(os.path.join(BASE_DIR, "vectorizer.pkl"))

# STEP 4: STOPWORDS AND STEMMING SETUP

nltk.download("stopwords", quiet=True)
nltk.download("punkt_tab", quiet=True)

stop_words = set(stopwords.words("english"))

stop_words = stop_words - {"not", "no", "nor", "very"}

stemmer = PorterStemmer()

# STEP 5: TEXT CLEANING FUNCTION

def clean_text(text):

    text = text.lower()

    # Remove punctuation
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)

    # Remove numbers
    text = re.sub(r'[0-9]', '', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    # Tokenization
    tokens = nltk.word_tokenize(text)

    # Remove stopwords
    tokens = [
        token for token in tokens
        if token not in stop_words
    ]

    # Stemming
    tokens = [
        stemmer.stem(token) for token in tokens
    ]

    return " ".join(tokens)


# STEP 6: FLASK ROUTE

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    review = ""
    error = None

    if request.method == "POST":

        review = request.form.get("review", "")

        # CLEAN REVIEW
        cleaned_review = clean_text(review)

        # CHECK EMPTY CLEANED REVIEW
        if not cleaned_review:

            error = "Please enter a review containing meaningful words."

        else:

            # CONVERT REVIEW INTO TF-IDF
            review_vector = vectorizer.transform([cleaned_review])

            # PREDICT SENTIMENT
            prediction = model.predict(review_vector)[0]

            print("Original Review:", review)
            print("Cleaned Review:", cleaned_review)
            print("Predicted Sentiment:", prediction)

    return render_template(
        "index.html",
        prediction=prediction,
        review=review,
        error=error
    )


# STEP 7: RUN FLASK APP

if __name__ == "__main__":

    app.run(debug=True)
