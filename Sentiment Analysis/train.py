import pandas as pd
import re
import nltk
import joblib
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)


# ==================================
# 1. LOAD DATASET
# ==================================

data = pd.read_csv(
    os.path.join(BASE_DIR, "dataset", "reviews.csv")
)

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)


# ==================================
# 2. TEXT PREPROCESSING SETUP
# ==================================

stop_words = set(stopwords.words("english"))

# KEEP IMPORTANT SENTIMENT WORDS

stop_words = stop_words - {"not", "no", "nor", "very"}

stemmer = PorterStemmer()


# ==================================
# 3. CREATE PREPROCESSING FUNCTION
# ==================================

def clean_text(text):

    text = text.lower()

    # REMOVE PUNCTUATION

    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)

    # REMOVE NUMBERS

    text = re.sub(r'[0-9]', '', text)

    # REMOVE EXTRA SPACES

    text = re.sub(r'\s+', ' ', text).strip()

    # TOKENIZATION

    tokens = nltk.word_tokenize(text)

    # STOPWORD REMOVAL

    tokens = [
        token for token in tokens
        if token not in stop_words
    ]

    # STEMMING

    tokens = [
        stemmer.stem(token) for token in tokens
    ]

    return " ".join(tokens)


# ==================================
# 4. CLEAN DATASET REVIEWS
# ==================================

data["clean_review"] = data["review"].apply(clean_text)

print("\nCleaned Reviews:")
print(data[["review", "clean_review", "sentiment"]])


# ==================================
# 5. SEPARATE FEATURES AND TARGET
# ==================================

X = data["clean_review"]

y = data["sentiment"]


# ==================================
# 6. TRAIN-TEST SPLIT
# ==================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y

)

print("\nTraining data:", len(X_train))
print("Testing data:", len(X_test))


# ==================================
# 7. TF-IDF VECTORIZATION
# ==================================

vectorizer = TfidfVectorizer()

X_train = vectorizer.fit_transform(X_train)

X_test = vectorizer.transform(X_test)

print("\nTF-IDF Training Shape:", X_train.shape)
print("TF-IDF Testing Shape:", X_test.shape)

print("\nVocabulary:")
print(vectorizer.get_feature_names_out())


# ==================================
# 8. CREATE NAIVE BAYES MODEL
# ==================================

model = MultinomialNB()


# ==================================
# 9. TRAIN THE MODEL
# ==================================

model.fit(X_train, y_train)

print("\nModel training completed!")


# ==================================
# 10. PREDICT TEST DATA
# ==================================

y_pred = model.predict(X_test)

print("\nActual Sentiments:")
print(y_test.values)

print("\nPredicted Sentiments:")
print(y_pred)


# ==================================
# 11. CHECK MODEL ACCURACY
# ==================================

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")


# ==================================
# 12. CONFUSION MATRIX
# ==================================

cm = confusion_matrix(

    y_test,
    y_pred,
    labels=["negative", "neutral", "positive"]

)

print("\nConfusion Matrix:")
print(cm)


# ==================================
# 13. CLASSIFICATION REPORT
# ==================================

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=["negative", "neutral", "positive"],
        zero_division=0
    )
)


# ==================================
# 14. SAVE MODEL AND VECTORIZER
# ==================================
joblib.dump(model, os.path.join(BASE_DIR, "model.pkl"))
joblib.dump(vectorizer, os.path.join(BASE_DIR, "vectorizer.pkl"))

print("\nModel and vectorizer saved successfully!")


# ==================================
# 15. LOAD SAVED MODEL
# ==================================
loaded_model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
loaded_vectorizer = joblib.load(os.path.join(BASE_DIR, "vectorizer.pkl"))

# ==================================
# 16. TEST A NEW REVIEW
# ==================================

new_review = "I absolutely love this phone"

cleaned_review = clean_text(new_review)

review_vector = loaded_vectorizer.transform([cleaned_review])

prediction = loaded_model.predict(review_vector)

print("\nNew Review Prediction")

print("Original Review:", new_review)

print("Cleaned Review:", cleaned_review)

print("Predicted Sentiment:", prediction[0])


# ==================================
# 17. DISPLAY FINAL DATASET
# ==================================

print("\nFinal Dataset:")

print(data[["review", "clean_review", "sentiment"]])