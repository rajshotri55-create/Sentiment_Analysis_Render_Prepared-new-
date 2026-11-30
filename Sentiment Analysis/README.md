# Sentiment Analysis of Product Reviews

A beginner machine-learning web application that classifies product reviews as **positive**, **negative**, or **neutral**.

## Features
- Text preprocessing with NLTK (cleaning, tokenization, stopword removal, stemming)
- TF-IDF feature extraction
- Multinomial Naive Bayes classification
- Flask web interface
- Validation for reviews that contain no meaningful words

## Technology
Python, Flask, Pandas, NumPy, NLTK, scikit-learn, Joblib, HTML, CSS, JavaScript.

## Project structure
```text
Sentiment Analysis/
├── dataset/
│   └── reviews.csv
├── templates/
│   └── index.html
├── static/
│   ├── style.css
│   └── script.js
├── app.py
├── train.py
├── model.pkl
├── vectorizer.pkl
├── requirements.txt
└── README.md
```

## Run locally

Use a Python version supported by the installed scikit-learn release.

1. Open a terminal in the project folder.
2. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
3. Download the NLTK data required by the application:
   ```bash
   python -c "import nltk; nltk.download('punkt_tab'); nltk.download('stopwords')"
   ```
4. Start Flask:
   ```bash
   python app.py
   ```
5. Open http://127.0.0.1:5000 in your browser.

The saved `model.pkl` and `vectorizer.pkl` files are loaded by `app.py`. Run `python train.py` only when you want to retrain the model.

## Deploy on Render

This project includes a `render.yaml` blueprint configuration. Upload the project to a GitHub repository, then in Render choose **New → Blueprint** and connect that repository. Render will use the build and start commands in `render.yaml`.

## Dataset and limitations

The included dataset contains 27 example reviews. The model is a learning/demo project and its predictions and evaluation score should not be treated as reliable real-world sentiment analysis. A larger, more diverse, carefully labeled dataset is needed for meaningful performance.

## Author
College machine-learning project.
