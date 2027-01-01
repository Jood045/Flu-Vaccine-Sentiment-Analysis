"""The course SVM model (TF-IDF + Linear SVM), rebuilt from the labeled data."""
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

DATA = Path(__file__).resolve().parent.parent / "Phase 3" / "labeled data files"
NAMES = {-1: "Negative", 0: "Neutral", 1: "Positive"}


def load_data():
    files = ["youtube_all_labeled.csv", "Gnews_all_labeled.csv"]
    df = pd.concat([pd.read_csv(DATA / f) for f in files], ignore_index=True)
    return df.dropna(subset=["text_clean", "label"])


def train():
    """Train on 80% of the data and return the model with the 20% test set."""
    df = load_data()
    x_train, x_test, y_train, y_test = train_test_split(
        df["text_clean"].astype(str), df["label"].astype(int),
        test_size=0.2, random_state=42)
    model = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2, max_df=0.95)),
        ("svm", LinearSVC(C=1.0, class_weight="balanced", random_state=42)),
    ])
    model.fit(x_train, y_train)
    return model, x_test, y_test
