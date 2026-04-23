"""
train.py
Train a TF-IDF + Logistic Regression classifier on the AG News dataset
and save the pipeline to disk.

Usage:
    python train.py
"""

import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score

from utils.preprocess import load_and_prepare, LABEL_MAP

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_DIR   = "data"
MODELS_DIR = "models"
TRAIN_CSV  = os.path.join(DATA_DIR, "train.csv")
TEST_CSV   = os.path.join(DATA_DIR, "test.csv")
MODEL_PATH = os.path.join(MODELS_DIR, "tfidf_logreg.joblib")


def train():
    os.makedirs(MODELS_DIR, exist_ok=True)

    # 1. Load & preprocess
    df_train, df_test = load_and_prepare(TRAIN_CSV, TEST_CSV)

    # 2. Build pipeline
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=50_000,
            ngram_range=(1, 2),
            sublinear_tf=True,       # apply log(1 + tf) — helps on long docs
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            C=5.0,
            solver="lbfgs",
            multi_class="multinomial",
        )),
    ])

    # 3. Train
    print("\nTraining classifier...")
    pipe.fit(df_train["clean"], df_train["Class Index"])

    # 4. Evaluate
    preds = pipe.predict(df_test["clean"])
    acc   = accuracy_score(df_test["Class Index"], preds)
    print(f"\nTest accuracy: {acc:.4f}\n")
    print(classification_report(
        df_test["Class Index"],
        preds,
        target_names=list(LABEL_MAP.values()),
    ))

    # 5. Save
    joblib.dump(pipe, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    train()
