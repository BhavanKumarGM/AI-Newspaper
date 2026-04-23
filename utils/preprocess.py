"""
utils/preprocess.py
Text cleaning and preprocessing using spaCy.
"""

import re
import spacy

# Load once at module level to avoid reloading on every call
nlp = spacy.load("en_core_web_sm")

LABEL_MAP = {1: "World", 2: "Sports", 3: "Business", 4: "Sci/Tech"}


def clean_text(text: str) -> str:
    """Lowercase, remove punctuation and numbers, lemmatize, strip stopwords."""
    text = re.sub(r"[^a-zA-Z\s]", "", text.lower())
    doc = nlp(text)
    tokens = [
        token.lemma_
        for token in doc
        if not token.is_stop and not token.is_punct and len(token.text) > 2
    ]
    return " ".join(tokens)


def load_and_prepare(train_path: str, test_path: str):
    """
    Load train.csv and test.csv, combine Title + Description,
    and return cleaned DataFrames ready for training.
    """
    import pandas as pd

    df_train = pd.read_csv(train_path)
    df_test  = pd.read_csv(test_path)

    for df in [df_train, df_test]:
        df["full_text"]   = df["Title"] + ". " + df["Description"]
        df["topic"]       = df["Class Index"].map(LABEL_MAP)

    print(f"Train: {len(df_train):,} rows | Test: {len(df_test):,} rows")
    print("Class distribution (train):\n", df_train["topic"].value_counts())

    print("\nPreprocessing train set — this may take a few minutes...")
    df_train["clean"] = df_train["full_text"].apply(clean_text)

    print("Preprocessing test set...")
    df_test["clean"] = df_test["full_text"].apply(clean_text)

    return df_train, df_test
