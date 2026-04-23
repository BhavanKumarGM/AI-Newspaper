"""
predict.py
Load the saved model and run end-to-end inference on arbitrary news text.

Usage:
    python predict.py
"""

import joblib
from utils.preprocess import clean_text, LABEL_MAP
from utils.summarizer  import extractive_summary

MODEL_PATH = "models/tfidf_logreg.joblib"


def analyze_article(text: str, pipe) -> dict:
    """
    Classify a news article and generate an extractive summary.

    Returns:
        {
            "topic":      str,   # e.g. "Sports"
            "confidence": float, # model probability for the predicted class
            "summary":    str,   # 3-sentence extractive summary
        }
    """
    clean       = clean_text(text)
    class_index = pipe.predict([clean])[0]
    confidence  = pipe.predict_proba([clean])[0].max()
    summary     = extractive_summary(text)

    return {
        "topic":      LABEL_MAP[class_index],
        "confidence": round(float(confidence), 4),
        "summary":    summary,
    }


def main():
    print("Loading model...")
    pipe = joblib.load(MODEL_PATH)

    # ── Demo articles ─────────────────────────────────────────────────────────
    samples = [
        (
            "World Cup",
            "Brazil defeated Argentina 2-1 in a thrilling World Cup semifinal "
            "last night. The match was decided in extra time after Neymar scored "
            "a stunning free kick in the 118th minute. Argentina had equalised "
            "through Messi just before the end of regular time. The final will "
            "be played on Sunday in Lusail Stadium."
        ),
        (
            "Tech",
            "Apple unveiled its latest M3 chip at an event in Cupertino on Monday. "
            "The new silicon offers a 40% performance improvement over M2 and claims "
            "to be the world's most power-efficient chip for personal computers. "
            "The chip will first appear in the new MacBook Pro lineup shipping next month."
        ),
        (
            "Politics",
            "The Senate passed a sweeping climate bill early Thursday morning "
            "in a 51-49 vote. The legislation includes $369 billion in climate "
            "spending and extends healthcare subsidies for three years. President "
            "Biden called it the most significant climate action in US history."
        ),
    ]

    for label, article in samples:
        print(f"\n{'='*60}")
        print(f"[Expected: {label}]")
        print(f"Article: {article[:120]}...")
        result = analyze_article(article, pipe)
        print(f"  → Topic:      {result['topic']}  (confidence: {result['confidence']:.2%})")
        print(f"  → Summary:    {result['summary']}")


if __name__ == "__main__":
    main()
