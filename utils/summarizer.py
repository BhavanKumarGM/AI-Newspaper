"""
utils/summarizer.py
Extractive summarization using word-frequency scoring via spaCy.
"""

import heapq
from collections import Counter
import spacy

nlp = spacy.load("en_core_web_sm")


def extractive_summary(text: str, n_sentences: int = 3) -> str:
    """
    Return the top-N most informative sentences from the article,
    selected by normalized word-frequency scoring.

    Args:
        text:         Raw article text.
        n_sentences:  Number of sentences to include in the summary.

    Returns:
        A single string with the selected sentences in their original order.
    """
    doc = nlp(text)
    sentences = list(doc.sents)

    if len(sentences) <= n_sentences:
        return text.strip()

    # Build word frequency table (excluding stopwords and punctuation)
    word_freq = Counter(
        token.lemma_.lower()
        for token in doc
        if not token.is_stop and not token.is_punct and token.is_alpha
    )

    if not word_freq:
        return " ".join(str(s).strip() for s in sentences[:n_sentences])

    max_freq = max(word_freq.values())
    word_freq = {w: f / max_freq for w, f in word_freq.items()}

    # Score each sentence: sum of word weights, normalised by sentence length
    sent_scores = {}
    for sent in sentences:
        score = sum(word_freq.get(token.lemma_.lower(), 0) for token in sent)
        sent_scores[sent] = score / max(len(sent), 1)

    # Pick top-N and restore original order
    top_sents = heapq.nlargest(n_sentences, sent_scores, key=sent_scores.get)
    top_sents.sort(key=lambda s: s.start)

    return " ".join(str(s).strip() for s in top_sents)
