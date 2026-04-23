# News NLP Pipeline

End-to-end pipeline that classifies news articles into topics and generates extractive summaries.

## Project Structure

```
news_nlp_pipeline/
├── data/                   # Place train.csv and test.csv here
├── models/                 # Saved model artifacts (auto-created on training)
├── utils/
│   ├── preprocess.py       # Text cleaning and preprocessing
│   └── summarizer.py       # Extractive summarization
├── notebooks/
│   └── exploration.ipynb   # EDA and experimentation notebook
├── train.py                # Train and evaluate the classifier
├── predict.py              # Run inference on new articles
├── app.py                  # FastAPI REST endpoint
└── requirements.txt        # Python dependencies
```

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Add your data

Copy `train.csv` and `test.csv` into the `data/` folder.
Dataset columns expected: `Class Index`, `Title`, `Description`

### 3. Train the model

```bash
python train.py
```

This trains a TF-IDF + Logistic Regression classifier and saves it to `models/`.
Expect ~92% accuracy on AG News.

### 4. Predict on new articles

```bash
python predict.py
```

### 5. (Optional) Run the API

```bash
uvicorn app:app --reload
# Then POST to http://localhost:8000/analyze
```

## Labels

| Class Index | Topic    |
|-------------|----------|
| 1           | World    |
| 2           | Sports   |
| 3           | Business |
| 4           | Sci/Tech |

## Upgrade Path

- Swap Logistic Regression for `distilbert-base-uncased` (~96% accuracy)
- Replace extractive summarizer with `facebook/bart-large-cnn` for abstractive summaries
