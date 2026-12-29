# Fake News Classifier

Binary NLP classifier that distinguishes fake vs. real news articles using **TF-IDF vectorization** and a **Random Forest classifier** (`scikit-learn`).

## Architecture

```mermaid
flowchart LR
    RAW["data/Fake.csv + data/True.csv<br/>(44,898 raw rows)"] --> CLEAN["clean_article()<br/>(Strip Reuters dateline, drop empty,<br/>deduplicate → 38,638 unique)"]
    CLEAN --> SPLIT["Stratified 80/20 Split<br/>(random_state=42)"]
    SPLIT --> TFIDF["TfidfVectorizer<br/>(English stopwords, max_df=0.7,<br/>max_features=20,000)"]
    TFIDF --> RF["RandomForestClassifier<br/>(100 trees, random_state=42)"]
    RF --> EVAL["Evaluation & predict_news()<br/>(96.53% accuracy, F1, confusion matrix)"]
```

## Highlights & Data Cleaning

Using the [Kaggle Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) (`Fake.csv` and `True.csv`):

- **99.21%** of real articles contain the `(Reuters)` dateline tag vs. **0.04%** of fake articles.
- The raw dataset contains **631** empty article texts and thousands of duplicates.

To avoid source leakage and train/test contamination, [fake_news_classifier.ipynb](fake_news_classifier.ipynb):
1. Strips leading `(Reuters) -` dateline prefixes.
2. Drops empty rows and removes **5,629** duplicate articles (**38,638** unique articles remain: `21,189` Real, `17,449` Fake).
3. Uses a stratified 80/20 split (`random_state=42`) before fitting `TfidfVectorizer`.

## Results (Held-out Test Set: 7,728 Articles)

| Metric | Fake | Real | Overall |
| --- | ---: | ---: | ---: |
| Precision | 0.9815 | 0.9530 | — |
| Recall | 0.9410 | 0.9854 | — |
| F1-score | 0.9608 | 0.9689 | — |
| **Accuracy** | — | — | **96.53%** |

**Confusion Matrix** (rows = true, cols = predicted):

| | Pred Fake | Pred Real |
| --- | ---: | ---: |
| **True Fake** | 3,284 | 206 |
| **True Real** | 62 | 4,176 |

*Note: On the raw, uncleaned dataset, accuracy reaches ~99.05% due to duplicate leakage and Reuters dateline tags. Removing both yields a more realistic **96.53%**. Because training data consists of full-length political news articles, short one-sentence out-of-domain headlines are documented in the notebook as a known limitation.*

## Setup & Run

```bash
pip install -r requirements.txt
```

Download `Fake.csv` and `True.csv` from Kaggle into a local `data/` folder, then open and run:

```bash
jupyter notebook fake_news_classifier.ipynb
```
