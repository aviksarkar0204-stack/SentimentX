# SentimentX 🎬

> End-to-end NLP project — from raw IMDB dataset to deployed web application. Every component built independently: data cleaning, preprocessing pipeline, model training, Flask API, and custom UI.

---

## Overview

SentimentX is a movie review sentiment classifier that detects whether a review is **positive** or **negative**. Trained on 50,000 IMDB movie reviews, the app supports two ML models — SVM and Logistic Regression — with real-time confidence scores and a fully custom dark/light theme UI.

---

## Demo

> Paste any movie review → select a model → get instant sentiment prediction with confidence scores.

**Supported Models:**
| Model | Accuracy |
|---|---|
| SVM (LinearSVC) | 89.37% |
| Logistic Regression | 89.27% |

---

## Features

- Custom NLP preprocessing pipeline built from scratch
- Model comparison across 4 algorithms (Naive Bayes, Random Forest, Logistic Regression, SVM)
- Real-time confidence scores (positive/negative probability bars)
- Model switching — user can choose between SVM and Logistic Regression
- Dark/Light theme toggle
- Flask REST API backend
- Custom HTML/CSS frontend (no templates, no frameworks)
- Character counter on input

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3 |
| Backend | Flask |
| ML | scikit-learn |
| NLP | NLTK |
| Frontend | HTML, CSS, JavaScript, Tailwind CSS |
| Data | pandas, numpy |
| Visualization | matplotlib, seaborn |
| Model Saving | joblib |

---

## Project Structure

```
SentimentX/
│
├── app.py                        ← Flask backend
├── requirements.txt
│
├── models/
│   ├── svm.pkl                   ← trained SVM pipeline
│   └── logistic_regression.pkl   ← trained LR pipeline
│
├── src/
│   ├── __init__.py
│   └── preprocessing.py          ← custom NLP preprocessing
│
├── templates/
│   └── index.html                ← custom UI
│
└── notebooks/
    └── Main.ipynb                ← training notebook
```

---

## NLP Preprocessing Pipeline

Every preprocessing function was written from scratch. The pipeline runs in this order:

```
Raw Review Text
      ↓
1. Remove HTML tags      → strips <br />, <p>, etc.
      ↓
2. Lowercase             → converts all text to lowercase
      ↓
3. Remove punctuation    → keeps only letters, replaces rest with space
      ↓
4. Tokenization          → splits text into individual words
      ↓
5. Remove stopwords      → removes common words (the, is, a, etc.)
      ↓
6. Stemming              → reduces words to root form (running → run)
      ↓
7. Join tokens           → converts token list back to string
      ↓
Clean Text → TF-IDF Vectorizer → Model
```

### Example:

```
Input:  "This was a <b>wonderful</b> movie! I absolutely loved it."
Output: "wonder movi absolut love"
```

---

## Model Training

### Dataset
- **IMDB Dataset of 50K Movie Reviews** (Kaggle)
- 25,000 positive reviews, 25,000 negative reviews
- Perfectly balanced — no class imbalance issues

### Feature Extraction
- **TF-IDF Vectorizer** — converts cleaned text to numerical features
- Learns vocabulary from training data only (no data leakage)

### Model Comparison

| Model | Accuracy | Training Time |
|---|---|---|
| Random Forest | 85.10% | 101.14s |
| Naive Bayes | 86.02% | 3.07s |
| Logistic Regression | 89.27% | 3.59s |
| **SVM (LinearSVC)** | **89.37%** | **3.47s** |

SVM was selected as the primary model — highest accuracy with fast training time.

### sklearn Pipeline

Each model is saved as a full sklearn Pipeline:

```python
Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('clf', LinearSVC())
])
```

This ensures preprocessing and prediction happen in a single call — no data leakage at inference time.

---

## Flask API

### Routes

| Route | Method | Description |
|---|---|---|
| `/` | GET | Serves the HTML frontend |
| `/predict` | POST | Accepts review text, returns prediction |

### Request Format

```json
{
    "review": "This movie was absolutely fantastic!",
    "model": "svm"
}
```

### Response Format

```json
{
    "sentiment": "positive",
    "pos_prob": 78,
    "neg_prob": 22
}
```

### Confidence Score Logic

- **SVM** — uses `decision_function()` score converted to 0-100 range
- **Logistic Regression** — uses `predict_proba()` for true probabilities

---

## Installation & Running Locally

### 1. Clone the repository

```bash
git clone https://github.com/aviksarkar0204-stack/SentimentX.git
cd SentimentX
```

### 2. Create and activate conda environment

```bash
conda create -n sentimentx python=3.10
conda activate sentimentx
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
python app.py
```

### 5. Open in browser

```
http://127.0.0.1:5000
```

---

## Requirements

```
flask
scikit-learn
nltk
pandas
numpy
joblib
```

### NLTK Downloads

On first run, make sure these are downloaded:

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('punkt_tab')
```

---

## How It Works — End to End

```
User pastes review in browser
          ↓
JavaScript sends POST request to /predict
          ↓
Flask receives review + model choice
          ↓
preprocessing() cleans the raw text
          ↓
sklearn Pipeline:
  TF-IDF vectorizes cleaned text
  Model predicts 0 (negative) or 1 (positive)
          ↓
Confidence score calculated
          ↓
JSON response sent back to browser
          ↓
JavaScript updates UI with result + confidence bars
```

---

## Sample Predictions

**Positive Review:**
```
"This film was an absolute masterpiece. The storytelling was brilliant 
and the performances were outstanding."
→ Positive 😊 | Confidence: 82%
```

**Negative Review:**
```
"This was a terrible waste of time. The plot was boring and predictable, 
the acting was awful."
→ Negative 😔 | Confidence: 79%
```

---

## What I Learned

- Building NLP preprocessing pipelines from scratch
- TF-IDF vectorization and how it represents text numerically
- Comparing multiple ML models systematically
- Wrapping ML models in Flask REST APIs
- Handling confidence scores differently for SVM vs probabilistic models
- Building custom HTML/CSS/JS frontends connected to Python backends

---

## Author

**Avik Sarkar**
- GitHub: [@aviksarkar0204-stack](https://github.com/aviksarkar0204-stack)
- Hugging Face: [Avik128](https://huggingface.co/Avik128)

---

## License

MIT License — free to use and modify.
