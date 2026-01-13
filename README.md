# Quora Duplicate Question Detector

A machine learning system to identify whether two questions are semantically duplicate, built using engineered NLP features and a tuned XGBoost classifier, and deployed as an interactive Streamlit application.

---

## 1. Problem Statement

Large Q&A platforms (such as Quora or Stack Overflow) suffer from duplicate questions, which:
- Fragment answers
- Reduce content quality
- Increase moderation overhead

The goal of this project is to **predict whether two questions are duplicates** based on their linguistic similarity, while **minimizing false positives**, which are more harmful in real-world moderation systems.

---

## 2. High-Level Solution Overview

This project follows a **complete ML lifecycle**:

1. Data preprocessing and linguistic normalization  
2. Feature engineering using interpretable NLP features  
3. Model training and evaluation  
4. Threshold-based decision logic  
5. Deployment as a real-time web application  

The final system outputs a **probabilistic duplicate likelihood**, which is converted into a user-friendly decision.

---

## 3. Repository Structure

```
quora-duplicate-detector/
│
├── app.py                  # Streamlit application (inference only)
├── features.py             # Feature engineering logic
├── preprocess.py           # Text preprocessing & lemmatization
│
├── model/
│   └── xgb_quora_model.pkl # Trained XGBoost model (numeric features)
│
├── notebooks/
│   └── quora_training_pipeline.ipynb
│       # Kaggle notebook used for preprocessing, feature engineering,
│       # model training, evaluation, and model export
│
├── requirements.txt
└── README.md
```

---

## 4. Dataset

- **Dataset:** Quora Question Pairs  
- **Source:** Kaggle  
- **Description:** Labeled pairs of questions indicating whether they are duplicates  

> ⚠️ The dataset is **not included** in this repository due to licensing constraints.  
> Please download it directly from Kaggle if you wish to reproduce training.

---

## 5. Text Preprocessing Pipeline

Text preprocessing is designed to **match training and inference exactly**, avoiding silent feature mismatches.

Steps:
1. Lowercasing  
2. URL and HTML removal  
3. Punctuation and numeric removal  
4. Whitespace normalization  
5. **POS-aware lemmatization using WordNet**  

Example:

```
Input:  "How are cars driven faster in cities?"
Output: "how be car driven faster in city"
```

This preprocessing is implemented in `preprocess.py`.

---

## 6. Feature Engineering (Core of the Model)

Instead of relying on deep embeddings, this project focuses on **interpretable, engineered features**.

### 6.1 Feature Categories (23 total)

#### A. Basic Length & Overlap Features
- Question lengths (characters, tokens)
- Number of common words
- Total unique words
- Word overlap ratios

#### B. Token-Level Ratio Features
- Common non-stopword ratios (min/max)
- Common stopword ratios
- Common token ratios
- First/last word match indicators

#### C. Length-Based Features
- Absolute token length difference
- Mean token length
- Longest common substring ratio

#### D. Fuzzy String Similarity
- Fuzzy ratio
- Partial ratio
- Token sort ratio
- Token set ratio

All feature logic lives in `features.py`.

---

## 7. Model Choice & Training

### Model
- **Algorithm:** XGBoost (Gradient Boosted Decision Trees)
- **Input:** 23 numeric engineered features
- **Objective:** Binary classification (`duplicate` vs `not duplicate`)

### Why XGBoost?
- Handles heterogeneous numeric features well
- Strong performance on tabular data
- Interpretable feature importance
- Efficient inference for deployment

The full training and evaluation process is documented in:
```
notebooks/quora_training_pipeline.ipynb
```

---

## 8. Decision Threshold Strategy

The model outputs a probability:

```
P(duplicate | features)
```

A custom threshold (**0.4**) is used to reduce false positives, which are more harmful in real-world moderation systems.

---

## 9. Streamlit Application

The Streamlit app:
- Accepts two user questions
- Applies the same preprocessing and feature engineering
- Outputs a human-friendly decision with confidence bands

The app **does not train or refit any components**.

---

## 10. How to Run Locally

```bash
pip install -r requirements.txt
python -m nltk.downloader punkt averaged_perceptron_tagger_eng wordnet omw-1.4 stopwords
streamlit run app.py
```

---

## 11. Key Design Decisions (Interview Notes)

- Engineered features chosen for interpretability and robustness  
- Numeric-only XGBoost avoids TF-IDF dimensional explosion  
- Clear separation of research (notebooks) and production (Streamlit app)  
- Threshold optimized for real-world cost sensitivity  

---

## 12. Future Improvements

- Deep Learning Algorithms
- Add more features
- Sentence embeddings (SBERT)
- Temporal and intent-aware features
- FastAPI backend
- Model monitoring & drift detection

---
