# CSE432: Social Media Hate Speech & Offensive Language Detection

An end-to-end Natural Language Processing (NLP) pipeline for multi-class classification of social media posts into **Hate Speech (`0`)**, **Offensive Language (`1`)**, and **Neither (`2`)**, featuring full EDA, dual-track preprocessing, multi-paradigm feature engineering, 19 model evaluations across 8 algorithm families, multi-method hyperparameter tuning, Explainable AI (`SHAP`, `LIME`, Attention & Saliency), and an interactive local Streamlit application.

---

## Dataset
- **Source:** Davidson, T., Warmsley, D., Macy, M., & Weber, I. (2017). *Automated Hate Speech Detection and the Problem of Offensive Language*. ICWSM '17 (`Hate speech.zip` -> `labeled_data.csv`).
- **Size:** `24,783` raw tweets -> `24,567` clean deduplicated tweets.
- **Class Distribution (Raw):** Hate Speech (`1,430` / `5.77%`), Offensive Language (`19,190` / `77.43%`), Neither (`4,163` / `16.80%`).
- **Frozen Stratified Split (`70/15/15`):** Train `17,196` | Validation `3,685` | Test `3,686`.

---

## Repository Structure
```text
NLP Project/
├── app.py                              # Local Streamlit app (Live Classifier + XAI, Batch CSV, Benchmark)
├── requirements.txt                    # Local Streamlit app dependencies
├── Hate speech.zip                     # Raw dataset archive (labeled_data.csv)
├── data/processed/                     # Frozen EDA, preprocessing & feature selection JSON summaries
├── models/                             # Saved feature pipeline & tuned classical models for local app
├── results/                            # Benchmark CSVs, tuning Before/After tables, error & XAI JSONs
└── notebooks/
    ├── 01_eda.ipynb                    # Requirement 3: EDA, n-grams, word clouds & co-occurrence plots
    ├── 02_data_preprocessing.ipynb     # Requirement 4: Dual-track cleaning, split, TF-IDF/W2V & SMOTE
    ├── 03_feature_engineering.ipynb    # Requirement 5: BoW, TF-IDF, W2V, GloVe, BERT, domain pruning
    ├── 04_classical_ml_models.ipynb    # Requirement 6 (Part A): 7 Classical & Tree-Based ML baselines
    ├── 05_hyperparameter_tuning.ipynb  # Requirement 7: GridSearchCV, RandomizedSearchCV & Optuna tuning
    ├── 06_deep_learning_models.ipynb   # Requirement 6 (Part B): BiLSTM, BiGRU & TextCNN + DL tuning (GPU)
    ├── 07_transformers_and_ensemble.ipynb # Req 6 (Part C): DistilBERT, RoBERTa, DistilGPT2 & Ensembles (GPU)
    └── 08_evaluation_and_xai.ipynb     # Req 8 & 9: Unified evaluation, error analysis, SHAP, LIME & Saliency
```

---

## Key Results (Held-Out Test Set, `n = 3,686`)

| Algorithm Family | Best Model | Accuracy | Macro-F1 | Hate (Class 0) F1 | ROC-AUC (OvR) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Ensemble Methods** | **Weighted Soft-Voting Ensemble** | **0.9099** | **0.7823** | **0.4989** | **0.9559** |
| **Transformers (BERT)** | DistilBERT (Tuned) | 0.9053 | 0.7735 | 0.4894 | 0.9509 |
| **Transformers (BERT)** | RoBERTa-base | 0.9037 | 0.7713 | 0.4774 | 0.9536 |
| **Deep Learning (CNN)** | TextCNN (Tuned) | 0.8945 | 0.7603 | 0.4706 | 0.9457 |
| **Tree-Based (Bagging)** | Random Forest (Tuned) | 0.9040 | 0.7568 | 0.4461 | 0.9350 |
| **Deep Learning (RNN)** | BiGRU | 0.8953 | 0.7550 | 0.4524 | 0.9439 |
| **Transformers (GPT)** | DistilGPT2 | 0.8931 | 0.7515 | 0.4367 | 0.9417 |
| **Tree-Based (Boosting)** | XGBoost (Tuned) | 0.8809 | 0.7452 | 0.4369 | 0.9375 |
| **Linear Model** | Logistic Regression (Tuned) | 0.8741 | 0.7386 | 0.4457 | 0.9376 |
| **Margin-Based Linear** | Calibrated LinearSVC (Tuned) | 0.8972 | 0.7030 | 0.3267 | 0.9409 |
| **Probabilistic** | Complement Naive Bayes | 0.8757 | 0.6931 | 0.3715 | 0.8691 |

---

## Running the Local Streamlit App
```bash
pip install -r requirements.txt
streamlit run app.py
```
