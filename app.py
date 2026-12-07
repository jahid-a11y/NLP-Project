import html
import json
import re
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

# ==============================================================================
# Page Configuration
# ==============================================================================
st.set_page_config(
    page_title="CSE432 Hate Speech Classifier",
    page_icon="🛡️",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = BASE_DIR / "figures"

LABEL_MAP = {0: "Hate Speech", 1: "Offensive Language", 2: "Neither"}
LABEL_COLORS = {
    0: ("#D62728", "#FDECEC"),
    1: ("#D97706", "#FEF3C7"),
    2: ("#15803D", "#DCFCE7"),
}

# Exact contractions + stopwords aligned with 02_data_preprocessing.ipynb
CONTRACTIONS = {
    "ain't": "is not", "aren't": "are not", "can't": "cannot",
    "couldn't": "could not", "didn't": "did not", "doesn't": "does not",
    "don't": "do not", "hadn't": "had not", "hasn't": "has not",
    "haven't": "have not", "he's": "he is", "i'd": "i would",
    "i'll": "i will", "i'm": "i am", "i've": "i have",
    "isn't": "is not", "it's": "it is", "let's": "let us",
    "mustn't": "must not", "shan't": "shall not", "she's": "she is",
    "shouldn't": "should not", "that's": "that is", "there's": "there is",
    "they're": "they are", "they've": "they have", "wasn't": "was not",
    "we're": "we are", "we've": "we have", "weren't": "were not",
    "what's": "what is", "who's": "who is", "won't": "will not",
    "wouldn't": "would not", "y'all": "you all", "you'd": "you would",
    "you'll": "you will", "you're": "you are", "you've": "you have",
}
CONTRACTION_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in CONTRACTIONS) + r")\b",
    flags=re.IGNORECASE,
)

# Standard English stopwords minus negation words (matching Notebook 02)
STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she",
    "her", "hers", "herself", "it", "its", "itself", "they", "them", "their",
    "theirs", "themselves", "what", "which", "who", "whom", "this", "that",
    "these", "those", "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an",
    "the", "and", "but", "if", "or", "because", "as", "until", "while", "of",
    "at", "by", "for", "with", "about", "between", "into", "through", "during",
    "before", "after", "above", "below", "to", "from", "up", "down", "in",
    "out", "on", "off", "over", "under", "again", "further", "then", "once",
    "here", "there", "when", "where", "why", "how", "all", "any", "both",
    "each", "few", "more", "most", "other", "some", "such", "only", "own",
    "same", "so", "than", "too", "very", "s", "t", "can", "will", "just",
    "don", "should", "now", "d", "ll", "m", "o", "re", "ve", "y", "rt",
}


def clean_tweet_ml(text: str) -> str:
    """Apply Track A normalization consistent with 02_data_preprocessing.ipynb."""
    text = html.unescape(str(text))
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@[A-Za-z0-9_]+", " ", text)
    text = re.sub(r"\bRT\b", " ", text, flags=re.IGNORECASE)
    text = text.replace("#", " ")
    text = CONTRACTION_RE.sub(lambda m: CONTRACTIONS[m.group(0).lower()], text)
    text = text.lower()
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [tok for tok in text.split() if len(tok) > 1 and tok not in STOPWORDS]
    return " ".join(tokens)


@st.cache_resource
def load_models():
    fe = joblib.load(MODELS_DIR / "feature_pipeline.joblib")
    lr = joblib.load(MODELS_DIR / "tuned_logistic_regression.joblib")
    rf = joblib.load(MODELS_DIR / "tuned_random_forest.joblib")
    return fe, lr, rf


@st.cache_data
def load_results():
    master = pd.read_csv(RESULTS_DIR / "master_model_comparison.csv") if (RESULTS_DIR / "master_model_comparison.csv").exists() else None
    champs = pd.read_csv(RESULTS_DIR / "family_champions.csv") if (RESULTS_DIR / "family_champions.csv").exists() else None
    err = None
    if (RESULTS_DIR / "error_analysis_summary.json").exists():
        with open(RESULTS_DIR / "error_analysis_summary.json", encoding="utf-8") as f:
            err = json.load(f)
    return master, champs, err


def predict_single(text: str, model_choice: str, fe, lr, rf):
    cleaned = clean_tweet_ml(text)
    X_vec = fe["tfidf_union"].transform([cleaned])
    if model_choice == "Tuned Random Forest (Best Classical)":
        probs = rf.predict_proba(X_vec)[0]
    elif model_choice == "Tuned Logistic Regression (Interpretable)":
        probs = lr.predict_proba(X_vec)[0]
    else:
        probs = 0.5 * rf.predict_proba(X_vec)[0] + 0.5 * lr.predict_proba(X_vec)[0]
    pred_cls = int(np.argmax(probs))
    return cleaned, X_vec, probs, pred_cls


def explain_word_contributions(X_vec, pred_cls: int, fe, lr, top_k: int = 8):
    """Compute exact TF-IDF x LR log-odds word contributions for fast local XAI."""
    word_vec = fe["tfidf_union"].transformer_list[0][1]
    word_names = word_vec.get_feature_names_out()
    n_word = len(word_names)

    x_word = X_vec[0, :n_word].toarray().ravel()
    coefs = lr.coef_[pred_cls, :n_word]
    contribs = x_word * coefs
    nz_idx = np.where(x_word > 0)[0]

    rows = []
    for i in nz_idx:
        rows.append({"Token / N-gram": word_names[i], "Contribution": float(contribs[i])})
    if not rows:
        return pd.DataFrame(columns=["Token / N-gram", "Contribution"])
    df_exp = pd.DataFrame(rows)
    df_exp["abs_c"] = df_exp["Contribution"].abs()
    df_exp = df_exp.sort_values("abs_c", ascending=False).head(top_k).drop(columns=["abs_c"])
    return df_exp


# ==============================================================================
# Load Models & Data
# ==============================================================================
try:
    fe_pipeline, lr_model, rf_model = load_models()
except Exception as exc:
    st.error(f"Could not load model files from `{MODELS_DIR}`: {exc}")
    st.stop()

master_df, champs_df, error_summary = load_results()

# ==============================================================================
# Sidebar
# ==============================================================================
with st.sidebar:
    st.title("🛡️ CSE432 NLP App")
    st.caption("Hate Speech & Offensive Language Detection")
    model_choice = st.selectbox(
        "Select Inference Model",
        [
            "Tuned Random Forest (Best Classical)",
            "Tuned Logistic Regression (Interpretable)",
            "Classical Blend (RF + LR)",
        ],
    )
    st.markdown("---")
    st.markdown("**Classes:**")
    st.markdown("- 🔴 `0`: Hate Speech")
    st.markdown("- 🟠 `1`: Offensive Language")
    st.markdown("- 🟢 `2`: Neither (Safe)")
    st.markdown("---")
    st.info(
        "Top Cloud Benchmark Winner: **Weighted Soft-Voting Ensemble** "
        "(Acc `90.99%`, Macro-F1 `0.7823`, ROC-AUC `0.9559`)."
    )

# ==============================================================================
# Main Header & Tabs
# ==============================================================================
st.title("Social Media Hate Speech & Offensive Language Detector")
st.markdown("End-to-end classification with real-time confidence probabilities and word-level explainability (XAI).")

tab1, tab2, tab3 = st.tabs(["🔍 Live Classifier & XAI", "📂 Batch CSV Moderation", "📊 Model Benchmark"])

# --- TAB 1: LIVE CLASSIFIER ---
with tab1:
    st.subheader("Analyze a Tweet or Social Media Post")

    col_p1, col_p2, col_p3 = st.columns(3)
    if col_p1.button("Example: Neutral / Safe"):
        st.session_state["tweet_input"] = "Had a great lunch with friends today, excited for the weekend game!"
    if col_p2.button("Example: Offensive Slang"):
        st.session_state["tweet_input"] = "Turn it up with my crazy bitch, what a wild night!"
    if col_p3.button("Example: Hate Speech"):
        st.session_state["tweet_input"] = "I hate white trash people so much, worthless scumbags!"

    tweet_text = st.text_area(
        "Enter tweet or post text:",
        key="tweet_input",
        height=110,
        placeholder="Type or paste a social media post here...",
    )

    if st.button("Analyze Tweet", type="primary"):
        if not tweet_text.strip():
            st.warning("Please enter some text first.")
        else:
            cleaned_txt, X_vec, probs, pred_cls = predict_single(
                tweet_text, model_choice, fe_pipeline, lr_model, rf_model
            )
            pred_label = LABEL_MAP[pred_cls]
            fg_color, bg_color = LABEL_COLORS[pred_cls]
            conf = float(probs[pred_cls]) * 100

            res_col1, res_col2 = st.columns([1.1, 1.4])
            with res_col1:
                st.markdown(
                    f"""
                    <div style="background:{bg_color};border-left:6px solid {fg_color};padding:16px;border-radius:8px;">
                        <div style="font-size:14px;color:#374151;font-weight:600;">Predicted Category</div>
                        <div style="font-size:28px;color:{fg_color};font-weight:800;margin:4px 0;">{pred_label}</div>
                        <div style="font-size:15px;color:#111827;">Confidence: <b>{conf:.2f}%</b></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.caption(f"**Preprocessed text:** `{cleaned_txt or '(empty after stopword filtering)'}`")

            with res_col2:
                prob_df = pd.DataFrame({
                    "Class": [LABEL_MAP[i] for i in range(3)],
                    "Probability": [float(probs[i]) for i in range(3)],
                }).set_index("Class")
                st.bar_chart(prob_df, height=210)

            st.markdown("### Word-Level XAI Attribution")
            st.caption("Positive values push toward the predicted class; negative values oppose it.")
            exp_df = explain_word_contributions(X_vec, pred_cls, fe_pipeline, lr_model, top_k=8)
            if not exp_df.empty:
                xai_c1, xai_c2 = st.columns([1.2, 1])
                with xai_c1:
                    st.bar_chart(exp_df.set_index("Token / N-gram"), height=240)
                with xai_c2:
                    st.dataframe(exp_df.reset_index(drop=True), width="stretch", height=240)
            else:
                st.info("No known vocabulary unigrams/bigrams matched (relying on character n-grams).")

# --- TAB 2: BATCH CSV ---
with tab2:
    st.subheader("Batch CSV Moderation")
    uploaded = st.file_uploader("Upload a `.csv` file containing a text/tweet column", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        text_col = st.selectbox("Select text column", batch_df.columns.tolist())
        if st.button("Run Batch Prediction"):
            cleaned_list = [clean_tweet_ml(t) for t in batch_df[text_col].fillna("").astype(str)]
            X_batch = fe_pipeline["tfidf_union"].transform(cleaned_list)
            if model_choice == "Tuned Random Forest (Best Classical)":
                probs_b = rf_model.predict_proba(X_batch)
            elif model_choice == "Tuned Logistic Regression (Interpretable)":
                probs_b = lr_model.predict_proba(X_batch)
            else:
                probs_b = 0.5 * rf_model.predict_proba(X_batch) + 0.5 * lr_model.predict_proba(X_batch)

            preds_b = probs_b.argmax(axis=1)
            out_df = batch_df.copy()
            out_df["predicted_class"] = preds_b
            out_df["predicted_label"] = [LABEL_MAP[int(c)] for c in preds_b]
            out_df["confidence"] = probs_b.max(axis=1).round(4)

            counts = out_df["predicted_label"].value_counts()
            m1, m2, m3 = st.columns(3)
            m1.metric("Hate Speech", int(counts.get("Hate Speech", 0)))
            m2.metric("Offensive Language", int(counts.get("Offensive Language", 0)))
            m3.metric("Neither", int(counts.get("Neither", 0)))

            st.dataframe(out_df.head(50), width="stretch")
            st.download_button(
                "Download Predictions CSV",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name="hate_speech_predictions.csv",
                mime="text/csv",
            )

# --- TAB 3: MODEL BENCHMARK ---
with tab3:
    st.subheader("CSE432 Project Benchmark Summary (All 8 Algorithm Families)")
    if master_df is not None:
        top_row = master_df.iloc[0]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Best Overall Model", str(top_row["Model"]))
        k2.metric("Test Accuracy", f"{top_row['Accuracy']*100:.2f}%")
        k3.metric("Macro-F1 Score", f"{top_row['Macro_F1']:.4f}")
        k4.metric("OvR ROC-AUC", f"{top_row['ROC_AUC_OvR']:.4f}")

        if champs_df is not None:
            st.markdown("#### Family Champions (Macro-F1 Comparison)")
            st.bar_chart(champs_df.set_index("Model")[["Macro_F1", "Hate_F1_Class0", "Accuracy"]], stack=False, height=300)

        st.markdown("#### Full Model Leaderboard (`results/master_model_comparison.csv`)")
        st.dataframe(master_df, width="stretch", height=380)

    if error_summary is not None:
        st.markdown("#### Error Analysis Highlights")
        e1, e2, e3 = st.columns(3)
        e1.metric("Test Accuracy (Winner)", f"{error_summary['correct_count']}/{error_summary['total_test']}")
        e2.metric("Agreement on Correct Tweets", f"{error_summary['mean_agreement_correct']*100:.2f}%")
        e3.metric("Agreement on Misclassified", f"{error_summary['mean_agreement_misclassified']*100:.2f}%")

    if FIGURES_DIR.exists() and any(FIGURES_DIR.glob("*.png")):
        with st.expander("View Saved EDA & XAI Figures"):
            for img_path in sorted(FIGURES_DIR.glob("*.png"))[:8]:
                st.image(str(img_path), caption=img_path.name, width="stretch")
