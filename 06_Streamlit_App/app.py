import os
import re
import json
import html
import unicodedata
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from scipy import sparse
from scipy.special import softmax

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from normalizer import normalize as bangla_normalize
except ImportError:
    def bangla_normalize(text: str) -> str:
        return unicodedata.normalize("NFC", str(text)).strip()


st.set_page_config(
    page_title="BanglaBook Sentiment Analyzer",
    page_icon="📚",
    layout="wide",
)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BERT_DIR = os.path.join(PROJECT_ROOT, "03_Models", "BanglaBERT")
CLASSICAL_DIR = os.path.join(PROJECT_ROOT, "03_Models", "Classical_ML")
FEATURE_DIR = os.path.join(PROJECT_ROOT, "01_Dataset", "features")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "04_Results")
EXPLAIN_DIR = os.path.join(PROJECT_ROOT, "05_Explainability")

LABELS = {0: "Negative", 1: "Neutral", 2: "Positive"}
COLORS = {"Negative": "#dc3545", "Neutral": "#fd7e14", "Positive": "#198754"}


def bangla_tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", str(text))
    cleaned = "".join(
        c if (unicodedata.category(c)[0] in {"L", "M", "N"} or c in {"\u200c", "\u200d"}) else " "
        for c in text
    )
    return cleaned.split()


def preprocess_ml(text: str) -> str:
    text = str(text)
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = text.replace("\u200b", "").replace("\ufeff", "")
    text = text.lower()
    return " ".join(bangla_tokenize(text)).strip()


@st.cache_resource
def load_banglabert(model_dir: str):
    if not TORCH_AVAILABLE or not os.path.exists(os.path.join(model_dir, "config.json")):
        return None, None, None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()
    return tokenizer, model, device


@st.cache_resource
def load_classical_svm(classical_dir: str, feature_dir: str):
    svm_path = os.path.join(classical_dir, "linear_svm.joblib")
    word_path = os.path.join(feature_dir, "word_tfidf_vectorizer.joblib")
    char_path = os.path.join(feature_dir, "char_tfidf_vectorizer.joblib")
    if not (os.path.exists(svm_path) and os.path.exists(word_path) and os.path.exists(char_path)):
        return None, None, None
    return joblib.load(svm_path), joblib.load(word_path), joblib.load(char_path)


def predict_banglabert(texts: list[str], tokenizer, model, device, max_length: int = 128) -> np.ndarray:
    norm_texts = [bangla_normalize(t).strip() for t in texts]
    all_probs = []
    with torch.no_grad():
        for i in range(0, len(norm_texts), 32):
            enc = tokenizer(
                norm_texts[i : i + 32],
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits.cpu().numpy()
            all_probs.append(softmax(logits, axis=-1))
    return np.vstack(all_probs)


def explain_banglabert_occlusion(text: str, tokenizer, model, device, max_length: int = 128):
    norm = bangla_normalize(text).strip()
    words = norm.split()
    probs0 = predict_banglabert([norm], tokenizer, model, device, max_length=max_length)[0]
    pred_id = int(np.argmax(probs0))
    orig_prob = float(probs0[pred_id])
    mask_tok = tokenizer.mask_token or "[MASK]"
    attrs = []
    for i, w in enumerate(words):
        masked = " ".join(words[:i] + [mask_tok] + words[i + 1 :])
        probs_m = predict_banglabert([masked], tokenizer, model, device, max_length=max_length)[0]
        attrs.append((w, orig_prob - float(probs_m[pred_id])))
    return pred_id, probs0, attrs


def predict_svm(texts: list[str], svm, word_vec, char_vec) -> tuple[np.ndarray, np.ndarray]:
    proc = [preprocess_ml(t) for t in texts]
    wf = word_vec.transform(proc)
    cf = char_vec.transform(proc)
    comb = sparse.hstack([wf, cf], format="csr")
    preds = svm.predict(comb)
    scores = softmax(svm.decision_function(comb), axis=-1)
    return preds, scores


st.title("📚 BanglaBook Sentiment Analysis & Explainability")
st.caption("CSE432 Thesis Project — Classical ML, Deep Learning, and BanglaBERT on Bangla Book Reviews")

tokenizer, bert_model, bert_device = load_banglabert(BERT_DIR)
svm_model, word_vec, char_vec = load_classical_svm(CLASSICAL_DIR, FEATURE_DIR)

with st.sidebar:
    st.header("Model Status")
    st.write("BanglaBERT:", "✅ Loaded" if bert_model is not None else "⚠️ Not found locally (`03_Models/BanglaBERT`)")
    st.write("Linear SVM:", "✅ Loaded" if svm_model is not None else "⚠️ Not found locally (`03_Models/Classical_ML`)")
    available_models = []
    if bert_model is not None:
        available_models.append("BanglaBERT")
    if svm_model is not None:
        available_models.append("Linear SVM")
    selected_model = st.selectbox("Active Model", available_models or ["Unavailable"])
    st.markdown("---")
    st.markdown("**Classes**: Negative (`0`), Neutral (`1`), Positive (`2`)")

tab_single, tab_batch, tab_dashboard = st.tabs(["Single Review Prediction", "Batch CSV Prediction", "Project Results & Explainability"])

with tab_single:
    presets = [
        "বইটি অসাধারণ। আমার অনেক ভালো লেগেছে।",
        "বইটি একদম ভালো না। টাকা নষ্ট।",
        "বইটি মোটামুটি ছিল।",
        "গল্পটা ভালো কিন্তু শেষটা খুব দুর্বল।",
    ]
    chosen = st.selectbox("Try an example review (or write your own below):", ["Custom"] + presets)
    default_text = "" if chosen == "Custom" else chosen
    review_text = st.text_area("Enter a Bangla book review:", value=default_text, height=120)

    if st.button("Analyze Sentiment", type="primary"):
        if not review_text.strip():
            st.warning("Please enter a non-empty review.")
        elif selected_model == "Unavailable":
            st.error("No saved models found in `03_Models/`. Download `03_Models/BanglaBERT` or `03_Models/Classical_ML` into the project directory.")
        elif selected_model == "BanglaBERT":
            with st.spinner("Running BanglaBERT inference and word-level attribution..."):
                pred_id, probs, attrs = explain_banglabert_occlusion(review_text, tokenizer, bert_model, bert_device)
            label = LABELS[pred_id]
            st.markdown(f"### Prediction: <span style='color:{COLORS[label]}'>{label}</span> ({probs[pred_id]:.2%} confidence)", unsafe_allow_html=True)

            prob_df = pd.DataFrame({"Sentiment": list(LABELS.values()), "Probability": probs})
            st.bar_chart(prob_df.set_index("Sentiment"))

            st.subheader("Word-Level Importance (Occlusion Attribution)")
            max_abs = max((abs(v) for _, v in attrs), default=1e-6) or 1e-6
            spans = []
            for w, imp in attrs:
                alpha = min(0.85, abs(imp) / max_abs * 0.75)
                bg = f"rgba(46, 160, 67, {alpha:.2f})" if imp >= 0 else f"rgba(220, 53, 69, {alpha:.2f})"
                spans.append(f"<span title='importance={imp:+.4f}' style='background:{bg};padding:3px 6px;margin:2px;border-radius:4px;display:inline-block;'>{html.escape(w)}</span>")
            st.markdown("<div style='font-size:18px;line-height:2.0;'>" + " ".join(spans) + "</div>", unsafe_allow_html=True)
            st.caption("Green highlights words supporting the predicted class; red highlights words opposing it.")
        else:
            preds, probs = predict_svm([review_text], svm_model, word_vec, char_vec)
            pred_id = int(preds[0])
            label = LABELS[pred_id]
            st.markdown(f"### Prediction: <span style='color:{COLORS[label]}'>{label}</span>", unsafe_allow_html=True)
            prob_df = pd.DataFrame({"Sentiment": list(LABELS.values()), "Score (Softmax)": probs[0]})
            st.bar_chart(prob_df.set_index("Sentiment"))

with tab_batch:
    uploaded = st.file_uploader("Upload CSV with a `Review` column", type=["csv"])
    if uploaded is not None:
        df_in = pd.read_csv(uploaded)
        if "Review" not in df_in.columns:
            st.error("CSV must contain a `Review` column.")
        elif selected_model == "Unavailable":
            st.error("No saved models available locally.")
        else:
            texts = df_in["Review"].fillna("").astype(str).tolist()
            if selected_model == "BanglaBERT":
                probs = predict_banglabert(texts, tokenizer, bert_model, bert_device)
                preds = np.argmax(probs, axis=-1)
            else:
                preds, probs = predict_svm(texts, svm_model, word_vec, char_vec)
            df_out = df_in.copy()
            df_out["Predicted_Sentiment"] = [LABELS[int(p)] for p in preds]
            df_out["Confidence"] = np.max(probs, axis=1).round(4)
            st.dataframe(df_out.head(50), use_container_width=True)
            st.bar_chart(df_out["Predicted_Sentiment"].value_counts())
            st.download_button(
                "Download Predictions CSV",
                df_out.to_csv(index=False).encode("utf-8-sig"),
                file_name="banglabook_predictions.csv",
                mime="text/csv",
            )

with tab_dashboard:
    val_comp = os.path.join(RESULTS_DIR, "Final_Test_Evaluation", "all_models_validation_comparison.csv")
    final_test_comp = os.path.join(RESULTS_DIR, "Final_Test_Evaluation", "final_all_models_test_comparison.csv")
    test_comp = os.path.join(RESULTS_DIR, "Final_Test_Evaluation", "test_model_results.csv")
    tuning_csv = os.path.join(RESULTS_DIR, "Hyperparameter_Tuning", "hyperparameter_tuning_results.csv")
    ens_val_csv = os.path.join(RESULTS_DIR, "Ensemble", "ensemble_validation_results.csv")
    if os.path.exists(final_test_comp):
        st.subheader("Final Held-Out Test Set Comparison (All Stages: Baseline, Tuned & Ensemble)")
        st.dataframe(pd.read_csv(final_test_comp), use_container_width=True)
    elif os.path.exists(test_comp):
        st.subheader("Held-Out Test Set Evaluation")
        st.dataframe(pd.read_csv(test_comp), use_container_width=True)
    if os.path.exists(val_comp):
        st.subheader("Baseline Validation Set Comparison (Stages 7–9)")
        st.dataframe(pd.read_csv(val_comp), use_container_width=True)
    if os.path.exists(ens_val_csv):
        st.subheader("Tuned & Ensemble Validation Comparison (Stages 10–11)")
        st.dataframe(pd.read_csv(ens_val_csv), use_container_width=True)
    if os.path.exists(tuning_csv):
        st.subheader("Hyperparameter Tuning Trials (Stage 11)")
        st.dataframe(pd.read_csv(tuning_csv), use_container_width=True)
    for title, img_path in [
        ("Held-Out Test Macro F1 Across All Models (Baseline, Tuned & Ensemble)", os.path.join(RESULTS_DIR, "Ensemble", "01_all_models_test_macro_f1.png")),
        ("Best Ensemble Confusion Matrix (Stacking Meta-Learner)", os.path.join(RESULTS_DIR, "Ensemble", "02_best_ensemble_confusion_matrix.png")),
        ("Best Ensemble ROC Curves", os.path.join(RESULTS_DIR, "Ensemble", "03_best_ensemble_roc_curves.png")),
        ("Classical ML Hyperparameter Tuning Curves", os.path.join(RESULTS_DIR, "Hyperparameter_Tuning", "01_classical_tuning_curves.png")),
        ("Naive Bayes & BiGRU Hyperparameter Trials", os.path.join(RESULTS_DIR, "Hyperparameter_Tuning", "02_nb_and_bigru_tuning.png")),
        ("Validation Macro F1 Comparison", os.path.join(RESULTS_DIR, "Final_Test_Evaluation", "01_all_models_validation_macro_f1.png")),
        ("Top Classical SVM Word Features", os.path.join(EXPLAIN_DIR, "01_classical_top_features.png")),
        ("BanglaBERT Word Explainability Examples", os.path.join(EXPLAIN_DIR, "02_banglabert_explainability_examples.png")),
    ]:
        if os.path.exists(img_path):
            st.subheader(title)
            st.image(img_path, use_container_width=True)
