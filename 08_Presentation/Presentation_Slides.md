# CSE432 Presentation Deck — Speaker Notes & Slide Outline (12 Slides)

**PowerPoint File:** `CSE432_Bangla_Sentiment_Analysis.pptx`

---

### Slide 1: Title Slide
- **Title:** Leakage-Controlled Bangla Sentiment Analysis on BanglaBook Reviews
- **Subtitle:** Classical ML, Deep Learning, BanglaBERT, Hyperparameter Tuning & Ensemble Learning with Explainable AI

### Slide 2: Problem Statement & Dataset Challenges (Stages 1–3)
- Severe class imbalance (`89.57%` Positive, `6.12%` Negative, `4.30%` Neutral); `26.47%` capped at 255 chars; `37,821` duplicates; `414` conflicts; `5,877` train–test overlaps.

### Slide 3: Leakage-Controlled Cleaning & Preprocessing (Stages 4–5)
- Step 3 deduplication & overlap removal (`63,858` / `10,690` / `31,209`); Step 4 dual-track `ml_text` + negation-safe stopwords (19 protected) + `bert_text` (`csebuetnlp/normalizer`, `max_len=128`); final leak-free splits `61,091 / 10,152 / 31,209`.

### Slide 4: Feature Engineering & Class Weighting (Stage 6)
- Balanced class weights `{0: 4.7668, 1: 7.8503, 2: 0.3755}`; Combined TF-IDF (`100k` = 50k word 1–2 + 50k char 3–5) leads at `0.5432` Macro F1.

### Slide 5: Baseline Model Comparison — Validation Set (Stages 7–9)
- Across 8 baseline models, **BanglaBERT** leads (`0.6355` Macro F1, `0.8427` ROC AUC), ahead of **Linear SVM** (`0.5626`) and **BiGRU** (`0.5328`).

### Slide 6: Hyperparameter Tuning Across Model Families (Stage 11)
- Tuning `C`, class-weight schemes (`sqrt_balanced`), BiGRU architecture, and BanglaBERT probability multipliers (`[0.5, 0.4, 1.0]`) improved every family:
  - BanglaBERT: `0.6039 → 0.6255` Test Macro F1 (`0.9143` Acc)
  - Linear SVM: `0.5655 → 0.5856` Test Macro F1 (`0.9135` Acc)
  - Logistic Regression: `0.5435 → 0.5773` Test Macro F1 (`0.9125` Acc)
  - BiGRU: `0.5313 → 0.5745` Test Macro F1 (`0.8968` Acc)

### Slide 7: Multi-Family Ensemble Learning & Final Test Evaluation (Stages 10 & 12)
- **Ensemble - Stacking Meta-Learner** achieves the **project-best `0.6302` Test Macro F1** and **`0.8581` Test ROC AUC** (`0.9110` Acc), beating every single model.

### Slide 8: Ensemble Confusion Matrix & Multiclass ROC Curves
- Per-class test F1 of Stacking Meta-Learner: Negative `0.6633`, Neutral `0.2702`, Positive `0.9572`.

### Slide 9: Model Explainability & Interpretability (Stage 13)
- Linear SVM top weights vs BanglaBERT leave-one-out `[MASK]` occlusion attribution (*তবে* `+0.0225`, *একটু* `+0.0539` for Neutral).

### Slide 10: Error Analysis by Review Length
- Medium (`6–20` words): **`0.6450` Macro F1** (`10.27%` error); Short (`<=5` words): `0.5733` Macro F1 (`20.34%` error).

### Slide 11: Web Deployment — Live Netlify App, Streamlit & GitHub (Stage 14)
- **Live Hosted Website (Netlify):** `https://banglabook-sentiment-analysis.netlify.app` — runs our Tuned Linear SVM (`1.17 MB` quantized JSON, `91.35%` Test Acc) 100% client-side in JavaScript with instant Bangla sentiment prediction, green/red word highlights, batch CSV scoring, and interactive charts/tables.
- **Python Streamlit App:** `06_Streamlit_App/app.py` supporting full fine-tuned `BanglaBERT` (`csebuetnlp/banglabert`) + `[MASK]` occlusion explainability alongside `Linear SVM`.
- **GitHub Repository:** `https://github.com/samivai/banglabook-sentiment-analysis` containing all notebooks (`02`–`10`), results, explainability reports, report, and slides.

### Slide 12: Conclusions & Future Work (Stage 15)
- Summary of all 15 completed stages and future directions (Neutral-focused augmentation, focal loss, end-to-end joint fine-tuning).
