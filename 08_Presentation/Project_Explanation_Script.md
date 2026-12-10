# Full Project Presentation & Live Demo Script (CSE432)

**Project:** Leakage-Controlled Bangla Sentiment Analysis on BanglaBook Reviews  
**GitHub Repository:** `https://github.com/samivai/banglabook-sentiment-analysis`  
**Live Deployed Website:** `https://banglabook-sentiment-analysis.netlify.app`  
**Total Recommended Speaking Time:** ~8–10 minutes (Slides + Live Demo)

---

## Part 1: Slide-by-Slide Presentation Script

### Slide 1 — Title Slide (~25 seconds)
> "Assalamu Alaikum / Hello everyone. Today I am presenting our CSE432 NLP project: **Leakage-Controlled Bangla Sentiment Analysis on BanglaBook Reviews**.  
> In this project, we built a complete 15-stage pipeline—from Exploratory Data Analysis and strict leakage-controlled preprocessing all the way to Classical Machine Learning, Deep Learning, BanglaBERT fine-tuning, Hyperparameter Tuning, Multi-Family Ensemble Learning, Explainable AI, and finally a live deployed web application on Netlify."

---

### Slide 2 — Problem Statement & Dataset Challenges (~50 seconds)
> "Our task is **3-class sentiment classification**—predicting whether a Bangla book review is **Negative (0)**, **Neutral (1)**, or **Positive (2)**—using the BanglaBook dataset containing **158,065 raw reviews**.  
> During Exploratory Data Analysis, we uncovered four critical issues that shaped our entire methodology:
> 1. **Severe Class Imbalance:** Almost **89.57%** of raw training reviews are Positive, only **6.12%** are Negative, and just **4.30%** are Neutral. Because of this, raw accuracy is misleading—a naive classifier predicting only 'Positive' gets **88.38%** accuracy while scoring only **0.3128 Macro F1**. That is why we chose **Macro F1** and **ROC AUC** as our primary metrics.
> 2. **Short & Capped Reviews:** The median review length is 10 words, **26.47%** of reviews are capped at exactly 255 characters, and 1,434 training rows contain only emojis or punctuation with no letters.
> 3. **Severe Data Leakage:** We discovered **37,821** duplicate rows in training, **414** unique texts with conflicting labels, and **5,877** exact overlapping reviews between the training and test splits. Without fixing this, models would memorize duplicates instead of generalizing."

---

### Slide 3 — Leakage-Controlled Cleaning & Preprocessing (~50 seconds)
> "To guarantee an honest evaluation, we built a two-stage cleaning and preprocessing pipeline:
> - In **Data Cleaning**, we applied Unicode NFC normalization, removed non-alphabetic rows, dropped 376 conflicting-label texts and 17,648 training duplicates, and removed all cross-split overlaps—leaving `63,858` training, `10,690` validation, and `31,209` test reviews.
> - In **Bangla Text Preprocessing**, we created dual tracks:
>   - For Classical ML and Deep Learning (`ml_text`), we built a Bangla-aware tokenizer preserving Unicode letters, vowel signs (*matras*), numbers, and ZWNJ/ZWJ joiners, reducing vocabulary from 164k to 98k. We also tested stopword removal while **protecting 19 sentiment-critical negation and intensifier words** like *না, নয়, নেই, কিন্তু, তবে, খুব, অনেক* so negations are never stripped, plus a rule-based suffix stemmer.
>   - For BanglaBERT (`bert_text`), we applied `csebuetnlp/normalizer` while keeping natural punctuation. Token-length analysis showed `max_length = 128` covers **99.99%** of reviews.
> - Finally, we ran a **second cross-representation leakage scrub** across all four text columns, producing completely leak-free splits: **61,091 Train**, **10,152 Validation**, and **31,209 Held-Out Test**."

---

### Slide 4 — Feature Engineering & Class Weighting (~40 seconds)
> "To handle the class imbalance, we computed balanced class weights (`Negative: 4.77`, `Neutral: 7.85`, `Positive: 0.38`) and benchmarked six sparse feature representations using Logistic Regression on the validation set.  
> Combining **50,000 word unigrams/bigrams** with **50,000 character 3-to-5-grams**—called **Combined TF-IDF (100k dimensions)**—achieved the highest baseline Macro F1 of **0.5432** (compared to 0.5035 for Bag-of-Words and 0.3128 for the majority baseline), because character n-grams capture Bangla morphological suffixes and spelling variations."

---

### Slide 5 — Baseline Models Comparison on Validation (~45 seconds)
> "Next, we benchmarked **eight baseline models** across three model families on the 10,152 validation reviews:
> - Among **Classical ML** models, **Linear SVM** led with **0.5626 Macro F1** and **0.8929 accuracy**, outperforming Logistic Regression (0.5432), Multinomial Naive Bayes (0.4973), and Random Forest (0.4758).
> - Among **Deep Learning** models trained from scratch on a T4 GPU (`BiGRU`, `TextCNN`, `BiLSTM`), **BiGRU** led with **0.5328 Macro F1** and **0.8231 accuracy**.
> - Finally, fine-tuning **`csebuetnlp/banglabert`** for 3 epochs on the T4 GPU jumped to **0.6355 Validation Macro F1** and **0.8427 ROC AUC**—beating the best Classical ML model by **+0.0729 Macro F1** because contextual self-attention understands negations and mixed clauses far better than TF-IDF or from-scratch embeddings."

---

### Slide 6 — Hyperparameter Tuning Across All Families (~50 seconds)
> "In **Stage 11**, we systematically tuned every model family—running 50 tuning trials total:
> - A key discovery was comparing raw inverse-frequency weights (`balanced`) against **square-root inverse-frequency weights (`sqrt_balanced`)** (`2.18, 2.80, 0.61`). Raw balanced weights forced models to over-predict minority classes at the cost of precision. Switching to `sqrt_balanced` and tuning regularization (`C`) boosted **Linear SVM** from 0.5655 to **0.5856** Test Macro F1, **Logistic Regression** to **0.5773**, **Multinomial NB** to **0.5542**, and **Tuned BiGRU** from 0.5313 to **0.5745** Test Macro F1 (+0.0432 gain!).
> - For **BanglaBERT**, post-hoc probability multiplier tuning (`[0.5, 0.4, 1.0]`) calibrated its decision boundaries on validation, raising validation Macro F1 from 0.6355 to **0.6517** and test Macro F1 from 0.6039 to **0.6255** (with **91.43%** test accuracy)."

---

### Slide 7 & Slide 8 — Multi-Family Ensemble Learning & Final Test Results (~55 seconds)
> "In **Stage 10 and Stage 12**, we combined diverse model families—`BanglaBERT`, `Tuned Linear SVM`, `Tuned Logistic Regression`, and `Tuned BiGRU`—using four ensemble strategies: Hard Voting, Equal Soft Voting, Optimized Weighted Soft Voting, and a **5-Fold Stratified Stacking Meta-Learner**.  
> On the completely untouched **31,209-review Held-Out Test Set**, our **Stacking Meta-Learner** achieved the **best overall performance across the entire project**:
> - **Test Macro F1:** **0.6302** (up from 0.6039 baseline BanglaBERT and 0.5655 baseline Linear SVM)
> - **Test Accuracy:** **91.10%** (with Equal Soft Voting reaching **91.65%** accuracy)
> - **Test ROC AUC:** **0.8581** (highest across all 13 model variants)
> Looking at Slide 8's confusion matrix and ROC curves, Stacking achieves **0.6633 Negative F1**, **0.2702 Neutral F1** (the highest Neutral F1 of any model), and **0.9572 Positive F1**."

---

### Slide 9 & Slide 10 — Explainable AI & Error Analysis (~50 seconds)
> "To make our models transparent, **Stage 13** analyzed both Classical ML weights and BanglaBERT predictions:
> - Linear SVM relies on strong lexical cues like *না*, *সবচেয়ে খারাপ*, and *লাগলো না* for Negative reviews, and *ভালো লাগছে* or *অসাধারণ* for Positive reviews—but can be fooled by spurious frequent words.
> - Using leave-one-out **`[MASK]` occlusion attribution** on BanglaBERT, we verified that BanglaBERT keys on genuine discourse modifiers—for example, highlighting **'তবে'** (*however*, +0.0225) and **'একটু'** (*a little*, +0.0539) when correctly predicting Neutral reviews.
> - In our **length-stratified error analysis**, BanglaBERT performs strongest on **Medium reviews (6–20 words)** with **0.6450 Macro F1** and only **10.27% error rate**, while **Short reviews (≤5 words)** show a **20.34% error rate** because 1–5 word reviews often lack context or contradict star ratings."

---

### Slide 11 — Web Deployment: Live Netlify Site, Streamlit & GitHub (~35 seconds)
> "For **Stage 14**, we deployed the project in two ways:
> 1. **Public Netlify Website (`https://banglabook-sentiment-analysis.netlify.app`):** Since Netlify hosts static/client-side web apps rather than Python servers, we quantized and exported our Tuned Linear SVM + Word & Character TF-IDF weights into a compact **1.17 MB JSON model** (`91.35%` test accuracy) that runs **100% inside the visitor's browser** with zero backend latency—complete with word-level contribution highlights, batch CSV scoring, and interactive benchmark charts.
> 2. **Full Python Streamlit App (`06_Streamlit_App/app.py`):** Runs both fine-tuned **BanglaBERT** (with `[MASK]` occlusion) and **Linear SVM** locally or on Streamlit Cloud.
> 3. Everything is open-sourced cleanly on GitHub at **`https://github.com/samivai/banglabook-sentiment-analysis`**."

---

### Slide 12 — Conclusion & Future Work (~25 seconds)
> "To conclude: strict leakage control ensured honest evaluation on 31,209 reviews; `sqrt_balanced` tuning and probability calibration boosted every model family; and combining Transformer, Linear, and Recurrent models via **Stacking** achieved our best **0.6302 Test Macro F1** and **0.8581 ROC AUC**. For future work, targeted data augmentation for the rare Neutral class (only 4.25% of training data) and focal loss can further close the Neutral F1 gap. Thank you—now let me quickly show you the live deployed website!"

---

## Part 2: Live Website Demo Walkthrough (`https://banglabook-sentiment-analysis.netlify.app`) (~1–2 minutes)

1. **Open the live Netlify URL:** `https://banglabook-sentiment-analysis.netlify.app`
   - Point to the 4 KPI cards at the top (`0.6302 Macro F1`, `0.6255 Calibrated BanglaBERT`, `91.35% Live JS Linear SVM`, `102,452 Clean Reviews`).
2. **Test 3 Bangla Reviews Live on Tab 1 (*Live Sentiment Analyzer*):**
   - Click **`বইটি অসাধারণ। আমার অনেক ভালো লেগেছে।`** → show **Positive** prediction, probability bars, and green highlights on *অসাধারণ* and *ভালো*.
   - Click **`বইটি একদম ভালো না। টাকা নষ্ট।`** → show **Negative** prediction and highlights on *ভালো না* / *নষ্ট*.
   - Click **`গল্পটা ভালো কিন্তু শেষটা খুব দুর্বল।`** → explain how mixed contrast (*কিন্তু*, *দুর্বল*) shifts the prediction toward **Neutral**.
3. **Show Tab 2 (*Batch CSV Analyzer*):**
   - Explain that users can upload any CSV with a `Review` column and download predictions locally in the browser without uploading private data to any server.
4. **Show Tab 3 (*Benchmarks & Charts*) & Tab 4 (*Explainability & Errors*):**
   - Scroll briefly through the Held-Out Test Comparison table (showing Stacking Meta-Learner at top `0.6302`) and click **`Open Interactive BanglaBERT HTML Report ↗`** to show the color-coded `[MASK]` occlusion report.

---

## Part 3: Anticipated Viva / Q&A Defense Cheat Sheet

1. **Q: Why did you remove duplicates and overlapping reviews—didn't that shrink the dataset?**  
   *A:* Raw data had 37,821 duplicate rows in train and 5,877 exact overlaps between train and test. Keeping them causes data leakage—models memorize test sentences and report artificially inflated scores. Removing them left 102,452 clean, leak-free reviews so our 0.6302 Macro F1 reflects genuine generalization.

2. **Q: Why is Macro F1 ~0.63 when Accuracy is ~91%?**  
   *A:* Because 89.58% of test reviews are Positive. A model gets ~90% accuracy just by predicting Positive well (Positive F1 = 0.9572), whereas Neutral makes up only 4.31% of the test set and often overlaps linguistically with mild Positive/Negative 3-star reviews (Neutral F1 = 0.2702). Macro F1 weights Negative, Neutral, and Positive equally (1/3 each), exposing minority-class difficulty honestly.

3. **Q: Why did `sqrt_balanced` outperform `balanced` class weights during tuning?**  
   *A:* Full inverse-frequency weighting gave Neutral a `7.85×` penalty and Negative `4.77×`, causing models to over-predict minority classes and suffer low precision. Taking the square root (`2.80×` Neutral, `2.18×` Negative) balanced precision and recall, lifting Tuned BiGRU (+0.0432 Macro F1), Tuned LR (+0.0338), and Tuned SVM (+0.0201).

4. **Q: Why did you deploy Linear SVM in JavaScript on Netlify instead of BanglaBERT?**  
   *A:* Netlify is a static/CDN platform and cannot run a persistent Python PyTorch server with 422 MB transformer weights. Exporting our Tuned Linear SVM (`1.17 MB` JSON, `91.35%` test accuracy) lets anyone run instant client-side Bangla predictions in any browser for free, while `06_Streamlit_App/app.py` in our GitHub repo provides full BanglaBERT inference.

5. **Q: Why did the Stacking Ensemble beat individual models?**  
   *A:* `BanglaBERT` captures deep contextual semantics and negation, `Linear SVM` / `Logistic Regression` capture exact word & character n-gram signals, and `BiGRU` captures sequential recurrence. Training a 5-fold out-of-fold Logistic Regression meta-learner over their probability outputs combines their complementary strengths—achieving the highest Test Macro F1 (`0.6302`) and ROC AUC (`0.8581`).
