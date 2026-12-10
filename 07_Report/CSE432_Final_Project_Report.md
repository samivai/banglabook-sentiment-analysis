# CSE432 Final Project Report: Leakage-Controlled Bangla Sentiment Analysis on BanglaBook Reviews

**Project Folder:** `CSE432_Bangla_Sentiment_Analysis`  
**Task:** Three-Class Sentiment Classification (`Negative = 0`, `Neutral = 1`, `Positive = 2`)  
**Models Evaluated:** Classical ML (`Linear SVM`, `Logistic Regression`, `Multinomial Naive Bayes`, `Random Forest`), Deep Learning (`BiGRU`, `TextCNN`, `BiLSTM`), Transformer (`csebuetnlp/banglabert`), Hyperparameter-Tuned Models, and Multi-Family Ensembles (`Hard Voting`, `Equal Soft Voting`, `Weighted Soft Voting`, `5-Fold CV Stacking Meta-Learner`)

---

## 1. Executive Summary

This project builds and evaluates an end-to-end Bangla sentiment analysis pipeline across **15 project stages** on the **BanglaBook** review dataset (`158,065` raw reviews across Train, Validation, and Test splits). Exploratory Data Analysis uncovered severe class imbalance (89.57% positive, 6.12% negative, 4.30% neutral), 255-character review truncation in 26.47% of training samples, 37,821 duplicate training rows, 414 conflicting-label texts, and substantial cross-split overlap (including 5,877 train–test duplicates).

Through strict deduplication, conflict removal, and two-stage cross-representation leakage scrubbing, we constructed leak-free splits (`61,091` train, `10,152` validation, `31,209` test) and benchmarked baseline, hyperparameter-tuned, and ensemble models using **Macro F1** and **ROC AUC** as primary evaluation metrics.

On the held-out test set (`N = 31,209`), **Hyperparameter Tuning (Stage 11)** improved every model family (`Linear SVM`: `0.5655 → 0.5856`, `Logistic Regression`: `0.5435 → 0.5773`, `BiGRU`: `0.5313 → 0.5745`, and threshold-calibrated `BanglaBERT`: `0.6039 → 0.6255` Macro F1). **Ensemble Learning (Stage 10)** achieved the best overall generalization: a **5-Fold Stratified Stacking Meta-Learner** combining `BanglaBERT`, `Tuned Linear SVM`, `Tuned Logistic Regression`, and `Tuned BiGRU` reached **`0.6302` Macro F1**, **`0.9110` Accuracy**, **`0.9097` Weighted F1**, and **`0.8581` ROC AUC**. Word-level occlusion explainability and length-stratified error analysis demonstrate that BanglaBERT leverages contextual discourse markers (e.g., *তবে*, *একটু*) and performs best on medium-length reviews (`0.6450` Macro F1), while short ambiguous reviews (`<= 5` words) and minority `Neutral` reviews remain the primary bottleneck.

---

## 2. Dataset & Exploratory Data Analysis (Steps 1–2)

The raw dataset in `01_Dataset/raw/` consists of three splits with nine original columns:
- **Train:** `110,645` reviews (`99,110` positive [89.57%], `6,772` negative [6.12%], `4,763` neutral [4.30%])
- **Validation:** `15,806` reviews
- **Test:** `31,614` reviews

Key findings from `02_Exploratory_Data_Analysis.ipynb`:
- **Review Length:** Mean `17.54` words (`107.56` characters); median `10` words. Exactly `29,288` training reviews (`26.47%`) are `255` characters long, indicating an upstream character cap. `15,791` reviews are single-word and `1,434` contain no alphabetic letters (emoji/punctuation/numbers only).
- **Vocabulary:** `1,941,130` raw word tokens and `179,330` unique whitespace-separated tokens.
- **Data Quality & Leakage Risks:** `37,821` duplicate review occurrences in train, `414` unique texts with conflicting labels, `3,359` train–validation overlaps, `5,877` train–test overlaps, `1,686` validation–test overlaps, and `1,299` texts appearing in all three splits.

---

## 3. Data Cleaning & Bangla Text Preprocessing (Steps 3–4)

### 3.1 Data Cleaning (`03_Data_Cleaning.ipynb`)
1. Retained `["id", "Review", "sentiment", "label"]` and verified zero label mismatches (`negative=0`, `neutral=1`, `positive=2`).
2. Applied Unicode NFC normalization, stripped zero-width/BOM characters (`\u200b`, `\ufeff`), and collapsed whitespace (`clean_review`).
3. Removed reviews lacking alphabetic letters (`1,434` train, `245` validation, `405` test).
4. Removed `376` conflicting unique texts (`20,182` rows) and `17,648` exact duplicates from training.
5. Removed validation–test overlaps (`4,871` rows) and train–(val|test) overlaps (`7,523` rows).
   - **Cleaned Split Sizes:** Train `63,858` (57.71% retained), Validation `10,690` (67.63% retained), Test `31,209` (98.72% retained).

### 3.2 Bangla Text Preprocessing (`04_Bangla_Text_Preprocessing.ipynb`)
Four parallel text representations were generated:
- `ml_text`: URL removal, lowercasing, and Bangla-aware tokenization retaining Unicode Letters (`L`), Combining Marks (`M`), Numbers (`N`), ZWNJ (`\u200c`), and ZWJ (`\u200d`), reducing vocabulary from `164,174` (`clean_review`) to `98,077`.
- `no_stopwords_text`: Removed `33` high-frequency Bangla stopwords while explicitly **protecting `19` sentiment-critical negation and intensifier tokens** (e.g., *না, নয়, নয়, নেই, নি, নাই, কখনো, কিন্তু, তবে, যদিও, খুব, অনেক, অত্যন্ত, বেশি, কম, একদম, মোটেও, একেবারে*).
- `stemmed_text`: Rule-based Bangla suffix stripping (e.g., *গুলো, গুলি, টি, টা, এর, তে*), further reducing vocabulary to `93,010`.
- `bert_text`: Normalized via `csebuetnlp/normalizer` preserving natural punctuation and subword structure for `csebuetnlp/banglabert`. Token length analysis showed a mean of `33.07` subword tokens and `99.99%` coverage at **`max_length = 128`**.
- **Cross-Representation Leakage Scrub:** Removed any validation rows overlapping with test (`538` removed) and training rows overlapping with validation or test (`2,767` removed) across *all four* representations.

**Final Processed Splits:**
- **Train:** `61,091` (`54,225` positive [88.76%], `4,272` negative [6.99%], `2,594` neutral [4.25%])
- **Validation:** `10,152` (`8,972` positive [88.38%], `728` negative [7.17%], `452` neutral [4.45%])
- **Test:** `31,209` (`27,957` positive [89.58%], `1,908` negative [6.11%], `1,344` neutral [4.31%])

---

## 4. Feature Engineering & Class Imbalance Handling (Step 5)

To address severe class imbalance, balanced class weights were computed on the training set:
- **Negative (`0`):** `4.7668`
- **Neutral (`1`):** `7.8503`
- **Positive (`2`):** `0.3755`

Using class-weighted Logistic Regression (`C=1.0`) on validation (`N = 10,152`) against the majority-class baseline (`0.8838` Accuracy, `0.3128` Macro F1), six sparse feature representations were benchmarked:

| Experiment | Features | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **D - Combined TF-IDF** | **100,000** | **0.8384** | **0.5177** | 0.5876 | **0.5432** | **0.8551** |
| F - TF-IDF + Stopwords + Stemming | 50,000 | 0.8271 | 0.5134 | 0.5943 | 0.5401 | 0.8485 |
| B - Word TF-IDF (1–2 grams) | 50,000 | 0.8276 | 0.5128 | 0.5932 | 0.5396 | 0.8489 |
| E - TF-IDF + Stopword Removal | 50,000 | 0.8257 | 0.5114 | 0.5904 | 0.5372 | 0.8479 |
| C - Character TF-IDF (3–5 grams) | 50,000 | 0.7862 | 0.4874 | **0.5972** | 0.5141 | 0.8224 |
| A - Bag-of-Words | 30,000 | 0.7997 | 0.4771 | 0.5690 | 0.5035 | 0.8284 |

Combining 50k word unigrams/bigrams with 50k character 3–5-grams (`Combined TF-IDF`) achieved the strongest feature representation (`0.5432` Macro F1).

---

## 5. Modeling Results Across Paradigms (Steps 6–8)

### 5.1 Validation Set Comparison (`N = 10,152`)

| Model | Family | Features | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | ROC AUC | Train Time (s) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BanglaBERT** | Transformer | `bert_text (len=128)` | 0.8828 | **0.6215** | **0.6615** | **0.6355** | **0.8924** | **0.8427** | 839.56 |
| **Linear SVM** | Classical ML | Combined TF-IDF | **0.8929** | 0.5905 | 0.5425 | 0.5626 | 0.8851 | 0.7964 | 31.33 |
| **Logistic Regression** | Classical ML | Combined TF-IDF | 0.8384 | 0.5177 | 0.5876 | 0.5432 | 0.8551 | 0.8062 | 64.29 |
| **BiGRU** | Deep Learning | Word Emb (len=80) | 0.8231 | 0.5040 | 0.5918 | 0.5328 | 0.8449 | 0.7966 | 84.40 |
| **TextCNN** | Deep Learning | Word Emb (len=80) | 0.7925 | 0.5052 | 0.5907 | 0.5236 | 0.8288 | 0.7859 | 55.00 |
| **BiLSTM** | Deep Learning | Word Emb (len=80) | 0.7878 | 0.5083 | 0.5958 | 0.5221 | 0.8265 | 0.8010 | 103.55 |
| **Multinomial NB** | Classical ML | Combined TF-IDF | 0.7483 | 0.4771 | 0.6037 | 0.4973 | 0.7986 | 0.8074 | 0.32 |
| **Random Forest** | Classical ML | Word TF-IDF | 0.7721 | 0.4543 | 0.5618 | 0.4758 | 0.8061 | 0.7820 | 14.36 |

- **Classical ML (`06_Classical_Machine_Learning.ipynb`):** Linear SVM led Classical ML (`0.5626` Macro F1), outperforming Logistic Regression (`0.5432`), Naive Bayes (`0.4973`), and Random Forest (`0.4758`).
- **Deep Learning (`07_Deep_Learning_Models.ipynb`):** Trained from scratch with a 30,000-word vocabulary (`embed_dim=128`, `max_seq_len=80`) on a Tesla T4 GPU with early stopping. **BiGRU** (`0.5328` Macro F1, best at Epoch 6) outperformed TextCNN (`0.5236`) and BiLSTM (`0.5221`).
- **Transformer (`08_BanglaBERT_Transformer.ipynb`):** Fine-tuned `csebuetnlp/banglabert` for 3 epochs (`lr=2e-5`, `batch_size=32`, `fp16=True`, weighted `CrossEntropyLoss`). Best checkpoint at Epoch 2 achieved **`0.6355` Macro F1** (+0.0729 over Linear SVM and +0.1027 over BiGRU) and **`0.8427` ROC AUC**.

---

## 6. Held-Out Test Set Evaluation (Stage 9, `N = 31,209`)

The top models from each paradigm were evaluated once on the untouched `test_processed.csv` split (`1,908` Negative, `1,344` Neutral, `27,957` Positive):

| Model | Family | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | ROC AUC | Inference Time (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BanglaBERT** | Transformer | 0.8526 | 0.5965 | **0.6512** | **0.6039** | 0.8770 | **0.8340** | 35.54 |
| **Linear SVM** | Classical ML | **0.9053** | **0.6003** | 0.5441 | 0.5655 | **0.8963** | 0.8019 | **0.13** |
| **Logistic Regression** | Classical ML | 0.8202 | 0.5190 | 0.6129 | 0.5435 | 0.8501 | 0.8147 | 0.23 |
| **BiGRU** | Deep Learning | 0.8409 | 0.5011 | 0.5874 | 0.5313 | 0.8591 | 0.8037 | 2.14 |

### Class-wise Test Breakdown

| Model | Negative F1 (`n=1,908`) | Neutral F1 (`n=1,344`) | Positive F1 (`n=27,957`) |
| :--- | ---: | ---: | ---: |
| **BanglaBERT** | **0.6608** (P: 0.6710, R: 0.6509) | **0.2279** (P: 0.1571, R: 0.4152) | 0.9229 (P: 0.9614, R: 0.8874) |
| **Linear SVM** | 0.5528 (P: 0.5943, R: 0.5168) | 0.1898 (P: 0.2668, R: 0.1473) | **0.9538** (P: 0.9397, R: 0.9683) |
| **Logistic Regression** | 0.5277 (P: 0.4647, R: 0.6106) | 0.1993 (P: 0.1361, R: 0.3720) | 0.9034 (P: 0.9563, R: 0.8561) |
| **BiGRU** | 0.4570 (P: 0.3772, R: 0.5797) | 0.2194 (P: 0.1738, R: 0.2976) | 0.9173 (P: 0.9523, R: 0.8848) |

**Key Trade-off:** Linear SVM offers fast inference (`0.13s`), while **BanglaBERT** provides substantially stronger balanced performance across classes (`+0.1080` Negative F1 over baseline Linear SVM).

---

## 6.5 Hyperparameter Tuning & Multi-Family Ensemble Learning (Stages 10–11)

### 6.5.1 Systematic Hyperparameter Tuning (`10_Hyperparameter_Tuning_and_Ensemble.ipynb`)
Tuning regularization, class-weighting (`balanced` vs. `sqrt_balanced` vs. `mild`), smoothing, neural hidden size/dropout, and BanglaBERT probability multipliers (`[0.5, 0.4, 1.0]`) produced consistent gains across every model family:

| Model | Best Tuned Configuration | Baseline Val Macro F1 | Tuned Val Macro F1 | Tuned Test Macro F1 | Tuned Test Accuracy |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **BanglaBERT (Calibrated)** | `mult = [0.5, 0.4, 1.0]` | 0.6355 | **0.6517** | **0.6255** | **0.9143** |
| **Tuned Linear SVM** | `C = 0.1`, `cw = balanced` | 0.5626 | 0.5839 | 0.5856 | 0.9135 |
| **Tuned Logistic Regression** | `C = 0.5`, `cw = sqrt_balanced` | 0.5432 | 0.5834 | 0.5773 | 0.9125 |
| **Tuned BiGRU** | `hid=128, drop=0.40, lr=1e-3, cw=sqrt_balanced` | 0.5328 | 0.5706 | 0.5745 | 0.8968 |
| **Tuned Multinomial NB** | `alpha = 0.05`, `cw = sqrt_balanced` | 0.4973 | 0.5570 | 0.5542 | 0.8751 |

Using square-root inverse-frequency weights (`sqrt_balanced`) prevented minority-class over-prediction in Logistic Regression, Multinomial NB, and BiGRU, improving precision without sacrificing recall.

### 6.5.2 Multi-Family Ensemble Learning (Validation & Held-Out Test)
Four ensemble strategies combined predictions across `BanglaBERT`, `Tuned Linear SVM`, `Tuned Logistic Regression`, and `Tuned BiGRU`:

| Model | Family | Val Macro F1 | Test Accuracy | Test Macro Precision | Test Macro Recall | Test Macro F1 | Test Weighted F1 | Test ROC AUC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Ensemble - Stacking Meta-Learner** | Ensemble | 0.6472 | 0.9110 | 0.6378 | **0.6231** | **0.6302** | 0.9097 | **0.8581** |
| **Ensemble - Weighted Soft Voting** | Ensemble | 0.6481 | 0.9078 | 0.6297 | 0.6229 | 0.6262 | 0.9077 | 0.8525 |
| **BanglaBERT (Calibrated)** | Tuned | **0.6517** | 0.9143 | 0.6412 | 0.6128 | 0.6255 | **0.9106** | 0.8431 |
| **Ensemble - Equal Soft Voting** | Ensemble | 0.6376 | **0.9165** | **0.6524** | 0.5950 | 0.6190 | 0.9101 | 0.8523 |
| **Ensemble - Hard Voting** | Ensemble | 0.6228 | 0.9137 | 0.6489 | 0.5875 | 0.6139 | 0.9079 | 0.8539 |

- **Best Overall Model:** On the held-out test set (`N = 31,209`), the **5-Fold CV Stacking Meta-Learner** achieved the highest **Macro F1 (`0.6302`)** and **ROC AUC (`0.8581`)**, with per-class F1 scores of **Negative `0.6633`**, **Neutral `0.2702`**, and **Positive `0.9572`**.
- **Weighted Soft Voting** (`weights = [0.556 BERT, 0.222 SVM, 0.222 BiGRU]`) closely followed at `0.6262` Test Macro F1, while **Equal Soft Voting** achieved the highest raw accuracy (`0.9165`).

---

## 7. Explainability & Error Analysis (`05_Explainability/`)

1. **Classical ML Feature Weights (`classical_top_word_features.csv`):**
   - Linear SVM correctly assigns high negative weights to *না* (`2.634`), *সবচেয়ে খারাপ* (`2.402`), and *লাগলো না* (`1.899`), neutral weights to *গড়* (`2.126`) and *কিছুটা আলাদা* (`2.105`), and positive weights to *ভালো লাগছে* (`1.267`) and *অসাধারণ* (`0.977`). However, it also latches onto spurious domain/religious n-grams due to TF-IDF bag-of-words limitations.
2. **BanglaBERT Word-Level Occlusion Attribution (`banglabert_word_attributions.csv`, `banglabert_explainability_report.html`):**
   - Leave-one-out `[MASK]` perturbation shows BanglaBERT relies on meaningful contextual cues—for example, *তবে* (`+0.0225`) and *একটু* (`+0.0539`) in `Neutral` reviews, *বাজে* / *ফালতু* in `Negative` reviews, and *আলহামদুলিল্লাহ* (`+0.0056`) / *সহজ* in `Positive` reviews.
3. **Review Length Error Analysis (`error_analysis_by_length.csv`):**
   - **Short (`<= 5` words, `n = 12,199`):** `0.7966` Accuracy, `0.5733` Macro F1, `20.34%` Error Rate
   - **Medium (`6–20` words, `n = 7,321`):** **`0.8973` Accuracy**, **`0.6450` Macro F1**, **`10.27%` Error Rate**
   - **Long (`> 20` words, `n = 11,689`):** `0.8831` Accuracy, `0.6160` Macro F1, `11.69%` Error Rate
   - Short reviews carry the highest error rate (`20.34%`) because 1–5 word expressions lack disambiguating context, whereas medium-length reviews achieve the highest Macro F1 (`0.6450`).

---

## 8. Interactive Deployment (`06_Streamlit_App/`, `netlify_site/` & GitHub)

Two complementary deployment interfaces were built and published:
- **Live Public Website (Netlify):** Hosted at `https://banglabook-sentiment-analysis.netlify.app`, running the **Tuned Linear SVM** (`1.17 MB` exported TF-IDF + SVM weights in pure client-side JavaScript, `91.35%` Test Accuracy) with instant single-review predictions, green/red word-contribution highlights, batch CSV scoring, interactive benchmark tables, and Explainable AI visualizations.
- **Full Python Streamlit Application (`06_Streamlit_App/app.py`):** Supports dual-engine local/server inference with fine-tuned **BanglaBERT** (`csebuetnlp/banglabert` + leave-one-out `[MASK]` occlusion explainability) and **Linear SVM**, batch CSV scoring, and results dashboard.
- **GitHub Repository:** Published at `https://github.com/samivai/banglabook-sentiment-analysis`.

---

## 9. Limitations & Future Work

- **Neutral Class Ambiguity:** Across all architectures, the `Neutral` class (`4.25%` of training data) yielded the lowest F1 (`0.2279` on test for BanglaBERT), reflecting inherent subjectivity between 3-star neutral and mild positive/negative reviews.
- **Short Review Noise & 255-Char Truncation:** Future work could explore focal loss or label smoothing, data augmentation / oversampling specifically for `Neutral` reviews, and ensemble blending between BanglaBERT and Linear SVM.
