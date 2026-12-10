# CSE432: Leakage-Controlled Bangla Sentiment Analysis on BanglaBook Reviews

End-to-end 15-stage NLP project evaluating Classical ML, Deep Learning (`BiGRU`, `BiLSTM`, `TextCNN`), `BanglaBERT` (`csebuetnlp/banglabert`), Hyperparameter Tuning, Multi-Family Ensemble Learning, and Explainable AI (`05_Explainability/`).

## Folder Contents
- `02_Notebooks/`: Steps 2–11 Jupyter/Colab notebooks (`02_Exploratory_Data_Analysis.ipynb` through `10_Hyperparameter_Tuning_and_Ensemble.ipynb`)
- `04_Results/`: Evaluation metrics, tuning curves, ensemble results, confusion matrices, and ROC plots
- `05_Explainability/`: Linear SVM feature weights, BanglaBERT word-level occlusion attributions, length-stratified error analysis, and interactive `banglabert_explainability_report.html`
- `06_Streamlit_App/`: Interactive Streamlit web app (`app.py`, `requirements.txt`, `README.md`)
- `07_Report/`: Final report (`CSE432_Final_Project_Report.docx`, `CSE432_Final_Project_Report.md`)
- `08_Presentation/`: 12-slide presentation deck (`CSE432_Bangla_Sentiment_Analysis.pptx`, `Presentation_Slides.md`)

## Key Results (Held-Out Test Set, N = 31,209)
- **Ensemble — Stacking Meta-Learner (Best Overall):** `0.6302` Macro F1 | `0.9110` Accuracy | `0.8581` ROC AUC
- **BanglaBERT (Calibrated):** `0.6255` Macro F1 | `0.9143` Accuracy | `0.8431` ROC AUC
- **Tuned Linear SVM:** `0.5856` Macro F1 | `0.9135` Accuracy
- **Tuned BiGRU:** `0.5745` Macro F1 | `0.8968` Accuracy

## Quick Start (Streamlit App)
```bash
pip install -r 06_Streamlit_App/requirements.txt
streamlit run 06_Streamlit_App/app.py
```
*(The lightweight `Linear SVM` model and TF-IDF vectorizers are included in this package; to also enable `BanglaBERT` locally, copy `03_Models/BanglaBERT/` from Google Drive.)*
