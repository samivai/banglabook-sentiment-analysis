# BanglaBook Sentiment Analysis — Streamlit App

Interactive web interface for predicting sentiment (`Negative`, `Neutral`, `Positive`) on Bangla book reviews with word-level occlusion explainability (`BanglaBERT`) and classical ML (`Linear SVM`) support.

## Setup & Run Locally

1. Ensure the trained model artifacts from Google Drive (`03_Models/BanglaBERT/`, `03_Models/Classical_ML/`, `01_Dataset/features/`), results (`04_Results/`), and explainability (`05_Explainability/`) are placed in the project root (`CSE432_Bangla_Sentiment_Analysis/`).
2. Install dependencies:
   ```bash
   pip install -r 06_Streamlit_App/requirements.txt
   ```
3. Launch the app from the project root:
   ```bash
   streamlit run 06_Streamlit_App/app.py
   ```
