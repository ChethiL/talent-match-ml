# Talent Match: Resume Hire/Reject Predictor

A machine learning system that predicts whether a candidate is likely to be marked "Hire" or "Reject" based on structured resume attributes, built for COM763 (Advanced Machine Learning).

## 🔗 Live App

[https://talent-match-ml-sqtqzp3r5fddirkvifsl2p.streamlit.app/](#)

## 📋 Overview

This project explores whether structured resume signals (experience, projects, education, certifications, job role, salary expectation) can predict recruiter hiring decisions, using a synthetic dataset of 1,000 candidate resumes.

**Problem type:** Binary classification (Hire = 1, Reject = 0)

## 📂 Repository Structure

```
talent-match-ml/
├── data/
│   └── AI_Resume_Screening.csv
├── talent_match_analysis.ipynb   # Full analysis notebook
├── app.py                        # Streamlit prediction app
├── model.pkl                     # Trained XGBoost model
├── feature_cols.pkl              # Feature column order (for inference)
├── requirements.txt
└── README.md
```

## 🧠 Approach

1. **Exploratory Data Analysis** — checked class balance, missing values, and feature distributions
2. **Data Leakage Check** — found that the `AI Score` column almost perfectly separated the two classes, indicating potential target leakage, and excluded it from model features
3. **Feature Engineering** — derived `Skills_Count`, `Has_Certification`, ordinal-encoded `Education`, and one-hot encoded `Job Role`
4. **Modeling** — trained and compared three classifiers:
   - Logistic Regression (baseline)
   - Random Forest
   - XGBoost (final selected model)
5. **Evaluation** — compared models using precision, recall, and F1-score, with particular attention to the minority "Reject" class due to class imbalance (81% Hire / 19% Reject)

## 📊 Results Summary

| Model | Accuracy | Precision (Reject) | Recall (Reject) | F1 (Reject) |
|---|---|---|---|---|
| Logistic Regression | 0.98 | 0.95 | 0.97 | 0.96 |
| Random Forest | 0.98 | 0.95 | 0.95 | 0.95 |
| XGBoost | 0.98 | 0.95 | 0.97 | 0.96 |

## 🚀 Running Locally

```bash
git clone https://github.com/YOUR_USERNAME/talent-match-ml.git
cd talent-match-ml
python -m venv venv
venv\Scripts\activate   # On Windows
pip install -r requirements.txt
streamlit run app.py
```

## ⚠️ Limitations

This model was trained on a small, synthetic dataset and should not be used for real hiring decisions without further validation, bias auditing, and human oversight. See the accompanying Model Card for a full discussion of limitations and responsible use.

## 📄 License

This project was created for academic purposes as part of COM763 (Advanced Machine Learning).
