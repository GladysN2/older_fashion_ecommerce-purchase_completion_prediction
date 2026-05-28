# older_fashion_ecommerce-purchase_completion_prediction
ML classification study predicting online purchase behaviour among older fashion consumers — 93% accuracy, ROC-AUC 0.97
# 🛍️ Predicting Online Purchase Behaviour Among Older Fashion Consumers
### Machine Learning Classification Study | M.Sc. Data Science Dissertation

**Author:** Gladys Nwokasu · University of Gloucestershire · 2025–2026  
**Tools:** Python · scikit-learn · pandas · matplotlib · seaborn  
**Status:** ✅ Complete


## 📌 Project Overview

This project investigates whether machine learning can reliably predict **online purchase completion** among **Generation X and Baby Boomer** consumers in the U.S. fashion e-commerce sector — a demographic that is economically significant but historically under-researched in predictive analytics.

Using a dataset of **~50,000 customer records**, four classification models were developed, evaluated, and compared. A **Logistic Regression model** was selected as the final model, achieving **93% accuracy** and a **ROC-AUC of 0.97**, demonstrating that older consumers' purchase behaviour can be predicted with high reliability from behavioural, demographic, and platform-interaction signals.

> **Why this matters:** Older consumers represent significant purchasing power in fashion e-commerce, yet most behavioural prediction research focuses on younger demographics. This project provides a data-driven foundation for more targeted, age-informed engagement strategies.


## 🎯 Research Objective

To develop and evaluate a machine learning model that predicts whether an older fashion e-commerce customer will complete a purchase, using behavioural and demographic features available prior to transaction.

**Target variable:** `PurchaseStatus` — binary (Purchase / No Purchase)  
**Focus population:** Generation X and Baby Boomers (U.S. fashion e-commerce)


## 📊 Dataset

| Property | Detail |
|---|---|
| Source | E-commerce customer behaviour dataset |
| Total records | ~50,000 |
| Training set | 39,756 records |
| Test set | 9,939 records |
| Features (post-processing) | 22 |
| Class split | 58.2% No Purchase / 41.8% Purchase |

**Key features included:**
- Behavioural: `NumberOfPurchases`, `TimeSpentOnWebsite`, `LastPurchaseDaysAgo`
- Demographic: `AgeGroup` (engineered), `Gender`, `Location`
- Platform interaction: device type, session activity, loyalty indicators

**Data quality steps:**
- No missing values or duplicate records detected
- Logically invalid numeric values (negatives in `NumberOfPurchase`, `TimeSpentOnWebsite`, `CustomerTenureYears`, `LastPurchaseDaysAgo`) identified and removed
- Feature engineering: continuous `Age` binned into `AgeGroup` (Gen X / Baby Boomer) to align with research focus


## ⚙️ Methodology

Raw Data → EDA & Visualisation → Data Cleaning → Feature Engineering
→ ML Preprocessing → Model Development → Model Comparison → Final Model → Interpretation

**Preprocessing pipeline (scikit-learn):**
- Numerical features: `StandardScaler`
- Categorical features: `OneHotEncoder` (drop first, handle unknown)
- Train/test split: stratified 80/20 to preserve class distribution
- Scaler and encoder fitted on training data only — no data leakage


## 🤖 Models Developed & Compared

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** ⭐ | **0.93** | **0.90** | **0.92** | **0.91** | **0.97** |
| Gradient Boosting | 0.92 | 0.88 | 0.92 | 0.90 | — |
| Random Forest | 0.92 | 0.87 | 0.92 | 0.90 | — |
| Decision Tree | 0.90 | 0.84 | 0.93 | 0.88 | — |

> All metrics reported on held-out test set. Logistic Regression selected as final model for strongest overall performance combined with interpretability — critical for translating predictions into actionable business recommendations.


## 🏆 Final Model Performance

**Model:** Logistic Regression (sklearn Pipeline with full preprocessing)

Classification Report — Final Model (Test Set):

              precision    recall  f1-score   support

  No Purchase     0.95      0.94      0.94      6,118
     Purchase     0.90      0.92      0.91      3,821

    accuracy                          0.93      9,939
   macro avg      0.92      0.93      0.92      9,939
weighted avg      0.93      0.93      0.93      9,939
```

**Confusion matrix:** 5,724 true negatives · 3,498 true positives · 394 false positives · 323 false negatives


## 🔍 Key Findings

- **Behavioural features dominated predictions** — time spent on the website, number of previous purchases, and days since last purchase were the strongest predictors of purchase completion
- **Platform interaction signals** (session activity, device type) provided meaningful uplift alongside demographic variables
- **Class imbalance** (58/42 split) was handled through stratified sampling rather than resampling — the model performed robustly across both classes
- **Logistic Regression outperformed tree-based ensembles** on this dataset, likely due to the relatively linear relationship between standardised features and purchase probability


## 💡 Practical Recommendations

The final model supports real-world deployment scenarios:

1. **Targeted re-engagement** — identify older customers with low predicted purchase probability and trigger personalised outreach before they churn
2. **Conversion optimisation** — use predicted purchase probability scores to prioritise UX improvements for user segments most at risk of drop-off
3. **Loyalty strategy** — customers with high predicted purchase probability but long `LastPurchaseDaysAgo` represent a high-value re-engagement opportunity
4. **A/B testing prioritisation** — route high-probability purchasers into optimised checkout flows; test interventions on borderline-probability segments

---

## 🗂️ Repository Structure

├── Dissertation_notebook_Gladys_N.ipynb   # Full analysis notebook
├── README.md                              # This file
└── requirements.txt                       # Python dependencies


## 🛠️ Tech Stack

| Category | Libraries |
|---|---|
| Data manipulation | `pandas`, `numpy` |
| Visualisation | `matplotlib`, `seaborn` |
| Machine learning | `scikit-learn` |
| Models used | `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `GradientBoostingClassifier` |
| Preprocessing | `StandardScaler`, `OneHotEncoder`, `ColumnTransformer`, `Pipeline` |
| Evaluation | `accuracy_score`, `classification_report`, `roc_auc_score`, `RocCurveDisplay`, `PrecisionRecallDisplay` |


## ▶️ How to Run

```bash
# 1. Clone the repository
git clone https://github.com/GladysN2/[repo-name].git
cd [repo-name]

# 2. Install dependencies
pip install -r requirements.txt

# 3. Open the notebook
jupyter notebook Dissertation_notebook_Gladys_N.ipynb

## 👩‍💻 About

**Gladys Nwokasu** — M.Sc. Data Science candidate at the University of Gloucestershire, with a background in mathematics and financial data analysis. This project was completed as part of the M.Sc. dissertation in 2026.

📧 nwokasugladys@gmail.com  
🔗 www.linkedin.com/in/gladys-nwokasu-ba4a411b2


*This project was completed as part of an M.Sc. in Data Science at the University of Gloucestershire.*
