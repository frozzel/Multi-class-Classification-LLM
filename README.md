# Multi-class Classification: Predicting Obesity Levels

A scikit-learn project that predicts a person's obesity level (7 classes) from eating habits, activity and physical measurements. It compares two ways of extending logistic regression to many classes, **One-vs-All** and **One-vs-One**, and wraps the whole process in one reusable pipeline function.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white) ![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white) ![Matplotlib](https://img.shields.io/badge/Matplotlib_+_Seaborn-11557C?style=flat-square)

## Pipeline

```mermaid
flowchart LR
    D["Obesity level dataset<br/>(CSV)"] --> E["Explore<br/>class balance · missing values"]
    E --> S["StandardScaler<br/>numeric features"]
    S --> O["OneHotEncoder<br/>categorical features"]
    O --> SPLIT["Stratified train/test split<br/>80 / 20"]
    SPLIT --> OVA["Logistic Regression<br/>One-vs-All"]
    SPLIT --> OVO["Logistic Regression<br/>One-vs-One"]
    OVA --> M["Accuracy · feature importance"]
    OVO --> M
```

## What's in `app.py`

1. **Explore:** class distribution plot, missing-value check, summary statistics.
2. **Prepare:** scale continuous columns with `StandardScaler`, one-hot encode categorical columns (`drop='first'`), and label-encode the target.
3. **Train and compare:** One-vs-All (`multi_class='ovr'`) vs. `OneVsOneClassifier`, using a stratified split so every class is represented.
4. **Test robustness:** retrain with 10% and 30% test splits to see how accuracy holds up.
5. **Explain:** rank features by average coefficient size for both models.
6. **Automate:** `obesity_risk_pipeline(data_path, test_size)` runs all of the above in one call.

## One-vs-All vs. One-vs-One, in plain terms

- **One-vs-All** trains one model per class ("this class or not?") and picks the most confident. With 7 classes that's 7 models.
- **One-vs-One** trains a model for every pair of classes and takes a vote. With 7 classes that's 21 models. It's slower, but each model solves a simpler problem.

## Run it

```bash
git clone https://github.com/frozzel/Multi-class-Classification.git
cd Multi-class-Classification
pip install numpy pandas scikit-learn matplotlib seaborn
python app.py
```

---
Built by [Dennis Hickox](https://linkedin.com/in/dennis-hickox-1b0a10227) as part of the IBM AI Developer program · MIT License
