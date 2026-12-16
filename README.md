# Diabetes Prediction: Recall-Tuned XGBoost with a Streamlit Screening App

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4.2-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-red?style=flat)
![imbalanced-learn](https://img.shields.io/badge/Imbalance-SMOTE-4051B5?style=flat)
![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Handling-150458?style=flat&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Array%20Ops-013243?style=flat&logo=numpy&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat)

## Overview

This repository predicts whether a patient is likely to have diabetes from eight clinical measurements. It contains two parts: a research notebook (EDA, cleaning, model comparison, hyperparameter tuning, evaluation) and a Streamlit app that serves the tuned model through a simple input form.

I tuned the final XGBoost model for recall because in screening, missing a diabetic patient is usually worse than raising a false alarm. On the test set it catches 43 of 54 diabetic cases (79.6%), but it also flags 30 of 100 non-diabetic cases.

*(For a study that replicates a paper's methodology for academic comparison, see the [Research Replication Repo](https://github.com/viochris/Diabetes-prediction-project).)*

> **Note:** This is an educational and portfolio project. It is not a medical device and must not be used for diagnosis or treatment decisions.

---

## Table of Contents

- [Problem and Solution](#problem-and-solution)
- [Key Features](#key-features)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Installation and Usage](#installation-and-usage)
- [Strengths](#strengths)
- [Limitations](#limitations)
- [Recommendations and Future Work](#recommendations-and-future-work)

---

## Problem and Solution

| Problem | Solution in this project | Remaining gap |
| :--- | :--- | :--- |
| Zeros in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` are physiologically implausible and really mean "missing" | Zeros are converted to `NaN` and filled with the column mean | The mean is computed before the train/test split |
| Only about 35% of records are diabetic, so a model can favor the majority class | SMOTE balances the training set (400 vs. 214 becomes 400 vs. 400) | SMOTE is applied before cross-validation |
| Accuracy alone hides missed diabetic cases | `GridSearchCV` is optimized with `scoring='recall'` | Higher recall costs precision and some accuracy |
| Features have very different numeric ranges | `MinMaxScaler` is fitted on the training set only and reused at inference | Tree-based models do not strictly need scaling |
| A notebook is hard to use for non-technical people | A Streamlit form returns a prediction and a probability score | The score is not calibrated |

---

## Key Features

* Exploratory data analysis: summary statistics, invalid-zero audit, correlation heatmap, class distribution, and feature importance.
* 6-model benchmark: Logistic Regression, Random Forest, XGBoost, Gaussian Naive Bayes, K-Nearest Neighbors, and Decision Tree.
* Recall-focused tuning: 216 XGBoost configurations across 5 stratified folds (1,080 fits).
* Untouched test labels: 20% of the data is held out with stratification, and no synthetic samples are added to it.
* Interactive app: eight health inputs, a color-coded result, and the probability of the predicted class.
* Reusable artifacts: the fitted scaler and tuned model are saved with `joblib`.

---

## Dataset

[Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database): 768 records of female patients of Pima Indian heritage, aged 21 and above. There are 500 non-diabetic and 268 diabetic records.

| Feature | Description | Zeros treated as missing |
| :--- | :--- | :---: |
| `Pregnancies` | Number of pregnancies | No |
| `Glucose` | Plasma glucose concentration, 2-hour oral glucose tolerance test | 5 |
| `BloodPressure` | Diastolic blood pressure (mm Hg) | 35 |
| `SkinThickness` | Triceps skinfold thickness (mm) | 227 |
| `Insulin` | 2-hour serum insulin (µU/ml) | 374 |
| `BMI` | Body mass index (kg/m²) | 11 |
| `DiabetesPedigreeFunction` | Score based on family history of diabetes | No |
| `Age` | Age in years | No |
| `Outcome` | Target: 1 = diabetic, 0 = non-diabetic | n/a |

---

## Methodology

```mermaid
flowchart TD
    A["diabetes.csv"] --> B["Zeros to NaN, mean imputation"]
    B --> C["EDA"]
    C --> D["Stratified 80/20 split"]
    D --> E["MinMaxScaler fitted on train only"]
    E --> F["SMOTE on training set only"]
    F --> G["6-model benchmark, 5-fold CV"]
    G --> H["Test check: Random Forest, XGBoost, KNN"]
    H --> I["GridSearchCV on XGBoost (recall)"]
    I --> J["Test evaluation"]
    J --> K["scaler.joblib and model_hp_tune.joblib"]
    K --> L["Streamlit app"]
```

---

## Results

### Baseline benchmark (5-fold CV accuracy on SMOTE-resampled training data)

| Model | Mean accuracy | Std |
| :--- | :---: | :---: |
| Random Forest | 0.8213 | 0.0222 |
| XGBoost | 0.7938 | 0.0304 |
| K-Nearest Neighbors | 0.7887 | 0.0283 |
| Logistic Regression | 0.7375 | 0.0280 |
| Decision Tree | 0.7300 | 0.0266 |
| Naive Bayes | 0.7263 | 0.0191 |

### Top three on the test set (n = 154, macro-averaged)

| Model | Accuracy | Recall | Precision |
| :--- | :---: | :---: | :---: |
| XGBoost (default) | 75.97% | 73% | 74% |
| Random Forest | 73.38% | 72% | 71% |
| KNN | 70.13% | 71% | 69% |

Random Forest led in cross-validation, but XGBoost performed better on the test set, so XGBoost was chosen for tuning.

### Tuned XGBoost (final model)

Best parameters: `learning_rate=0.01`, `max_depth=5`, `n_estimators=100`, `subsample=0.8`, `colsample_bytree=1.0`, `gamma=0`.

| Metric | Diabetic class (1) | Macro average |
| :--- | :---: | :---: |
| Recall | 79.63% | 74.81% |
| Precision | 58.90% | 72.66% |
| F1-score | 67.72% | 72.53% |

Accuracy is 73.38%, ROC-AUC is 0.824, and the best cross-validation recall is 0.85.

| | Predicted non-diabetic | Predicted diabetic |
| :--- | :---: | :---: |
| **Actual non-diabetic** | 70 | 30 |
| **Actual diabetic** | 11 | 43 |

Compared with default XGBoost, tuning raised macro recall from 73% to 75% while accuracy dropped from 75.97% to 73.38%. The cross-validation recall (0.85) is higher than the test recall (0.80), partly because the folds contain synthetic samples.

### Feature importance (tuned XGBoost)

| Feature | Importance |
| :--- | :---: |
| Glucose | 0.363 |
| BMI | 0.181 |
| Age | 0.101 |
| SkinThickness | 0.085 |
| Insulin | 0.082 |
| DiabetesPedigreeFunction | 0.075 |
| Pregnancies | 0.065 |
| BloodPressure | 0.048 |

Importance shows what the model relies on, not what causes diabetes.

---

## Tech Stack

| Layer | Tool | Role |
| :--- | :--- | :--- |
| Data processing | Pandas, NumPy | Loading, cleaning, transformation |
| Visualization | Matplotlib, Seaborn | EDA and confusion matrices |
| Preprocessing | scikit-learn (`MinMaxScaler`) | Feature scaling |
| Imbalanced data | imbalanced-learn (SMOTE) | Oversampling the minority class |
| Modeling | scikit-learn, XGBoost | Benchmarking and final classifier |
| Tuning | `GridSearchCV`, `StratifiedKFold` | Recall optimization |
| Serialization | joblib | Saving scaler and model |
| Interface | Streamlit | Web app |

---

## Project Structure

```text
├── app/
│   ├── app.py                                       # Streamlit interface
│   ├── model.py                                     # Artifact loading and inference
│   └── preprocess.py                                # Input ordering
├── assets/
│   └── diabetes_app_ui.png                          # App screenshot
├── models/
│   ├── scaler.joblib                                # Fitted MinMaxScaler
│   └── model_hp_tune.joblib                         # Tuned XGBoost model
├── notebooks/
│   └── ml-prediction-diabetic-fine-tune-code.ipynb  # Research notebook
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Installation and Usage

**Prerequisites:** Python 3.9 to 3.12 and pip.

```bash
git clone https://github.com/viochris/Diabetes-prediction-fine-tuned-project.git
cd Diabetes-prediction-fine-tuned-project

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt
pip install scikit-learn==1.4.2   # version used by the notebook
```

**Run the app** from the repository root, because the model paths are relative:

```bash
streamlit run app/app.py
```

Then open `http://localhost:8501`.

**Run the notebook** (optional):

```bash
pip install jupyter imbalanced-learn
jupyter notebook notebooks/ml-prediction-diabetic-fine-tune-code.ipynb
```

The notebook reads `/kaggle/input/pima-indians-diabetes-database/diabetes.csv`. Change this path when running locally.

### Example input

| Pregnancies | Glucose | BP | Skin | Insulin | BMI | DPF | Age | Output |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 6 | 148 | 72 | 35 | 168 | 43.1 | 2.288 | 33 | Diabetic (about 66%) |

---

## Screenshots

![Diabetes App UI](assets/diabetes_app_ui.png)

---

## Strengths

* Recall is treated as the main goal, which suits a screening scenario.
* The test set is separated before scaling and SMOTE, and the scaler is fitted on training data only.
* Invalid zeros are identified and handled instead of being used as real measurements.
* Several model families are compared before tuning.
* The app, inference logic, and input handling are in separate files.
* The trained artifacts are included, so the app runs without retraining.

---

## Limitations

### Methodology
* Imputation leakage: column means are calculated on all 768 rows before splitting.
* Optimistic cross-validation: SMOTE runs before the folds are created, so validation folds contain synthetic data.
* Test set used for model choice: XGBoost was picked using test results, so the final test score is not fully independent.
* Single split: 154 test rows are few, and metrics may shift with another random seed.

### Data
* Small dataset from one specific population (female, Pima Indian heritage, age 21+). Results should not be generalized to men or other populations.
* `Insulin` (about 49%) and `SkinThickness` (about 30%) have many missing values filled with a single mean.

### Model and application
* Many false alarms: precision for the diabetic class is about 59%.
* Uncalibrated score: the "Confidence" shown in the app is the model probability, not a medical risk. On the test set, the diabetic probability only ranged from about 0.20 to 0.79.
* No missing-value handling in the app: an entered 0 is used as a real value.
* No explanation of individual predictions.
* Version sensitivity: serialized models may warn or fail with different library versions.

---

## Recommendations and Future Work

1. Put imputation, scaling, SMOTE, and the model in one `imblearn` `Pipeline`, so each step is fitted inside every fold.
2. Select models using cross-validation only, and keep the test set for one final evaluation.
3. Compare SMOTE with `scale_pos_weight` or class weights.
4. Tune the decision threshold to choose a deliberate recall/precision balance.
5. Calibrate probabilities with `CalibratedClassifierCV` and report a calibration curve.
6. Add SHAP or LIME explanations for each prediction.
7. Add input validation and missing-value handling to the app.
8. Pin all dependency versions and save the XGBoost model in its native JSON format.
9. Validate on a larger, more diverse dataset.
10. Deploy the app and add automated tests.

---

## License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.

---

**Author:** [Silvio Christian Joe](https://www.linkedin.com/in/silvio-christian-joe)
