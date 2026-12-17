# 🩺 Diabetes Prediction: Fine-Tuned Recall with XGBoost, SMOTE & Streamlit

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.4.2-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-red?style=flat)
![SMOTE](https://img.shields.io/badge/Imbalance-SMOTE-4051B5?style=flat)
![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Handling-150458?style=flat&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Array%20Ops-013243?style=flat&logo=numpy&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat)

## 📌 Overview

This repository predicts whether a patient is likely to have diabetes from eight clinical measurements. It combines a research notebook (`ml-prediction-diabetic-fine-tune-code.ipynb`) with a Streamlit app that serves the tuned model through a simple input form. The work focuses on three questions. Which model handles this data well, how many diabetic patients does it actually catch, and what does that cost in false alarms.

The notebook covers the full pipeline in one place. It runs exploratory data analysis, invalid-zero cleaning, a stratified train and test split, feature scaling, SMOTE oversampling, a 6-model classification benchmark under 5-fold cross-validation, a `GridSearchCV` search over 216 XGBoost configurations optimized for recall, and a final evaluation on the test set. The scaler and tuned model are then saved and reused by the app.

The data is the Pima Indians Diabetes Database, originally from the National Institute of Diabetes and Digestive and Kidney Diseases and shared through the UCI Machine Learning Repository. This project uses the [Kaggle copy by mragpavank](https://www.kaggle.com/datasets/mragpavank/diabetes). The notebook is also published on Kaggle: **[Open the notebook](https://www.kaggle.com/code/viochristian/ml-prediction-diabetic-fine-tune-code)** For a study that replicates a paper's methodology for academic comparison, see the [Research Replication Repo](https://github.com/viochris/Diabetes-prediction-paper-replication).

> **Note:** This is an educational and portfolio project. It is not a medical device and must not be used for diagnosis or treatment decisions.

### ✨ Key Features
* 📊 **Exploratory data analysis.** Summary statistics, an invalid-zero audit, a correlation heatmap, class distribution plots, and feature importance.
* 🥊 **6-model benchmark.** Logistic Regression, Random Forest, XGBoost, Gaussian Naive Bayes, K-Nearest Neighbors, and Decision Tree, all compared under the same 5-fold setup.
* ⚙️ **Recall-focused tuning.** 216 XGBoost configurations across 5 stratified folds, for 1,080 fits in total.
* ⚖️ **Class imbalance handling.** SMOTE balances the training set, and no synthetic samples are added to the test set.
* 🖥️ **Interactive web app.** Eight health inputs, a color-coded result, and the probability of the predicted class.
* 💾 **Serialized, reusable artifacts.** The fitted scaler and tuned model are exported with `joblib`, so the app runs without retraining.

---

## 🎯 Context & Problem Statement

Diabetes screening is not an ordinary classification task. The two types of mistakes do not carry the same weight. A false alarm usually leads to a follow-up test, while a missed case can leave someone untreated. A model therefore has to be judged by more than its accuracy.

### 🏥 The Problem
1. **Missing values are disguised as zeros.** `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` contain zeros that are physiologically implausible. `Insulin` alone has 374 of them out of 768 records. Training on these values as real measurements would mislead the model.
2. **The classes are imbalanced.** Only 268 of 768 records (about 35%) are diabetic, so a model can look reasonably accurate while favoring the majority class.
3. **Accuracy hides missed patients.** A single accuracy figure does not show how many diabetic patients were classified as healthy.
4. **A notebook is hard to use.** Someone who does not write code cannot easily get a prediction from a notebook.

### 💡 The Solution
1. 🧼 **Cleaning invalid zeros.** The zeros are converted to `NaN` and filled with the column mean.
2. ⚖️ **Balancing the training data.** SMOTE turns the 400 vs. 214 training split into 400 vs. 400.
3. 🎯 **Optimizing for recall.** `GridSearchCV` uses `scoring='recall'`. On the test set, the final model catches 43 of 54 diabetic cases (79.6%), while 30 of 100 non-diabetic cases are flagged by mistake.
4. 🖥️ **Serving through an app.** A Streamlit form turns the saved model into something anyone can try.

---

## 🧩 Tech Stack Highlights

| Layer | Tool | Role |
| :--- | :--- | :--- |
| **Data source** | [Pima Indians Diabetes Database](https://www.kaggle.com/datasets/mragpavank/diabetes) | 768 records with 8 features and 1 binary target |
| **Data processing** | Pandas, NumPy | Loading, cleaning, and imputation |
| **Visualization** | Matplotlib, Seaborn | EDA plots and confusion matrices |
| **Preprocessing** | `MinMaxScaler` | Scales features, fitted on training data only |
| **Imbalanced data** | imbalanced-learn (`SMOTE`) | Oversamples the minority class |
| **Model benchmarking** | scikit-learn, XGBoost | 6-model comparison under 5-fold cross-validation |
| **Hyperparameter tuning** | `GridSearchCV`, `StratifiedKFold` | Recall optimization |
| **Final model** | `XGBClassifier` | The deployed prediction model |
| **Interface** | Streamlit | Web app for single predictions |
| **Serialization** | joblib | Persists the scaler and model |

---

## 📊 Quantitative Metrics

### 🥊 Baseline Model Benchmark (5-Fold Cross-Validation, Accuracy)

| Model | Mean Accuracy | Std |
| :--- | :---: | :---: |
| **Random Forest** | **0.8100** | 0.0222 |
| XGBoost | 0.7938 | 0.0304 |
| K-Nearest Neighbors | 0.7887 | 0.0283 |
| Decision Tree | 0.7500 | 0.0177 |
| Logistic Regression | 0.7375 | 0.0280 |
| Naive Bayes | 0.7263 | 0.0191 |

These scores come from SMOTE-resampled training data. Random Forest and Decision Tree have no fixed random seed in this benchmark, so their scores vary slightly between runs. The three strongest models were then checked on the test set.

### 🔎 Top Three on the Test Set (n=154, Macro Average)

| Model | Accuracy | Recall | Precision |
| :--- | :---: | :---: | :---: |
| **XGBoost (default)** | **75.97%** | **73%** | **74%** |
| Random Forest | 74.03% | 73% | 72% |
| K-Nearest Neighbors | 70.13% | 71% | 69% |

Random Forest led in cross-validation, but XGBoost performed better on the test set, so XGBoost was carried into tuning.

### ⚙️ Hyperparameter Tuning

| Parameter | Values searched | Selected |
| :--- | :--- | :---: |
| `n_estimators` | 100, 200 | 100 |
| `learning_rate` | 0.01, 0.1, 0.2 | 0.01 |
| `max_depth` | 3, 5, 7 | 5 |
| `subsample` | 0.8, 1.0 | 0.8 |
| `colsample_bytree` | 0.8, 1.0 | 1.0 |
| `gamma` | 0, 0.1, 0.2 | 0 |

The best cross-validation recall was **0.85**.

### 🏁 Final Model on the Test Set (n=154)

| Metric | Diabetic class | Macro Average |
| :--- | :---: | :---: |
| **Recall** | **79.63%** | 74.81% |
| **Precision** | 58.90% | 72.66% |
| **F1-score** | 67.72% | 72.53% |

Accuracy is 73.38% and ROC-AUC is 0.824.

| | Predicted non-diabetic | Predicted diabetic |
| :--- | :---: | :---: |
| **Actual non-diabetic** | 70 | 30 |
| **Actual diabetic** | 11 | 43 |

Compared with default XGBoost, tuning raised macro recall from 73% to 75%, while accuracy dropped from 75.97% to 73.38%. The test recall for the diabetic class (0.80) is lower than the cross-validation recall (0.85), partly because the validation folds contain synthetic samples.

---

## 🔍 Interpretability Highlights

| Feature | Importance |
| :--- | :---: |
| **Glucose** | **0.363** |
| BMI | 0.181 |
| Age | 0.101 |
| SkinThickness | 0.085 |
| Insulin | 0.082 |
| DiabetesPedigreeFunction | 0.075 |
| Pregnancies | 0.065 |
| BloodPressure | 0.048 |

* **Feature importance for the tuned XGBoost model.** `Glucose` is the strongest signal, followed by `BMI` and `Age`. These values show what the model relies on, not what causes diabetes.
* **Example prediction.** The input `6, 148, 72, 35, 168, 43.1, 2.288, 33` (in the feature order of the dataset) is predicted as diabetic with a probability of about 66%.

---

## 📷 Screenshots

### Web Application Interface
![Diabetes App UI](assets/diabetes_app_ui.png)
*Streamlit form for entering patient data and getting an instant prediction.*

---

## 📦 Output Artifacts

The notebook saves two files. The copies used by the app are stored in `models/`.

| File | Format | What it is |
| :--- | :--- | :--- |
| `scaler.joblib` | joblib | `MinMaxScaler` fitted on the training data |
| `model_hp_tune.joblib` | joblib | Recall-tuned XGBoost classifier |

---

## 🏗️ Architecture & Data Flow

### 🔄 End to End Flowchart

```mermaid
flowchart TD
    A["diabetes.csv (Kaggle dataset)"] --> B["Cleaning (zeros to NaN, mean imputation)"]
    B --> C["EDA (correlation heatmap, feature importance)"]
    C --> D["Stratified Train/Test Split (80/20)"]
    D --> E["MinMaxScaler (fitted on train only)"]
    E --> F["SMOTE (training set only)"]
    F --> G["6-Model Benchmark, 5-Fold CV"]
    G --> H["Test Check (Random Forest, XGBoost, KNN)"]
    H --> I["GridSearchCV on XGBoost (recall)"]
    I --> J["Test Evaluation"]
    J --> K["Serialization (joblib)"]
    K --> L["Streamlit App"]
```

### 📂 Project Structure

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
├── .gitignore
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 💻 Installation & Reproduction Steps

### 📋 Prerequisites
* **Python** 3.10 to 3.12
* **Package Manager** pip

### 🅰️ Run It on Kaggle (No Local Setup Needed)
Open the published notebook, where the dataset is read from `/kaggle/input/datasets/mragpavank/diabetes/diabetes.csv`.

**[Open the notebook on Kaggle](https://www.kaggle.com/code/viochristian/ml-prediction-diabetic-fine-tune-code)**

### 🅱️ Run It Locally

#### 1. Clone the Repository
```bash
git clone https://github.com/viochris/Diabetes-prediction-fine-tuned-project.git
cd Diabetes-prediction-fine-tuned-project
```

#### 2. Create and Activate a Virtual Environment
```bash
# macOS/Linux
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

#### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

#### 4. Run the App
Run this from the repository root, because the model paths are relative.
```bash
streamlit run app/app.py
```
Then open `http://localhost:8501`.

#### 5. Run the Notebook (Optional)
Download the dataset from Kaggle and change the path `/kaggle/input/datasets/mragpavank/diabetes/diabetes.csv` in the notebook to your local file.
```bash
jupyter notebook notebooks/ml-prediction-diabetic-fine-tune-code.ipynb
```

---

## ✅ Conclusion

This project shows a complete path from raw data to a working app. After cleaning the invalid zeros, balancing the training data, and tuning XGBoost for recall, the model catches about 80% of diabetic cases in the test set. That comes with a clear cost in false alarms, and the evaluation still has methodological gaps. The sections below list the strengths, the limitations, and what would need to change next.

---

## 💪 Strengths
* **Recall as the main goal.** The tuning target matches the needs of a screening scenario.
* **Careful preprocessing order.** The data is split before scaling and SMOTE, and the scaler only learns from training data.
* **Honest handling of zeros.** Implausible values are treated as missing.
* **Simple, separated code.** The interface, inference logic, and input handling live in different files.
* **Ready to run.** The trained artifacts are included.

---

## ⚠️ System Limitations

### 🏗️ Architectural Limitations
* **Hardcoded dataset path.** The notebook points to a Kaggle input path, so it has to be edited before running locally.
* **No missing-value handling in the app.** An entered 0 is used as a real value.
* **No automated tests or deployment.** The app has to be run locally.
* **Version sensitivity.** Serialized models may warn or fail with different library versions.

### 🔬 Model & Domain Limitations
* **Imputation leakage.** Column means are calculated on all 768 rows before the split.
* **Optimistic cross-validation.** SMOTE runs before the folds are created, so validation folds contain synthetic data.
* **Test set used for model choice.** XGBoost was picked using test results, so the final score is not fully independent.
* **Small and narrow dataset.** The 768 records come from female patients of Pima Indian heritage aged 21 and above, so results should not be generalized to other groups.
* **Many false alarms.** Precision for the diabetic class is about 59%.
* **Uncalibrated probability.** The "Confidence" shown in the app is not a measured medical risk.
* **No per-patient explanation.** The app does not say why it reached a result.

---

## 🚀 Future Work
* **Build one pipeline.** Put imputation, scaling, SMOTE, and the model in an `imblearn` `Pipeline`, so every step is fitted inside each fold.
* **Select models by cross-validation only.** Keep the test set for one final evaluation.
* **Tune the decision threshold.** Choose the recall and precision balance on purpose.
* **Calibrate probabilities.** Use `CalibratedClassifierCV` and report a calibration curve.
* **Add SHAP or LIME.** Explain each prediction in the app.
* **Validate the inputs.** Reject or handle impossible values in the form.
* **Deploy and test.** Publish the app and add automated tests.
* **Use more diverse data.** Validate the model on a larger population.

---

## 📄 License
This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.

---
**Author:** [Silvio Christian Joe](https://www.linkedin.com/in/silvio-christian-joe)

*"Real-world data requires real-world validation strategies."*
