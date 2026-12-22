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

This repository predicts whether a patient is likely to have diabetes from eight clinical measurements. It combines a research notebook (`ml-prediction-diabetic-fine-tune-code.ipynb`) with a Streamlit app that serves the tuned model through a simple input form. The work focuses on three questions. Which model handles this data well, how many diabetic patients does it actually catch, and what does that cost in false alarms. In other words, the project does not stop at reporting one accuracy number, but looks closely at the kind of mistakes that matter in a health screening setting.

The notebook covers the full pipeline in one place. It runs exploratory data analysis, invalid-zero cleaning, a stratified train and test split, feature scaling, SMOTE oversampling, a 6-model classification benchmark under 5-fold cross-validation, a `GridSearchCV` search over 216 XGBoost configurations optimized for recall, and a final evaluation on the test set. The scaler and tuned model are then saved and reused by the app.

The dataset used in this project is the **Pima Indians Diabetes Database**, which was originally collected by the National Institute of Diabetes and Digestive and Kidney Diseases and was later shared through the UCI Machine Learning Repository. It contains 768 patient records, each with eight health measurements and one label that shows whether the patient has diabetes. The file used here is the [copy published on Kaggle by mragpavank](https://www.kaggle.com/datasets/mragpavank/diabetes).

If you want to read the code and its results without installing anything, the research notebook is also available online: **[open the notebook on Kaggle](https://www.kaggle.com/code/viochristian/ml-prediction-diabetic-fine-tune-code)**.

There is also a separate project that uses a different approach for academic comparison, in which the methodology of a research paper is reproduced step by step. You can find it in the [Research Replication Repo](https://github.com/viochris/Diabetes-prediction-paper-replication).

> **Note:** This is an educational and portfolio project. It is not a medical device and must not be used for diagnosis or treatment decisions.

### ✨ Key Features
* 📊 **Exploratory data analysis.** Summary statistics, an invalid-zero audit, a correlation heatmap, class distribution plots, and feature importance. This step shows what the data looks like and where its problems are before any model is trained, which explains why the later cleaning and balancing steps are needed. The findings from this stage are also the reason the preprocessing is designed the way it is, so it is worth reading before looking at the model scores.
* 🥊 **6-model benchmark.** Logistic Regression, Random Forest, XGBoost, Gaussian Naive Bayes, K-Nearest Neighbors, and Decision Tree, all compared under the same 5-fold setup. The models come from different families, from a simple linear model to tree ensembles, so the comparison shows which kind of approach suits this small tabular dataset. Each model is scored by its average accuracy and the variation between folds, which shows both how good and how stable it is on this data.
* ⚙️ **Recall-focused tuning.** 216 XGBoost configurations across 5 stratified folds, for 1,080 fits in total. The search tries different numbers of trees, learning rates, depths, and sampling ratios, and it keeps the combination that finds the most diabetic cases during cross-validation. Recall was chosen because, in a screening setting, it is usually more important to find the patients who have the condition than to avoid every false alarm.
* ⚖️ **Class imbalance handling.** SMOTE balances the training set, and no synthetic samples are added to the test set. This gives the model more examples of the diabetic class to learn from, while the test set still reflects the original class proportion. Keeping synthetic records out of the test set means the final scores describe how the model behaves on real records only.
* 🖥️ **Interactive web app.** Eight health inputs, a color-coded result, and the probability of the predicted class. The form is filled with an example patient by default, so you can press the button right away to see how the result is displayed. Because the form runs in a browser, you can change any value and submit it again to see how the model responds to a different set of measurements.
* 💾 **Serialized, reusable artifacts.** The fitted scaler and tuned model are exported with `joblib`, so the app runs without retraining. Because the saved files are already included in the repository, anyone who clones it can get a prediction without opening the notebook first. The app loads these files when it runs, so the scaling rules and the model stay the same from one prediction to the next.

---

## 🎯 Context & Problem Statement

Diabetes screening is not an ordinary classification task. The two types of mistakes do not carry the same weight. A false alarm usually leads to a follow-up test, while a missed case can leave someone untreated. A model therefore has to be judged by more than its accuracy.

### 🏥 The Problem
1. **Missing values are disguised as zeros.** `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` contain zeros that are physiologically implausible. `Insulin` alone has 374 of them out of 768 records. Training on these values as real measurements would mislead the model. A blood pressure or BMI of zero is not a possible measurement for a living patient, so these entries are best understood as data that was never recorded. If they are left as they are, the model may learn patterns that come from the recording gaps and not from the patients. Cleaning them is therefore one of the first steps that has to happen before any result from this data can be interpreted.
2. **The classes are imbalanced.** Only 268 of 768 records (about 35%) are diabetic, so a model can look reasonably accurate while favoring the majority class. A model that simply predicts "non-diabetic" for everyone would already be correct about 65% of the time, even though it would not find a single diabetic patient. This is why the minority class needs special attention during training and evaluation. Without any correction, the training process sees far more examples of healthy patients than of diabetic ones.
3. **Accuracy hides missed patients.** A single accuracy figure does not show how many diabetic patients were classified as healthy. Two models with similar accuracy can behave very differently, with one missing many more patients than the other. Recall for the diabetic class answers this directly, because it measures how many of the actual diabetic cases were found. For this reason, the README reports recall, precision, F1-score, and the confusion matrix together with accuracy.
4. **A notebook is hard to use.** Someone who does not write code cannot easily get a prediction from a notebook. They would have to set up Python, run the cells in order, and edit code just to try one set of values. That barrier keeps the result limited to people who already work with code. A small web form removes that barrier, because the only thing the user needs to provide is the set of measurements.

### 💡 The Solution
1. 🧼 **Cleaning invalid zeros.** The zeros are converted to `NaN` and filled with the column mean. The affected columns keep all of their rows, which matters because removing every incomplete record would shrink an already small dataset considerably. Mean imputation is simple, and its drawbacks are discussed in the System Limitations section.
2. ⚖️ **Balancing the training data.** SMOTE turns the 400 vs. 214 training split into 400 vs. 400. The new diabetic samples are synthetic points created between existing ones, not copies of real patients. They are only used for training, so the final test is still done on unmodified records.
3. 🎯 **Optimizing for recall.** `GridSearchCV` uses `scoring='recall'`. On the test set, the final model catches 43 of 54 diabetic cases (79.6%), while 30 of 100 non-diabetic cases are flagged by mistake. This choice accepts more false alarms in exchange for fewer missed patients, which is a reasonable direction for an early screening exercise. It is a trade-off and not a free improvement, as the lower accuracy of the tuned model shows.
4. 🖥️ **Serving through an app.** A Streamlit form turns the saved model into something anyone can try. The user fills in eight values, clicks the Predict button, and immediately sees the predicted class together with its probability. The app applies the same fitted scaler as the notebook before calling the model.

---

## 🧩 Tech Stack Highlights

| Layer | Tool | Role |
| :--- | :--- | :--- |
| **Data source** | [Pima Indians Diabetes Database](https://www.kaggle.com/datasets/mragpavank/diabetes) | 768 records with 8 features and 1 binary target. It is a widely used benchmark for binary classification on medical data |
| **Data processing** | Pandas, NumPy | Loading, cleaning, and imputation. These libraries prepare the raw table so that it can be safely used for training |
| **Visualization** | Matplotlib, Seaborn | EDA plots and confusion matrices. The plots make class balance, feature relationships, and error types easy to see |
| **Preprocessing** | `MinMaxScaler` | Scales features, fitted on training data only. Every feature is brought to a comparable range, which is important for distance-based models such as K-Nearest Neighbors |
| **Imbalanced data** | imbalanced-learn (`SMOTE`) | Oversamples the minority class. It creates new synthetic examples so that both classes are equally represented during training |
| **Model benchmarking** | scikit-learn, XGBoost | 6-model comparison under 5-fold cross-validation. All candidates are evaluated in the same way, so their scores can be compared directly |
| **Hyperparameter tuning** | `GridSearchCV`, `StratifiedKFold` | Recall optimization. The stratified folds keep a consistent class proportion in every split |
| **Final model** | `XGBClassifier` | The deployed prediction model. It combines many small decision trees, where each new tree tries to correct the errors of the earlier ones |
| **Interface** | Streamlit | Web app for single predictions. Users only need a browser to interact with the model once the app is running |
| **Serialization** | joblib | Persists the scaler and model. This separates training from serving, so the app never has to retrain the model |

---

## 🖥️ How the App Works

The app is a single page with one form. Values are only sent to the model when you click **🚀 Predict**, so the page does not rerun on every keystroke. The patient name is only used to label the result and has no effect on the prediction. The patient name is only used to label the result on screen, and it has no influence on the prediction itself.

### 📝 Input Fields

| Field in the app | Meaning | Default |
| :--- | :--- | :---: |
| Number of Pregnancies | How many times the patient has been pregnant | 6 |
| Glucose Level | Plasma glucose concentration two hours into an oral glucose tolerance test (mg/dL) | 148 |
| Blood Pressure | Diastolic blood pressure (mm Hg) | 72 |
| Skin Thickness | Triceps skin fold thickness (mm), an indicator of body fat | 35 |
| Insulin Level | Two-hour serum insulin (µU/mL) | 168 |
| BMI | Body weight in kilograms divided by the square of height in meters | 43.1 |
| Diabetes Pedigree Function | A score that summarizes the family history of diabetes | 2.288 |
| Age | Age in years | 33 |

### ⚙️ From Input to Result
1. **Collect.** `preprocess.py` puts the eight values in the same order as the columns used during training, because the model identifies each feature by its position. This matters because two values placed in the wrong order, such as age and blood pressure, would still be accepted by the model without any error, but the answer would be meaningless.
2. **Scale.** `model.py` applies the saved `MinMaxScaler`, so the values are on the same scale that the model learned from. The scaler is not fitted again on the new input, so a value entered in the app is transformed with exactly the same minimum and maximum that were stored during training.
3. **Predict.** The tuned XGBoost model returns class 0 (non-diabetic) or class 1 (diabetic). Behind that single answer, the model also produces a probability for each of the two classes, and the class with the higher probability is the one that is returned.
4. **Display.** The app shows the name, the predicted class in a green or red box, and the probability of that predicted class, labeled as "Confidence". The color makes the two outcomes easy to tell apart, while the percentage shows how strongly the model leans toward its answer. This percentage is not a medical measure of risk.

---

## 📊 Quantitative Metrics

### 🥊 Baseline Model Benchmark (5-Fold Cross-Validation, Accuracy)

| Model | Mean Accuracy | Std |
| :--- | :---: | :---: |
| **Random Forest** | **0.8225** | 0.0161 |
| XGBoost | 0.7938 | 0.0304 |
| K-Nearest Neighbors | 0.7887 | 0.0283 |
| Logistic Regression | 0.7375 | 0.0280 |
| Decision Tree | 0.7350 | 0.0327 |
| Naive Bayes | 0.7263 | 0.0191 |

These scores come from SMOTE-resampled training data. The three strongest models were then checked on the test set. Because synthetic samples also appear in the validation folds, these numbers are likely higher than what the models would achieve on completely new patients, so they are best used to compare the models with each other. The standard deviation column shows how much each score changes from one fold to another, so a smaller value indicates a more stable model.

### 🔎 Top Three on the Test Set (n=154, Macro Average)

| Model | Accuracy | Recall | Precision |
| :--- | :---: | :---: | :---: |
| **XGBoost (default)** | **75.97%** | **73%** | **74%** |
| Random Forest | 75.32% | 74% | 73% |
| K-Nearest Neighbors | 70.13% | 71% | 69% |

Random Forest led in cross-validation, but XGBoost had higher accuracy and precision on the test set (Random Forest was slightly ahead in macro recall), so XGBoost was carried into tuning. The differences between these two models are small on a test set of only 154 records, so the ranking should not be treated as a strong conclusion. The test check was used as a second opinion on the cross-validation ranking, and the fact that it was used to pick the model is listed under limitations.

### ⚙️ Hyperparameter Tuning

| Parameter | Values searched | Selected |
| :--- | :--- | :---: |
| `n_estimators` | 100, 200 | 100 |
| `learning_rate` | 0.01, 0.1, 0.2 | 0.01 |
| `max_depth` | 3, 5, 7 | 5 |
| `subsample` | 0.8, 1.0 | 0.8 |
| `colsample_bytree` | 0.8, 1.0 | 1.0 |
| `gamma` | 0, 0.1, 0.2 | 0 |

The best cross-validation recall was **0.85**. This is the average share of diabetic cases found across the five validation folds by the selected combination. The small learning rate and moderate depth mean that the model learns gradually and keeps each tree relatively simple. In total, the search fitted 1,080 models to reach this choice, since each of the 216 combinations was trained once for every fold.

### 🏁 Final Model on the Test Set (n=154)

| Metric | Diabetic class | Macro Average |
| :--- | :---: | :---: |
| **Recall** | **79.63%** | 74.81% |
| **Precision** | 58.90% | 72.66% |
| **F1-score** | 67.72% | 72.53% |

Accuracy is 73.38% and ROC-AUC is 0.824. ROC-AUC measures how well the model ranks diabetic patients above non-diabetic ones across all possible thresholds, where 0.5 is random guessing and 1.0 is perfect separation. The value of 0.824 shows that the model separates the two groups reasonably well, although there is still clear overlap between them.

| | Predicted non-diabetic | Predicted diabetic |
| :--- | :---: | :---: |
| **Actual non-diabetic** | 70 | 30 |
| **Actual diabetic** | 11 | 43 |

Compared with default XGBoost, tuning raised macro recall from 73% to 75%, while accuracy dropped from 75.97% to 73.38%. The test recall for the diabetic class (0.80) is lower than the cross-validation recall (0.85), partly because the validation folds contain synthetic samples. In practical terms, the confusion matrix shows that 11 diabetic patients were still missed, and 30 healthy patients would be asked to take a follow-up test that they did not need.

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

* **Feature importance for the tuned XGBoost model.** `Glucose` is the strongest signal, followed by `BMI` and `Age`. These values show what the model relies on, not what causes diabetes. Glucose standing out is consistent with its central role in how diabetes is identified, but the importance score does not say in which direction a value pushes an individual prediction. It is also worth remembering that features which are related to each other can share importance, so a lower score does not always mean that a measurement is irrelevant.
* **Example prediction.** The input `6, 148, 72, 35, 168, 43.1, 2.288, 33` (in the feature order of the dataset) is predicted as diabetic with a probability of about 66%. These are also the default values in the app form, so you can reproduce this result immediately after starting the app. This example is only a demonstration of how the app behaves, and it should not be read as a diagnosis of any real person.

---

## 📷 Screenshots

### Web Application Interface
![Diabetes App UI](assets/diabetes_app_ui.png)  
*Streamlit form for entering patient data and getting an instant prediction. After the Predict button is clicked, the result appears below the form, in a red box for a diabetic prediction or a green box for a non-diabetic one. The layout is kept deliberately simple, with one field for each of the eight measurements and one field for the patient name.*

---

## 📦 Output Artifacts

The notebook saves two files. The copies used by the app are stored in `models/`. Both files are required together, because the model expects input that has already been scaled by this particular scaler.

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
* **Python** 3.10 to 3.12 Using a version inside this range is recommended, because the pinned library versions in `requirements.txt` were chosen with these releases in mind and newer Python versions may fail to install some of them.
* **Package Manager** pip It is normally installed together with Python, and it is used to install every library listed in `requirements.txt` with a single command.

### 🅰️ Run It on Kaggle (No Local Setup Needed)
Open the published notebook, where the dataset is read from `/kaggle/input/datasets/mragpavank/diabetes/diabetes.csv`. This option is the quickest way to read the code, the charts, and the printed scores, because nothing has to be installed on your own computer.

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
Run this from the repository root, because the model paths are relative. If the command is started from inside the `app/` folder, the scaler and model files will not be found and the app will stop with an error.
```bash
streamlit run app/app.py
```
Then open `http://localhost:8501`. Streamlit usually opens this page in your default browser automatically, and you can stop the app at any time by pressing `Ctrl+C` in the terminal.

#### 5. Run the Notebook (Optional)
Download the dataset from Kaggle and change the path `/kaggle/input/datasets/mragpavank/diabetes/diabetes.csv` in the notebook to your local file. The dataset file is not included in this repository, so this step is needed only if you want to run the analysis and training again. The app itself works without it.
```bash
jupyter notebook notebooks/ml-prediction-diabetic-fine-tune-code.ipynb
```

---

## ✅ Conclusion

This project shows a complete path from raw data to a working app. After cleaning the invalid zeros, balancing the training data, and tuning XGBoost for recall, the model catches about 80% of diabetic cases in the test set. That comes with a clear cost in false alarms, and the evaluation still has methodological gaps. The sections below list the strengths, the limitations, and what would need to change next.

---

## 💪 Strengths
* **Recall as the main goal.** The tuning target matches the needs of a screening scenario. In a screening scenario, missing a patient is usually the more costly mistake, so the model is tuned with that priority in mind. The trade-off is reported openly, with the number of false alarms shown next to the number of diabetic patients that were found.
* **Careful preprocessing order.** The data is split before scaling and SMOTE, and the scaler only learns from training data. This prevents information from the test rows from influencing the scaling and the oversampling, although imputation is an exception that is listed under limitations. This order is a common source of mistakes, so getting it right makes the test results more meaningful.
* **Honest handling of zeros.** Implausible values are treated as missing. Treating them as missing is more realistic than letting the model believe that a patient has no blood pressure or body mass. The number of affected records is also reported, so readers can judge for themselves how large the problem is in this dataset.
* **Simple, separated code.** The interface, inference logic, and input handling live in different files. Each file has one clear job, which makes the project easier to read, test, and change. For example, the interface can be redesigned in `app.py` without touching the code that loads the model and runs the prediction.
* **Ready to run.** The trained artifacts are included. After installing the dependencies, a single command starts the app without any training step. This is convenient for reviewers and classmates who want to try the result first and read the notebook afterwards.

---

## ⚠️ System Limitations

### 🏗️ Architectural Limitations
* **Hardcoded dataset path.** The notebook points to a Kaggle input path, so it has to be edited before running locally. Running the notebook outside Kaggle will fail at the data loading cell until the path is pointed to a local copy of the file. This does not affect the Streamlit app, which only needs the saved files in `models/`, but it does matter for anyone who wants to reproduce the training on their own computer.
* **No missing-value handling in the app.** An entered 0 is used as a real value. This differs from the notebook, where zeros were replaced before training, so entering 0 for an unknown measurement can distort the result. A glucose or BMI of 0, for example, would be scaled and processed like any other number, and the app would still show a confident-looking answer without any warning.
* **No automated tests or deployment.** The app has to be run locally. Changes to the code have to be checked by hand, and there is no public demo for people who cannot install it. A change in a library or in the code could therefore break the app without being noticed until someone runs it manually.
* **Version sensitivity.** Serialized models may warn or fail with different library versions. Installing the exact versions from `requirements.txt` is the safest way to load them correctly. This is especially true for scikit-learn and XGBoost, so upgrading either of them is best followed by saving the artifacts again from the notebook.

### 🔬 Model & Domain Limitations
* **Imputation leakage.** Column means are calculated on all 768 rows before the split. The test rows therefore have a small influence on the values used to fill the training data, which can make the evaluation slightly optimistic. The fix is to calculate the means from the training rows only and then apply those same means to the test rows.
* **Optimistic cross-validation.** SMOTE runs before the folds are created, so validation folds contain synthetic data. Synthetic points are built from real neighbors that may sit in another fold, so the validation task becomes easier than it would be with truly unseen data. This helps explain why the recall measured during the search is higher than the recall measured on the test set.
* **Test set used for model choice.** XGBoost was picked using test results, so the final score is not fully independent. A cleaner design would choose the model using training data only and touch the test set a single time at the very end. The difference may be small, but it cannot be measured without a fresh set of data that played no part in any decision.
* **Small and narrow dataset.** The 768 records come from female patients of Pima Indian heritage aged 21 and above, so results should not be generalized to other groups. Men, younger people, and other populations are not represented, so the model has no evidence about how it would behave for them. A small sample also means that a handful of records can noticeably change the scores, so differences of a few percent should be read with caution.
* **Many false alarms.** Precision for the diabetic class is about 59%. Roughly four out of every ten patients flagged as diabetic in the test set were actually non-diabetic. In a real screening process, each of these cases would mean extra worry for the patient and the cost of a follow-up test.
* **Uncalibrated probability.** The "Confidence" shown in the app is not a measured medical risk. A value such as 66% shows how the model leans, but it does not mean that 66 out of 100 similar patients would have diabetes, especially after training on SMOTE-balanced data. For real health concerns, a proper test and a consultation with a medical professional are needed, whatever this app displays.
* **No per-patient explanation.** The app does not say why it reached a result. The user sees the class and its probability, but not which of the eight values contributed most to that particular answer. The feature importance table describes the model as a whole, so it cannot be used to explain one particular prediction.

---

## 🚀 Future Work
* **Build one pipeline.** Put imputation, scaling, SMOTE, and the model in an `imblearn` `Pipeline`, so every step is fitted inside each fold. This would remove both the imputation leakage and the optimistic cross-validation at the same time, and it would let the app handle missing values the same way as training does. The single fitted pipeline could also be saved as one file, which would make the app code simpler and harder to misuse.
* **Select models by cross-validation only.** Keep the test set for one final evaluation. The reported test score would then be a more trustworthy estimate of performance on new data. Nested cross-validation is one option if an estimate is also needed for the process of choosing and tuning the model.
* **Tune the decision threshold.** Choose the recall and precision balance on purpose. The current app uses the default 0.5 boundary, and moving it would let the number of missed cases and false alarms be adjusted to the intended use. The threshold should be chosen on validation data. A precision-recall curve would be a useful way to show the options before picking one of them.
* **Calibrate probabilities.** Use `CalibratedClassifierCV` and report a calibration curve. This would make the percentage shown in the app closer to a real likelihood, and therefore easier to interpret. The result of the calibration should be checked on data that was not used to fit it, so that the improvement is not overstated.
* **Add SHAP or LIME.** Explain each prediction in the app. Users could then see which measurements raised or lowered the score for their specific input. This would not make the model more accurate by itself, but it would make its answers much easier to question and to check.
* **Validate the inputs.** Reject or handle impossible values in the form. Clear warnings for values such as a glucose of 0 would stop the app from returning a confident answer for data that cannot be true. The form could also explain the expected range and unit of each measurement, which would help users avoid typing mistakes.
* **Deploy and test.** Publish the app and add automated tests. A hosted version would let people try the model without installing anything, and tests would catch errors when libraries are updated. The tests could start small, for example by checking that the saved files load and that a known input still produces the same prediction.
* **Use more diverse data.** Validate the model on a larger population. External validation on a different group of patients is the only way to know whether the patterns learned here hold more widely. A larger and more varied dataset would also make the test scores less sensitive to which records happen to fall into the test set.

---

## 📄 License
This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details. In short, you are free to use, modify, and share the code, as long as the original copyright notice and license text are kept with it.

---
**Author:** [Silvio Christian Joe](https://www.linkedin.com/in/silvio-christian-joe)

*"Real-world data requires real-world validation strategies."*
