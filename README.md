# Smart Canteen — ML-Based Food Demand and Waste-Risk Prediction

A Python and Streamlit application that uses supervised machine learning to estimate canteen food demand and classify the risk of food wastage.

> **Dataset note:** The project was developed and evaluated using a synthetic canteen dataset provided for academic use. The reported metrics describe performance on that dataset and should not be interpreted as proven performance in a real canteen.

## Project objectives

1. Predict the expected quantity of a selected food item to be sold.
2. Predict whether a proposed food preparation quantity has **High** or **Low** waste risk.
3. Compare classical machine-learning algorithms and evaluate their performance on a chronological holdout set.
4. Provide a simple browser-based interface for making predictions.

## Features

### Food demand prediction — Regression

- Uses a trained Linear Regression pipeline in the application.
- Predicts `qty_sold` (expected portions sold).
- Uses food, meal, price, campus, academic-calendar, weather and historical-sales information.

### Waste-risk prediction — Classification

- Uses a trained Balanced Logistic Regression pipeline in the application.
- Predicts `waste_risk` (`High` or `Low`).
- Accepts the proposed `qty_prepared` as an input because the risk label was constructed from the proportion of prepared food that was wasted.
- Uses a probability threshold of **0.55** for the full-feature classifier.

The risk label was constructed during model development as:

\[
\text{Waste Percentage} = \frac{\text{qty\_wasted}}{\text{qty\_prepared}} \times 100
\]

- `High`: waste percentage is at least 15%.
- `Low`: waste percentage is below 15%.

The 15% cutoff is a project assumption used to create the classification target. It is not a universal food-waste standard.

## Machine-learning workflow

```text
Synthetic Dataset
       |
       v
Data Understanding and Cleaning
       |
       v
Exploratory Data Analysis
       |
       v
Feature Engineering
       |
       +-------------------------------+
       |                               |
       v                               v
Demand Regression                Waste-Risk Classification
Target: qty_sold                 Target: waste_risk
       |                               |
       v                               v
Linear Regression                Logistic Regression
Ridge Regression                 K-Nearest Neighbors (KNN)
LASSO Regression                       |
       |                               |
       +---------------+---------------+
                       |
                       v
          Evaluation and Model Comparison
                       |
                       v
             Saved Model Pipelines
                       |
                       v
              Streamlit Application
```

## Algorithms evaluated

| Task | Algorithms evaluated | Model used by the app |
|---|---|---|
| Demand prediction | Linear Regression, Ridge Regression, LASSO Regression | Linear Regression |
| Waste-risk prediction | Balanced Logistic Regression, KNN | Balanced Logistic Regression |

The project also uses one-hot encoding for categorical variables, median imputation for missing numerical values, most-frequent imputation for missing categorical values, and standard scaling for numerical features. Preprocessing is stored inside the model pipelines.

## Dataset

Expected dataset location (when distribution is permitted):

```text
data/canteen_daily_item_records.csv
```

The supplied dataset contained 12,051 rows and 21 original columns. After removing 36 exact duplicate records, the cleaned dataset contained 12,015 records. It covered 15 July 2024 to 31 October 2026, with 684 recorded dates and 26 food items after food-name normalization.

The dataset includes fields describing:

- Date, day of week, meal type and food item
- Food category, vegetarian/non-vegetarian type and price
- Quantity prepared, quantity sold, leftover and wasted quantities
- Approximate student attendance and academic phase
- Holiday, examination and event indicators
- Maximum/minimum temperature and rainfall

Some rows have missing values. The training workflow handles missing values through preprocessing pipelines. Records without usable waste measurements are excluded when constructing the waste-risk classification target.

**Data sharing:** Before committing the CSV to a public repository, confirm that the teacher or data owner permits redistribution. If permission is not granted, do not upload the dataset. Keep it locally in `data/` and provide access instructions approved by the data owner instead. Do not describe synthetic observations as real canteen measurements.

## Repository structure

```text
Smart-Canteen-ML/
|
|-- app.py
|-- requirements.txt
|-- README.md
|-- .gitignore
|-- app_metadata.json
|-- package_versions.json
|
|-- data/
|   `-- canteen_daily_item_records.csv   # Include only if sharing is permitted
|
|-- models/
|   |-- demand_linear_regression.joblib
|   |-- ridge_regression.joblib
|   |-- lasso_regression.joblib
|   |-- waste_risk_full_logistic.joblib
|   `-- waste_risk_selected_logistic.joblib
|
|-- notebooks/
|   `-- 01_model_development.ipynb
|
`-- screenshots/
    |-- dashboard.png
    |-- demand_prediction.png
    `-- waste_risk_prediction.png
```

The application uses the full-feature Linear Regression and full-feature Balanced Logistic Regression bundles. The other model files are retained for comparison and experimentation.

## Installation and running the application

### Requirements

- Python **3.12.x** is the recommended environment for the committed model artifacts.
- Git
- The files in this repository, including the `models/` directory and JSON metadata files

The model artifacts were saved with specific versions of Python packages. To reduce compatibility problems, install the versions recorded in `package_versions.json` and `requirements.txt`. Do not blindly upgrade scikit-learn, NumPy or other model dependencies after installing the project.

### 1. Clone the repository

```bash
git clone https://github.com/pasta1205/Smart-Canteen-ML.git
cd Smart-Canteen-ML
```

### 2. Create a virtual environment

Create a separate environment on each computer. **Do not copy the `.venv` folder between Windows, macOS and Linux.**

#### Windows — PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this in the same terminal and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

#### macOS / Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

If `python3.12` is not found, install Python 3.12 using the operating system's trusted package manager or the official Python distribution, then repeat the command.

### 3. Install the dependencies

With the virtual environment activated:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Run the application

```bash
python -m streamlit run app.py
```

Open the local URL printed in the terminal, normally:

```text
http://localhost:8501
```

The application provides three navigation pages:

- **Dashboard** — project and model information
- **Food Demand Prediction** — estimated quantity sold
- **Waste-Risk Prediction** — High/Low waste-risk classification for a proposed preparation quantity

## Running on another device or operating system

The Streamlit application is browser-based. The Python application runs on a computer or server; users access its interface through a web browser.

- **Windows, macOS and Linux:** Install the same Python and dependency versions using the instructions above, then run Streamlit.
- **Phones and tablets:** They can access the application through a browser when the app is deployed to a reachable server or hosted platform. A local `localhost` address on the developer's computer is not automatically accessible from the phone.
- **Different operating systems:** Create a fresh virtual environment on that operating system. Do not transfer the developer's `.venv` directory.

The saved scikit-learn models use the `joblib` persistence format. The scikit-learn documentation states that loading persisted models across different scikit-learn versions is unsupported; it recommends recreating the training environment with matching dependency versions. Model files may be portable across operating systems when compatible Python and dependency versions are used, but this is not an unconditional guarantee. See the [scikit-learn model persistence guide](https://scikit-learn.org/stable/model_persistence.html).

**Important:** Cross-platform setup instructions are provided, but the project has been run and checked in the developer's Windows environment. macOS and Linux execution should be tested on the target machine; no software project can guarantee failure-free execution on every possible device or system configuration.

## Model evaluation results

The following are the recorded holdout-test results from the synthetic dataset. Regression error values are measured in portions.

### Regression — quantity sold

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 31.5381 | **45.4288** | **0.7243** |
| Ridge Regression | **31.3256** | 46.0848 | 0.7163 |
| LASSO Regression | 31.6545 | 46.5057 | 0.7111 |

Linear Regression is used by the application because it achieved the best RMSE and R² in the recorded test results. Ridge achieved a slightly lower MAE.

### Classification — waste risk

The positive class is `High`.

| Model | Threshold | Accuracy | Balanced Accuracy | High Precision | High Recall | High F1 | ROC-AUC | Average Precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Balanced Logistic Regression (full features) | 0.55 | 0.7078 | **0.7061** | **0.3750** | 0.7031 | **0.4891** | **0.7997** | **0.4906** |
| KNN (K=3, distance weighting) | 0.25 | 0.6470 | 0.6832 | 0.3287 | **0.7433** | 0.4559 | 0.7060 | 0.3542 |
| Balanced Logistic Regression (selected features) | 0.575 | 0.7114 | 0.6638 | 0.3609 | 0.5848 | 0.4463 | — | — |

The full-feature Balanced Logistic Regression is used by the application because it performed better on balanced accuracy, High-class precision, High-class F1, ROC-AUC and Average Precision than the KNN comparison. KNN had higher High-class recall. The selected-feature classifier had slightly higher overall accuracy but lower High-class recall and F1 than the full-feature classifier.

Accuracy alone is not sufficient for this classification task because the classes are imbalanced. The majority-class baseline achieved approximately 80.11% accuracy while detecting none of the High-risk records. The project therefore also reports balanced accuracy, precision, recall, F1, ROC-AUC and Average Precision.

These results are specific to the synthetic dataset, the chosen 15% waste-label cutoff and the chronological test split. They do not establish real-world canteen performance.

## Training notebook

The model-development notebook is located at:

```text
notebooks/01_model_development.ipynb
```

It documents data understanding, cleaning, EDA, feature engineering, chronological splitting, preprocessing, regression and classification experiments, threshold tuning, feature-importance analysis, evaluation and model export.

The notebook was originally developed in Google Colab and contains Colab-specific upload code. To rerun it as originally authored, open it in Google Colab and provide the CSV when its upload cell requests it. The Streamlit application does **not** need the notebook or the training dataset at runtime; it uses the saved model pipelines and metadata files.

## Team

- **Partha Sarathi Samanta**
- **Shreeya Paul**

## Responsible use and limitations

- The dataset is synthetic and may not represent actual student attendance, canteen sales or food-waste behaviour.
- The 15% waste-risk cutoff is a project-defined label rule.
- Predictions are estimates, not guarantees. Canteen staff should use operational judgement before deciding how much food to prepare.
- The classifier's false-positive and false-negative errors should be considered before using its risk label for operational decisions.
- Only load `.joblib` files from this trusted project repository. Joblib/pickle-based model files can execute code when loaded; do not load model files from unknown sources.

## References and documentation

- [scikit-learn — Model persistence](https://scikit-learn.org/stable/model_persistence.html)
- [Streamlit — Installation](https://docs.streamlit.io/get-started/installation)
- [Python — `venv` documentation](https://docs.python.org/3/library/venv.html)
