# InsurePredict – Medical Insurance Cost Prediction Using Machine Learning

[Open the live Streamlit dashboard](https://insurepredict-aryan.streamlit.app/)

## Academic analysis

[Read the executed notebook](notebooks/insurance_analysis.ipynb) for the data audit, IQR fences, exploratory plots, feature comparison, tuning grid, residuals and subgroup analysis. [Test predictions](outputs/prediction_results.csv) contain 268 rows. [Model comparison](outputs/model_comparison.csv) reports fold averages and [permutation importance](outputs/feature_importance.csv) reports the change in test RMSE.

After the Windows setup below, run `.\.venv\Scripts\python -m pip install -r notebooks/requirements.txt`. Open the notebook in VS Code with the Jupyter extension, select the project's Python 3.13 environment and choose **Run All**. It retrains in a temporary directory and checks all three CSVs against the repository. The deployed pipeline stays untouched. Notebook packages are separate from Cloud dependencies.

Project 18 • Estimate billed charges from age, recorded sex, BMI, dependents, smoking and US region. This educational Streamlit / Plotly dashboard treats charges as annual USD for illustration. The source does not establish a billing period or currency. Monthly estimates divide by 12. Do not use for quotes, coverage or medical decisions.

## Run from the repository root

Use Python 3.13. On Windows select the project interpreter in VS Code, especially if python defaults to Python 2.

```powershell
& "$HOME\AppData\Local\Programs\Python\Python313\python.exe" -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python smoke.py
.\.venv\Scripts\python -m streamlit run app.py
```

The trusted Joblib pipeline is included. Only run `.\.venv\Scripts\python train_model.py` to rebuild it. Commit models and outputs together with changes to preprocessing.py or training. Never load unknown Joblib files.

## Data and methods

[Medical Cost Personal Dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance) from Brett Lantz's Machine Learning with R via the [CSV mirror](https://github.com/stedy/Machine-Learning-with-R-datasets). Kaggle lists [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/) and [Database Contents License](https://opendatacommons.org/licenses/dbcl/1-0/). The database and derived data are shared under those terms.

One exact repeat among 1,338 rows was excluded to prevent identical examples crossing splits. No missing values. High charges remain because they can be genuine. The 80/20 split and shuffled five-fold validation use seed 42. preprocessing.py creates age bands, adult BMI categories (kg/m²) and BMI × smoker automatically. Each fold learns median/mode imputation, scaling and one-hot categories from training rows. All targets exceed one, so percentage errors have stable denominators.

|Candidate|Reason and tradeoff|Five-fold RMSE original / extended|
|---|---|---|
|Mean|Constant benchmark ignores all variation|11689 / 11689|
|Linear|Interpretable additive fit misses thresholds|6124 / 4803|
|SVR|Smooth nonlinear kernel captures interactions but needs scaling|5085 / 4667|
|Forest|Averaged randomized trees handle thresholds but can fit noise|4894 / 4890|
|Boosting|Successive trees correct errors but depend on learning rate|4716 / 4718|

GridSearchCV tuned the lowest validation RMSE candidate. RBF SVR with C 30000, epsilon 100 and gamma 0.03 reached 4641.59 vs training 4615.67. The gap shows little evidence of severe overfitting. On 268 held-out records MAE was 1339.19, MSE 18069588.12, RMSE 4250.83, R² 0.9017 and MAPE 6.40%. Large errors matter despite the low typical error. See outputs for fold averages, individual test residuals and permutation results.

Smoking dominated permutation importance, then BMI and age. Dependents and region added much less. Recorded sex had an effect smaller than shuffle variability. This measures prediction reliance, not causes. Limited geography, binary categories and missing clinical context constrain generalization. Future work could assess subgroup errors and prediction intervals.

## Publish and update

At [Community Cloud](https://share.streamlit.io/) connect GitHub, create a public app from aryansingh1013/Medical-Insurance-Cost-Prediction, main, app.py and select Python 3.13 in advanced settings. Check logs and test Predict and Analytics after deployment.

```sh
git add .
git commit -m "Update analytics and trained pipeline"
git push origin main
```

Cloud tracks the branch. After a push check the build logs and refresh the public URL to confirm the changed behavior.

