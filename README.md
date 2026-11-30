# Drought Intelligence — Ethiopia

A Streamlit dashboard for the **Agricultural Drought Risk Prediction and Recommendation System in Ethiopia**.

## 1. Important: add the fitted model

The Python training script (`untitled0.py`) is not itself the trained model. After successfully running the training workflow, its final save step creates:

- `outputs/ethiopian_drought_risk_model.joblib`
- `outputs/model_metadata.json`

Copy those two files into the `outputs/` folder in this repository. The app searches `outputs/`, the repository root, and `models/` for the model file.

Expected repository structure:

```text
drought-intelligence/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
└── outputs/
    ├── ethiopian_drought_risk_model.joblib   # add your generated model
    └── model_metadata.json                   # add generated metadata
```

Do not commit the Excel training dataset unless you have permission to share it. The dashboard does not need the training workbook after the model artifact has been created.

## 2. Fix the training script's dataset path

In the training script, the dataset settings are `DATA_PATH = "data(2).xlsx"` and `SHEET_NAME = "Enhanced_Dataset"`, but the load statement currently uses `pd.read_excel('data.xlsx')`. Change it to:

```python
df = pd.read_excel(DATA_PATH, sheet_name=SHEET_NAME)
```

Run the training notebook/script successfully. Confirm that the `.joblib` and metadata files were created inside `outputs/`.

## 3. Run locally

Python 3.10 or 3.11 is recommended. Use the same scikit-learn and XGBoost versions used to train the serialized model where possible.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install and run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 4. Deploy on Streamlit Community Cloud

1. Create a GitHub repository.
2. Upload `app.py`, `requirements.txt`, `README.md`, `.gitignore`, `.streamlit/config.toml`, and the two generated files in `outputs/`.
3. Open Streamlit Community Cloud: https://share.streamlit.io/
4. Sign in with GitHub and select **New app**.
5. Select your repository, branch, and `app.py` as the main file.
6. Deploy.

If the model is too large for GitHub's normal file-size limits, use Git LFS or private object storage and adapt the app to download the model securely. Do not place private credentials in the source code.

## 5. Dashboard pages

- Overview Dashboard — model summary and evaluation metrics from metadata.
- Drought Prediction — enter farm/climate conditions and obtain category probabilities.
- Crop Recommendation — show the project's provisional rule-based suggestions.
- Model Performance — show saved test/CV metrics and location holdout results.
- About & Limitations — explain model scope and responsible use.

## 6. Research limitations

- The model predicts the drought labels supplied in the workbook. Independent verification of drought events is still needed.
- The workbook has no observation date, so future-season or future-year validation is not available.
- The app's crop/action recommendations are provisional rules from the project code, not outputs learned by the classifier.
- Validate recommendations with Ethiopian agricultural extension professionals before field use.
- A high classification score does not by itself prove real-world drought forecasting ability.

## 7. Model compatibility and security

A `joblib` model is a Python pickle-based artifact. Only load model files that you created or trust. Serialized scikit-learn/XGBoost models may not be compatible across different library versions; use the same versions as the training environment whenever possible.
