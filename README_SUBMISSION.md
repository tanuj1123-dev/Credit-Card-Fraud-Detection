# CreditGuard — Credit Card Fraud Detection & Risk Analytics

## Project status
This is an **academic machine-learning prototype** built with a synthetically generated dataset. It is not connected to a bank, payment gateway, card network, or live transaction feed. Predictions are model estimates, not confirmed fraud decisions.

## Run the Streamlit application
Open a terminal in this folder and run:

```bash
python -m pip install -r requirements.txt
streamlit run 9_streamlit_app.py
```

Then open `http://localhost:8501`.

**Submission-day tip:** The ZIP already includes the generated CSV files, trained model and scaler. Do not rerun steps 1–8 unless you intentionally want to regenerate/retrain the project. Start the Streamlit app directly.

## Optional: run the FastAPI service
Open a second terminal in this same folder:

```bash
python -m uvicorn 10_fastapi_app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for the API documentation. Keep Streamlit and FastAPI in separate terminals. The Streamlit dashboard does not require FastAPI to run.

## Current dataset
- 5,000 generated transaction rows
- 6 columns: `amount`, `time`, `merchant_type`, `card_type`, `international`, `fraud`
- 4,750 genuine-labelled rows (95%)
- 250 fraud-labelled rows (5%)
- Fraud labels were generated using assumptions in `1_data_collection.py`; the patterns are not learned from real bank records.

## Current model
- Random Forest Classifier
- 100 trees (`n_estimators=100`)
- Maximum tree depth: 15
- SMOTE is applied to the training split in the supplied workflow
- StandardScaler is fitted on training data and then applied to test data

## Saved held-out test metrics
The included model and saved test set produce these results at a 0.50 classification threshold:

| Metric | Result |
|---|---:|
| Accuracy | 96.10% |
| Precision | 57.33% |
| Recall | 86.00% |
| F1 score | 68.80% |
| ROC-AUC | 0.983 |
| PR-AUC / Average Precision | 0.781 |

Confusion matrix (actual rows; predicted columns):

| | Predicted genuine | Predicted fraud |
|---|---:|---:|
| Actual genuine | 918 | 32 |
| Actual fraud | 7 | 43 |

These scores describe only the held-out portion of this synthetic dataset. They should not be represented as expected performance on real-world credit-card transactions.

## Dashboard pages
1. **Overview:** dataset class counts and test-set metrics.
2. **Analyze Transaction:** single synthetic-schema prediction and risk probability.
3. **Bulk Analysis:** upload CSV containing the five model input columns and download scored output.
4. **Model Performance:** metrics, confusion matrix, ROC curve, precision-recall curve and feature importance.
5. **Project & Methodology:** dataset schema, workflow, limitations and session prediction history.

## Bulk CSV format
Required numeric columns (column order can vary):

```csv
amount,time,merchant_type,card_type,international
1200,10,2,1,0
8500,2,1,0,1
```

## Important limitations / future work
- Replace the synthetic dataset with a documented real dataset (for example, the public European credit-card fraud dataset) before making real-world performance claims.
- That real dataset has a different schema (`Time`, `Amount`, `V1`–`V28`, `Class`); the current five-field transaction form cannot be used unchanged with it.
- Evaluate on a strictly held-out, naturally imbalanced test set; report precision, recall, F1, ROC-AUC and especially PR-AUC, not accuracy alone.
- Add threshold selection, model calibration, drift monitoring, secure deployment, privacy controls and human review before any operational use.
