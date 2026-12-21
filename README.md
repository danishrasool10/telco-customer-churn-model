# TeleConnect customer retention assistant

Helps a customer service representative during a call with a customer who may
cancel. Given a customer ID, it looks up the profile, predicts churn risk and
the reasons for it, lists the retention offers the customer qualifies for, logs
the outcome, and escalates legal threats and billing disputes to a person.

## Setup

Needs Python 3.13. The commands are for PowerShell.

```powershell
python -m venv "$HOME\.venvs\churn"
```

```powershell
& "$HOME\.venvs\churn\Scripts\Activate.ps1"
```

```powershell
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add a Gemini API key, free from
[Google AI Studio](https://aistudio.google.com/apikey). The default model is
`gemini-3.5-flash-lite`; set `GOOGLE_MODEL` to use another.

## Run

```powershell
streamlit run app.py
```

The customer panel works without an API key. The chat needs one.

```powershell
python -m pytest
```

The tests are offline. These call the live Gemini API:

```powershell
python -m scripts.smoke_gemini
```

## Layout

| Path | Contents |
|---|---|
| `app.py` | Chat interface |
| `agent/` | Agent, its five tools, offer rules, prompt and data formats |
| `src/data_cleaning.py` | Cleaning and feature engineering shared by training and the app |
| `retrain.py` | Rebuilds the model into `models/` |
| `notebooks/` | Exploration and model selection |
| `data/` | Customer dataset, including its quality problems |
| `tests/`, `scripts/` | Offline tests; live demo scripts |

Interactions and escalations are appended to `logs/` (not committed).

## Model

XGBoost, evaluated on 1,000 held-out customers (36.5% of whom churned):

| ROC-AUC | Recall | Precision | Accuracy |
|---|---|---|---|
| 0.72 | 0.74 | 0.52 | 0.65 |

Actual churn by risk tier: high 58%, medium 49%, low 21%. The score is for
ranking customers; it is not a calibrated probability.

### Why it is not higher

Logistic regression, random forest, extra trees, gradient boosting, SVM, a
tuned XGBoost, an ensemble and extra features were compared with repeated
cross-validation on the training set. All scored between 0.67 and 0.70 AUC, and
a logistic regression on just four features (tenure, satisfaction, support
tickets, month-to-month with low satisfaction) matched the best of them. The
available columns carry limited information about who leaves. Better results
would need new data, such as billing changes, outages, complaint text or usage
trends over time.

Moving the cut-off only trades one error for the other:

| Cut-off | Customers flagged | Precision | Recall |
|---|---|---|---|
| 0.35 | 82% | 42% | 95% |
| 0.45 | 60% | 50% | 81% |
| 0.50 | 52% | 52% | 74% |
| 0.60 | 26% | 57% | 41% |
| 0.65 | 8% | 63% | 14% |

## Known limits

- The customer data comes from a CSV file, not a live CRM.
- Offer eligibility rules and costs are illustrative.
- A high-risk customer can qualify for no offer (under 6 months on an annual
  contract).
