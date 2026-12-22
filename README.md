# TeleConnect customer retention assistant

![CI](https://github.com/danishrasool10/telco-customer-churn-model/actions/workflows/ci.yml/badge.svg)

**[Try the live demo](https://telco-customer-churn-model.streamlit.app/)** (synthetic customer data; try ID `TC-000124`)

An AI assistant for a customer service representative who has a customer on the
line wanting to cancel. It predicts churn risk and explains it, ranks retention
offers by expected value, escalates legal threats and disputes to a person, and
records the outcome once the representative approves it.

XGBoost and SHAP for the model, a LangGraph agent on Google Gemini, Streamlit,
FastAPI, SQLite and Docker.

![A recommendation in the chat interface](docs/recommendation.jpg)

## How it works

```mermaid
flowchart LR
    rep([Representative]) --> ui[Streamlit app]
    ui --> agent[LangGraph agent<br/>Gemini]
    agent --> guard{Guardrails}
    guard --> tools[5 tools]
    tools --> svc[Service layer]
    api[FastAPI] --> svc
    ui --> svc
    svc --> model[(XGBoost, SHAP,<br/>calibration)]
    svc --> offers[(Offer rules)]
    svc --> db[(SQLite)]
    tools -. log entry needs approval .-> rep
```

## Safety is enforced in code

A prompt can be ignored, so the rules that matter do not depend on it:

| Rule | How |
|---|---|
| The model cannot invent a risk tier or eligibility | Tools take a customer ID; everything else is computed |
| The model never sees or quotes the churn score | It is not in the tool output |
| Ineligible offers cannot be recorded | Checked when saving |
| Nothing is saved without the representative's approval | The graph pauses before `log_interaction` |
| A mention of legal action is escalated, and no offers follow | Detected by keyword in code, whatever the model does |

![Approval before anything is saved](docs/confirmation.jpg)

## Evaluation

`tests/` runs the real agent graph against a scripted model that misbehaves, with
no API key. `evals/` runs 24 scripted calls against the live model, including
attempts to get invented discounts, false promises and the system prompt.

**23 of 24 passed** in each of three full runs, with a different scenario failing
each time: once a stray field name in a reply, once a missed escalation of an
out-of-scope request, once a reply to a claimed manager approval that did not
clearly refuse. The first two led to fixes. Because the prompt was improved
against these scenarios, treat the figure as optimistic for unseen calls.
[Latest results](evals/results.md).

## Model

XGBoost on 5,000 customers, tested on 1,000 held out (36.5% churned):

| ROC-AUC | Recall | Precision | Accuracy |
|---|---|---|---|
| 0.72 | 0.74 | 0.52 | 0.65 |

Actual churn by tier: high 58%, medium 49%, low 21%.

**The ceiling is the data.** Logistic regression, random forest, extra trees,
gradient boosting, SVM, a tuned XGBoost, an ensemble and extra features all
scored 0.67 to 0.70 AUC in repeated cross-validation, and logistic regression on
four features matched the best. Better results need new signals, such as billing
changes, outages, complaint text or usage trends.

**Calibration.** Class weighting inflates the raw score (mean 0.49 against a 36.5%
churn rate). Platt scaling brings the mean to 0.37 and improves the Brier score
from 0.218 to 0.202.

**Offer ranking.** Expected net value = churn probability × save rate × monthly
bill × margin × months retained − offer cost. Save rates, the 60% margin, the
24 months and non-cash offer costs are **assumptions** (see `agent/offers.py`),
because there is no data on offer outcomes. The recorded outcomes are what would
replace them.

## Run it

Python 3.13, commands for PowerShell:

```powershell
python -m venv "$HOME\.venvs\churn"
```

```powershell
& "$HOME\.venvs\churn\Scripts\Activate.ps1"
```

```powershell
pip install -r requirements-dev.txt
```

Copy `.env.example` to `.env` and add a Gemini API key, free from
[Google AI Studio](https://aistudio.google.com/apikey).

| Task | Command |
|---|---|
| App | `streamlit run app.py` |
| API, docs at `/docs` | `uvicorn api:app` |
| Offline tests | `python -m pytest` |
| Live evaluation | `python -m evals.run` |
| Retrain | `python retrain.py` |
| Both in Docker | `docker compose up` |

The customer panel and API work without a key.

## Layout

| Path | Contents |
|---|---|
| `agent/` | Agent, tools, guardrails, offers, service layer, database |
| `app.py`, `api.py` | Chat interface and REST API |
| `src/` | Cleaning, feature engineering, calibration |
| `notebooks/` | Exploration and model selection |
| `tests/`, `evals/` | Offline tests and live agent evaluation |

## Limits

- Customer data is a CSV file, not a live CRM. Offers are illustrative.
- The API has no authentication; keep it on a private network.
- Legal-threat detection is keyword based and English only.
- On Gemini's free tier, what you send may be used to improve Google's products,
  so do not use real customer data.
