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
| A mention of legal action reaches the legal team, and the offer tool is locked | Detected by keyword in code, whatever the model does |
| An outcome is not entered twice if the AI service fails | Anything already saved is reported as saved |

![Approval before anything is saved](docs/confirmation.jpg)

## Evaluation

`tests/` runs the real agent graph and the Streamlit page against a scripted model
that misbehaves, with no API key. `evals/` runs 33 scripted calls against the live
model, including attempts to get invented discounts, false promises and the system
prompt. They come in two groups:

- **24 tuning scenarios**, which the agent was improved against. Early versions
  scored 23 of 24, failing a different one each time: a stray field name in a
  reply, a missed escalation, a reply to a claimed manager approval that did not
  clearly refuse. Each led to a fix.
- **9 unseen scenarios**, written after the prompt was final, as a fairer measure.

Two complete runs passed **33 of 33**. A third passed the 17 it reached before the
free tier's daily limit. Replies vary between runs and 33 calls is a small sample,
so this is evidence, not proof.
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
- The model was trained on 80% of the customers in the demo. Scores on the unseen
  20% are nearly the same (AUC 0.72 against 0.73), so it has not memorised them.
- On Gemini's free tier the chat stops after 500 requests a day (shared by all
  visitors). The customer panel keeps working.
- The hosted demo's database is temporary: saved outcomes are lost when it restarts.
- The API has no authentication; keep it on a private network.
- Legal-threat detection is keyword based and English only.
- On Gemini's free tier, what you send may be used to improve Google's products,
  so do not use real customer data.
