# Payments Fraud Detection

Fraud detection and risk scoring on a simulated Indian payments platform (UPI, cards, wallets, net-banking). It covers the usual path from SQL analytics to a calibrated model and a decision policy: clean the data, build behaviour features, compare models, check fit, turn scores into probabilities, choose actions with a cost model, then explain, audit and monitor.

**The data is simulated.** I wrote a generator (`src/generate_data.py`) because I wanted modern payment types (UPI scams, mule accounts) and control over the fraud patterns. Results here show how the pipeline behaves, not how it would do on real traffic.

## Data

About 986k transactions from 6,000 customers over 12 months, around 0.8% fraud.

- Five fraud types: account takeover, card testing, UPI scams sent to mule payees, cloned cards, and first-party disputes
- Fraud mix changes over the year (card testing fades, UPI scams grow)
- Labels arrive late (disputes take up to ~75 days), so training uses only labels known at the time
- Messy on purpose: duplicate gateway retries, null device ids, inconsistent city casing
- Genuine customers also produce bursts and large purchases that look suspicious

## What's in it

| Notebook | Contents |
|---|---|
| `01_analytics_and_eda` | SQL KPIs, window functions, mule-account search, label delay, cleaning, EDA |
| `02_features_and_modeling` | Past-only features and a leakage test, rules vs logistic regression vs Isolation Forest vs XGBoost, over/underfitting check |
| `03_decisioning_and_monitoring` | Calibration, cost-based approve / OTP / review thresholds, SHAP reason codes, fairness check, drift monitoring |

Also: `sql/` (9 queries), `src/` (cleaning, features, shared helpers), `app/streamlit_app.py` (two-tab dashboard with portfolio charts and an alert queue), and `reports/model_card.md`.

## Results (test quarter, Sep to Nov, never used for tuning)

| Approach | PR-AUC | Recall at 1% alert rate |
|---|---|---|
| Hand-written rules | 0.21 | 27% |
| Isolation Forest | 0.25 | 34% |
| Logistic regression | 0.59 | 62% |
| XGBoost (regularised, calibrated) | 0.83 | 81% |

![Precision-recall curves](reports/figures/04_pr_curves.png)

## Things I found

- Random splits leak future patterns, so I train on Dec to Jun, tune on Jul to Aug and test on Sep to Nov.
- A leakage test rebuilds the features from truncated history and compares them with the full build. It caught a floating-point bug in one feature.
- Fit check: logistic regression underfits. A depth-14 XGBoost scores 1.0 on train but is no better out of time, so I used a regularised model.
- Calibration: the raw score overstates mid-range risk. Platt scaling fixes most of it and keeps the ranking intact.
- Decisions: a cost model with two caps (0.6% reviewed, 3% stepped up) picks the thresholds. Most of the value comes from the model. The 3-band policy adds a small gain.
- UPI scams are the biggest gap. They are over half of fraud value, and an OTP does not help when the victim approves the payment themselves. First-party fraud is mostly invisible to a transaction model.
- Fairness: dropping `age` and `city_tier` evens out how often genuine customers get challenged, but costs a few points of recall.
- Drift: score PSI stayed flat while PR-AUC slipped a few points, so monitoring inputs alone would have missed it.

![Calibration](reports/figures/06_calibration.png)

## Run it

```bash
brew install libomp      # macOS only, needed by XGBoost
bash run_all.sh          # creates .venv, generates data, builds features, runs the notebooks (~7 min)
.venv/bin/streamlit run app/streamlit_app.py
```

Data, models and most figures are generated, so they are not committed. The generator is seeded, so the same data comes out each run.

## Limitations

- Simulated data, so real performance would be lower and real fraud is messier
- Transaction-level model only, with no graph analysis, device intelligence or consortium data
- Cost assumptions in `src/common.py` are illustrative
- No latency or feature-store engineering; this is an offline project
