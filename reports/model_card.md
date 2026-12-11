# Model card: payments fraud scoring

Trained on simulated data. Scores each transaction before authorisation.

## Purpose
Give every UPI, card, wallet and net-banking transaction a fraud probability and route it to approve, OTP step-up or manual review. First-party fraud and credit-risk decisions are out of scope.

## Data
- 6,000 customers, 5,500 merchants and payees, 983,521 transactions from Dec 2025 to Nov 2026, fraud rate 0.77%
- Train Dec to Jun, validate Jul to Aug (tuning, calibration, thresholds), test Sep to Nov
- Training labels are the fraud known by 1 Aug 2026, since real labels arrive late
- 85 features, all built from information available before authorisation

## Model
XGBoost (depth 5, 299 rounds, early stopping) with Platt-scaled probabilities. Compared against logistic regression, Isolation Forest and a hand-written rule set.

## Performance on Sep to Nov
| Metric | Value |
|---|---|
| PR-AUC | 0.827 (95% CI 0.816 to 0.840), logistic regression 0.593 |
| ROC-AUC / KS | 0.980 / 0.864 |
| Recall at 1% alert rate | 80.7% (precision 66.8%) |
| Predicted / actual fraud rate | 0.86 |

| Band | Transactions | Fraud captured | Observed fraud rate |
|---|---|---|---|
| Approve | 255,601 (97.0%) | 254 (12%) | 0.10% |
| Step-up (OTP) | 6,427 (2.4%) | 599 (27%) | 9.32% |
| Review / hold | 1,356 (0.5%) | 1,326 (61%) | 97.79% |

## Weak spots
- UPI scams look like normal behaviour on the customer's device, and an OTP does not stop a payment the customer approves. Payee checks, a hold on first payments and in-app warnings would help more than a better model.
- First-party fraud is almost invisible at transaction level.
- The fraud mix shifts over time (card testing fades, UPI scams grow) and PR-AUC slips in later months, so the model needs scheduled retraining.
- All results are from simulated data. Real performance would be lower.

## Fairness
False-positive rate was checked by gender, age band, city tier and segment. Dropping `age` and `city_tier` evens out the burden on genuine customers and costs 0.025 PR-AUC.

## Monitoring
Score and feature PSI (look above 0.10, act above 0.25), monthly PR-AUC once labels mature (retrain on a 5 point drop), calibration ratio between 0.7 and 1.3, review rate within 30% of normal. Recent months are provisional until labels arrive.

## Thresholds
Step-up from p >= 0.0089, review from p >= 0.7356. They minimise expected cost with at most 0.6% of transactions reviewed. Re-tune if the cost assumptions change.
