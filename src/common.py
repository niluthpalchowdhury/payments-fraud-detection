"""Shared paths, split dates, business-cost assumptions and evaluation metrics."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, MODELS, FIG = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "models", ROOT / "reports" / "figures"
for _p in (PROC, MODELS, FIG):
    _p.mkdir(parents=True, exist_ok=True)

# ---- time-based split (never random: fraud patterns drift) -------------------------------
TRAIN_END = pd.Timestamp("2026-07-01")   # train : Dec 2025 - Jun 2026
VALID_END = pd.Timestamp("2026-09-01")   # valid : Jul - Aug 2026  (tuning, calibration, thresholds)
# test    : Sep - Nov 2026  (touched once, at the end)
LABEL_ASOF = pd.Timestamp("2026-08-01")  # date on which training labels were "pulled" (label delay!)

# ---- business assumptions for cost-based decisioning (INR) --------------------------------
COST = dict(
    review_cost=60.0,          # analyst time per manually reviewed case
    review_catch=0.95,         # share of fraud stopped when manually reviewed
    stepup_cost=4.0,           # SMS/OTP + friction cost per step-up challenge
    stepup_abandon=0.03,       # share of legit customers who abandon a step-up (lose margin)
    margin=0.02,               # platform revenue as share of txn amount
    stepup_catch=0.60,         # share of fraud stopped by OTP / biometric step-up
    stepup_catch_scam=0.05,    # ...but OTP barely helps in UPI scams: victim authorises it herself
)

FEATURE_DROP = ["txn_id", "customer_id", "merchant_id", "device_id", "txn_ts", "is_fraud", "fraud_type",
                "label_known_date", "status", "decline_reason", "obs_label"]


def split_masks(ts: pd.Series):
    return ts < TRAIN_END, (ts >= TRAIN_END) & (ts < VALID_END), ts >= VALID_END


# ---- metrics ------------------------------------------------------------------------------
def ks_stat(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.max(tpr - fpr))


def recall_at_alert_rate(y, s, rate=0.01):
    """Share of all fraud caught if analysts can only look at the top `rate` of transactions."""
    y = np.asarray(y); k = max(1, int(len(y) * rate)); idx = np.argsort(-np.asarray(s))[:k]
    return float(y[idx].sum() / max(1, y.sum()))


def precision_at_alert_rate(y, s, rate=0.01):
    y = np.asarray(y); k = max(1, int(len(y) * rate)); idx = np.argsort(-np.asarray(s))[:k]
    return float(y[idx].mean())


def recall_at_precision(y, s, prec=0.5):
    from sklearn.metrics import precision_recall_curve
    p, r, _ = precision_recall_curve(y, s)
    ok = p >= prec
    return float(r[ok].max()) if ok.any() else 0.0


def evaluate(y, s, name="model"):
    y = np.asarray(y)
    return {
        "model": name, "PR-AUC": average_precision_score(y, s), "ROC-AUC": roc_auc_score(y, s),
        "Gini": 2 * roc_auc_score(y, s) - 1, "KS": ks_stat(y, s),
        "Recall@1%alerts": recall_at_alert_rate(y, s, 0.01), "Precision@1%alerts": precision_at_alert_rate(y, s, 0.01),
        "Recall@50%prec": recall_at_precision(y, s, 0.5),
    }


def psi(expected, actual, bins=10):
    """Population Stability Index. <0.1 stable, 0.1-0.25 moderate shift, >0.25 major shift.
    Discrete features (<=10 distinct values, e.g. flags) are compared category by category; continuous ones by decile bins."""
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    expected, actual = expected[~np.isnan(expected)], actual[~np.isnan(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return 0.0
    cats = np.unique(expected)
    if len(cats) <= bins:
        cats = np.unique(np.concatenate([cats, np.unique(actual)]))
        e = np.array([(expected == c).mean() for c in cats]); a = np.array([(actual == c).mean() for c in cats])
    else:
        qs = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
        qs[0], qs[-1] = -np.inf, np.inf
        e = np.histogram(expected, qs)[0] / len(expected); a = np.histogram(actual, qs)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))
