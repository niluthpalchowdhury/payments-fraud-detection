"""Reason codes: turn SHAP contributions into plain-English evidence an analyst (or regulator) can read."""
import numpy as np
import xgboost as xgb

_x = np.expm1  # features stored as log1p(...) are converted back to natural units for display

TEMPLATES = {
    "login_attempts_1h": lambda v: f"{v:.0f} login attempts in the last hour",
    "cust_cnt_1h": lambda v: f"{v:.0f} earlier transactions by this customer in the past hour",
    "cust_cnt_10m": lambda v: f"{v:.0f} earlier transactions in the past 10 minutes",
    "cust_amt_1h": lambda v: f"₹{v:,.0f} already spent in the past hour",
    "cust_amt_24h": lambda v: f"₹{v:,.0f} spent in the past 24h",
    "amount_to_mean": lambda v: f"Amount is {v:.1f}× this customer's usual spend",
    "amount_z": lambda v: f"Amount is {v:.1f} std-devs above the customer's norm",
    "log_amount": lambda v: f"Large amount (₹{_x(v):,.0f})",
    "cust_device_age_hrs": lambda v: f"Device first used by this customer only {_x(v):.1f}h ago" if _x(v) < 200 else "Device history",
    "is_new_device": lambda v: "Device never seen before for this customer",
    "device_new_customers_24h": lambda v: f"Device used by {v:.0f} different customers in 24h",
    "device_new_customers_7d": lambda v: f"Device used by {v:.0f} different customers in 7 days",
    "device_cum_customers": lambda v: f"Device shared across {v:.0f} customers",
    "dist_home_km": lambda v: f"{_x(v):,.0f} km from the customer's home",
    "dist_prev_km": lambda v: f"{_x(v):,.0f} km from the previous transaction",
    "speed_kmh": lambda v: f"Implied travel speed {_x(v):,.0f} km/h",
    "impossible_travel": lambda v: "Impossible travel between consecutive transactions",
    "ip_foreign": lambda v: "Foreign IP address",
    "is_night": lambda v: "Night-time transaction",
    "amt_round500": lambda v: "Round-figure amount (multiple of ₹500)",
    "amt_round100": lambda v: "Round-figure amount",
    "is_new_payee": lambda v: "First-time payee",
    "merch_new_payers_24h": lambda v: f"Payee received first-time payments from {v:.0f} customers in 24h",
    "merch_new_payers_7d": lambda v: f"Payee received first-time payments from {v:.0f} customers in 7 days",
    "merch_cum_payers": lambda v: f"Payee has collected from {v:.0f} first-time payers so far",
    "merch_age_days": lambda v: f"Payee account only {v:.0f} days old" if v < 400 else "Payee account age",
    "cust_merch_cnt_10m": lambda v: f"{v:.0f} earlier attempts on this merchant within 10 minutes",
    "cust_merch_cnt_1h": lambda v: f"{v:.0f} earlier attempts on this merchant in the last hour",
    "cust_failed_1h": lambda v: f"{v:.0f} failed attempts in the last hour",
    "cust_merch_failed_1h": lambda v: f"{v:.0f} failed attempts on this merchant in the last hour",
    "is_rooted_device": lambda v: "Rooted / jailbroken device",
    "velocity_ratio_24h": lambda v: f"Activity {v:.1f}× the customer's normal daily rate",
    "merch_high_risk": lambda v: "High-risk merchant",
    "is_new_merchant": lambda v: "First time at this merchant",
    "secs_since_prev_txn": lambda v: f"Only {_x(v):.0f}s since previous transaction" if _x(v) < 3600 else "Time since last transaction",
    "device_missing": lambda v: "No device fingerprint (card-present or unknown device)",
    "channel__CARD_ONLINE": lambda v: "Online card-not-present channel",
    "payment_method__WALLET": lambda v: "Wallet payment",
    "age": lambda v: f"Customer age {v:.0f}",
}


def human(feat, v):
    with np.errstate(all="ignore"):
        f = TEMPLATES.get(feat)
        return f(v) if f else f"{feat} = {v:.2f}"


def contributions(model, X):
    """Exact TreeSHAP values in log-odds (XGBoost native; avoids shap/XGBoost-3.x parsing issue). Last column of raw output is the bias."""
    return model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]


def reason_codes(model, X, k=3, min_contrib=0.2):
    cols = list(X.columns); contrib = contributions(model, X)
    order = np.argsort(-contrib, axis=1)[:, :k]; Xv = X.to_numpy(); out = []
    for i in range(len(X)):
        out.append(" · ".join(human(cols[j], Xv[i, j]) for j in order[i] if contrib[i, j] >= min_contrib))
    return out
