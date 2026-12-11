"""
Feature engineering for scoring a transaction before authorisation.

Every feature uses only information from before the transaction (earlier rows of the same
customer / device / merchant). Status, decline reason and labels are never used.

Rolling windows use sorted keys (entity * 1e10 + epoch seconds) and binary search, which is
much faster than pandas groupby.rolling on ~1M rows. notebook 02 checks it against a plain loop.
"""

import numpy as np
import pandas as pd

from .cleaning import load_clean
from .common import PROC

CAT_LEVELS = {
    "payment_method": ["UPI", "CREDIT_CARD", "DEBIT_CARD", "WALLET", "NETBANKING"],
    "channel": ["UPI_APP", "UPI_QR", "CARD_ONLINE", "CARD_POS", "WALLET_APP", "NETBANKING_WEB"],
    "category": ["grocery", "food_delivery", "fuel", "ecommerce", "bill_payment", "mobile_recharge", "travel",
                 "entertainment", "electronics", "jewellery", "healthcare", "dining", "p2p_transfer"],
    "segment": ["mass", "affluent", "premium"],
    "device_os": ["Android", "iOS", "Unknown"],
}
META_COLS = ["txn_id", "txn_ts", "customer_id", "merchant_id", "device_id", "is_fraud", "fraud_type", "label_known_date",
             "amount_inr", "segment", "gender", "cust_city", "category", "payment_method", "channel",
             "status", "decline_reason"]


def _prep(group_codes, ts):
    order = np.lexsort((ts, group_codes))
    c, s = group_codes[order], ts[order]
    key = c.astype(np.float64) * 1e10 + s
    return order, c, s, key


def window_features(group_codes, ts, values, windows):
    """For each row: count / sum of `values` over earlier rows of the same group within each window (sec)."""
    order, c, s, key = _prep(group_codes, ts)
    left_self = np.searchsorted(key, key, side="left")
    out = {}
    for name, v in values.items():
        cs = np.concatenate([[0.0], np.cumsum(np.asarray(v, float)[order])])
        for wname, w in windows.items():
            left = np.searchsorted(key, key - w, side="left")
            res = np.empty(len(key)); res[order] = cs[left_self] - cs[left]
            out[f"{name}_{wname}"] = res
    return out


def prior_stats(group_codes, ts, x):
    """Expanding (all earlier rows) count, mean, std of x within group, excluding the current row."""
    order, c, s, key = _prep(group_codes, ts)
    xs = np.asarray(x, float)[order]
    gs = np.searchsorted(c, c, side="left"); i = np.arange(len(c))
    # PER-GROUP running sums (groupby.cumsum) -- a single global cumsum accumulates float error across
    # unrelated customers, which made std depend on which *other* rows were in the table.
    s1 = pd.Series(xs).groupby(c).cumsum().to_numpy() - xs
    s2 = pd.Series(xs ** 2).groupby(c).cumsum().to_numpy() - xs ** 2
    n = i - gs
    mean = np.where(n > 0, s1 / np.maximum(n, 1), np.nan)
    var = np.where(n > 1, s2 / np.maximum(n, 1) - mean ** 2, np.nan)
    std = np.sqrt(np.clip(var, 0, None))
    # previous row's values within the group (for time/geo gaps)
    prev = np.where(n > 0, i - 1, -1)
    res = {k: np.empty(len(c)) for k in ("n", "mean", "std")}
    for k, v in (("n", n), ("mean", mean), ("std", std)):
        res[k][order] = v
    prev_idx = np.full(len(c), -1); prev_idx[order] = np.where(prev >= 0, order[np.maximum(prev, 0)], -1)
    return res, prev_idx


def haversine(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = (np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2)
    return 12742 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def build_features(t: pd.DataFrame) -> pd.DataFrame:
    t = t.sort_values(["txn_ts", "txn_id"]).reset_index(drop=True)
    ts = (t.txn_ts.astype("int64") // 10**9).to_numpy().astype(np.float64)
    amt = t.amount_inr.to_numpy(float)
    cust = pd.factorize(t.customer_id)[0]
    f = pd.DataFrame(index=t.index)

    # ---------------- time & amount ----------------
    f["hour"] = t.txn_ts.dt.hour; f["dow"] = t.txn_ts.dt.dayofweek
    f["is_weekend"] = (f.dow >= 5).astype(int)
    f["is_night"] = ((f.hour < 6) | (f.hour >= 22)).astype(int)
    f["day_of_month"] = t.txn_ts.dt.day
    f["log_amount"] = np.log1p(amt)
    f["amt_round100"] = (amt % 100 == 0).astype(int); f["amt_round500"] = (amt % 500 == 0).astype(int)

    # ---------------- customer baseline (expanding, past only) ----------------
    st, prev = prior_stats(cust, ts, amt)
    n = st["n"]
    f["cust_txn_idx"] = n
    f["cust_history_short"] = (n < 5).astype(int)
    mean, std = st["mean"], st["std"]
    f["amount_z"] = np.where(n >= 5, (amt - mean) / (std + 1.0), 0.0).clip(-10, 50)
    f["amount_to_mean"] = np.where(n >= 5, amt / (mean + 1.0), 1.0).clip(0, 200)
    has_prev = prev >= 0
    dt = np.where(has_prev, ts - ts[np.maximum(prev, 0)], 30 * 86400.0)
    f["secs_since_prev_txn"] = np.log1p(np.clip(dt, 0, 30 * 86400))
    f["account_age_days"] = (t.txn_ts - t.signup_date).dt.days.clip(lower=0)

    # ---------------- velocity (customer) ----------------
    W = {"10m": 600, "1h": 3600, "24h": 86400, "7d": 7 * 86400}
    failed = (t.status == "FAILED").to_numpy(float)
    ones = np.ones(len(t))
    vel = window_features(cust, ts, {"cnt": ones, "amt": amt, "failed": failed}, W)
    for k in ["cnt_10m", "cnt_1h", "cnt_24h", "cnt_7d", "amt_1h", "amt_24h", "amt_7d", "failed_1h", "failed_24h"]:
        f[f"cust_{k}"] = vel[k]
    first_ts = pd.Series(ts).groupby(cust).transform("min").to_numpy()
    span_days = np.maximum((ts - first_ts) / 86400.0, 7.0)
    f["velocity_ratio_24h"] = (f.cust_cnt_24h + 1) / (n / span_days + 0.5)
    f["amt_24h_to_mean"] = f.cust_amt_24h / np.clip(np.nan_to_num(mean, nan=1.0), 1, None)

    # same customer hitting the same merchant repeatedly (card-testing signature)
    cm = pd.factorize(t.customer_id + "|" + t.merchant_id)[0]
    cmv = window_features(cm, ts, {"cnt": ones, "failed": failed}, {"10m": 600, "1h": 3600})
    f["cust_merch_cnt_10m"], f["cust_merch_cnt_1h"], f["cust_merch_failed_1h"] = cmv["cnt_10m"], cmv["cnt_1h"], cmv["failed_1h"]

    # ---------------- novelty ----------------
    new_dev = (~t.duplicated(["customer_id", "device_id"])) & t.device_id.notna()
    new_mer = ~t.duplicated(["customer_id", "merchant_id"])
    f["is_new_device"] = (new_dev & (n >= 3)).astype(int)
    f["is_new_merchant"] = (new_mer & (n >= 3)).astype(int)
    f["is_p2p"] = (t.category == "p2p_transfer").astype(int)
    f["is_new_payee"] = f.is_new_merchant * f.is_p2p
    f["device_missing"] = t.device_id.isna().astype(int)
    pair = pd.factorize(t.customer_id + "|" + t.device_id.fillna("NA"))[0]
    pair_first_ts = pd.Series(ts).groupby(pair).transform("min").to_numpy()
    f["cust_device_age_hrs"] = np.where(t.device_id.isna(), np.log1p(8760), np.log1p((ts - pair_first_ts) / 3600.0))

    # ---------------- device sharing (ring signal) ----------------
    dev_codes = pd.factorize(t.device_id.fillna("NA"))[0]
    pair_first = ((~t.duplicated(["device_id", "customer_id"])) & t.device_id.notna()).to_numpy(float)
    dw = window_features(dev_codes, ts, {"newcust": pair_first, "cnt": ones}, {"24h": 86400, "7d": 7 * 86400})
    f["device_new_customers_24h"] = np.where(t.device_id.isna(), 0, dw["newcust_24h"])
    f["device_new_customers_7d"] = np.where(t.device_id.isna(), 0, dw["newcust_7d"])
    f["device_txn_24h"] = np.where(t.device_id.isna(), 0, dw["cnt_24h"])
    dev_cum = pd.Series(pair_first).groupby(dev_codes).cumsum().to_numpy()
    f["device_cum_customers"] = np.where(t.device_id.isna(), 1, dev_cum)

    # ---------------- merchant / payee (fan-in: many different payers newly paying the same payee) ----------------
    mc = pd.factorize(t.merchant_id)[0]
    mw = window_features(mc, ts, {"newpayer": new_mer.to_numpy(float), "cnt": ones},
                         {"24h": 86400, "7d": 7 * 86400})
    f["merch_new_payers_24h"], f["merch_new_payers_7d"], f["merch_txn_24h"] = mw["newpayer_24h"], mw["newpayer_7d"], mw["cnt_24h"]
    nm = new_mer.to_numpy(float)
    f["merch_cum_payers"] = pd.Series(nm).groupby(mc).cumsum().to_numpy() - nm      # distinct first-time payers to date (fan-in)
    f["merch_age_days"] = (t.txn_ts - t.merch_onboarding).dt.days.clip(lower=0)
    f["merch_high_risk"] = (t.risk_tier == "high").astype(int)

    # ---------------- geo ----------------
    home_km = haversine(t.lat.to_numpy(), t.lon.to_numpy(), t.home_lat.to_numpy(), t.home_lon.to_numpy())
    f["dist_home_km"] = np.log1p(home_km)
    pl, po = np.where(has_prev, t.lat.to_numpy()[np.maximum(prev, 0)], t.lat.to_numpy()), np.where(has_prev, t.lon.to_numpy()[np.maximum(prev, 0)], t.lon.to_numpy())
    prev_km = haversine(t.lat.to_numpy(), t.lon.to_numpy(), pl, po)
    speed = prev_km / np.maximum(dt / 3600.0, 1 / 60)
    f["dist_prev_km"] = np.log1p(prev_km)
    f["speed_kmh"] = np.log1p(np.clip(np.where(has_prev, speed, 0), 0, 5000))
    f["impossible_travel"] = ((prev_km > 150) & (speed > 900)).astype(int)
    f["ip_foreign"] = (t.ip_country != "IN").astype(int)

    # ---------------- static / session ----------------
    f["login_attempts_1h"] = t.login_attempts_1h
    f["is_rooted_device"] = t.is_rooted_device.astype(int)
    f["age"] = t.age; f["city_tier"] = t.city_tier
    f["kyc_min"] = (t.kyc_level == "min_kyc").astype(int)
    f["has_credit_card"] = t.has_credit_card.astype(int)

    # one-hot with FIXED levels (so training and the live app agree on columns)
    for col, levels in CAT_LEVELS.items():
        s = t[col]
        for lv in levels:
            f[f"{col}__{lv}"] = (s == lv).astype(int)

    meta = t[[c for c in META_COLS if c in t.columns]].copy()
    meta["cust_city"] = t.cust_city
    return pd.concat([meta, f], axis=1)


def model_columns(df: pd.DataFrame):
    """Columns that are inputs to the model = everything that isn't metadata."""
    drop = set(META_COLS) | {"obs_label"}
    return [c for c in df.columns if c not in drop]


if __name__ == "__main__":
    import time
    t0 = time.time()
    clean, _ = load_clean(verbose=False)
    feats = build_features(clean)
    feats.to_parquet(PROC / "features.parquet", index=False)
    print(f"features: {feats.shape}  model inputs: {len(model_columns(feats))}  ({time.time() - t0:.0f}s)")
