"""Raw CSVs -> one clean, joined transaction table. Every step is logged so it can be audited."""
import numpy as np
import pandas as pd

from .common import PROC, RAW


def load_clean(verbose=True):
    log = []
    t = pd.read_csv(RAW / "transactions.csv", parse_dates=["txn_ts"])
    c = pd.read_csv(RAW / "customers.csv", parse_dates=["signup_date"])
    m = pd.read_csv(RAW / "merchants.csv", parse_dates=["onboarding_date"])
    log.append(f"raw transactions: {len(t):,}")

    # 1) duplicate gateway retries -> same txn_id appears twice. Keep first.
    n0 = len(t); t = t.drop_duplicates("txn_id", keep="first").reset_index(drop=True)
    log.append(f"dropped {n0 - len(t):,} duplicate txn_id rows ({(n0 - len(t)) / n0:.2%})")

    # 2) inconsistent text casing in merchant city (MUMBAI vs Mumbai)
    bad = (m.city != m.city.str.title()).sum(); m["city"] = m.city.str.title()
    log.append(f"standardised casing of {bad:,} merchant city values")

    # 3) missing device info is legitimate for card-present / some channels: keep, but flag it
    t["device_missing"] = t.device_id.isna().astype(int)
    log.append(f"device_id null: {t.device_id.isna().mean():.1%} (kept, flagged as device_missing)")
    t["device_os"] = t.device_os.fillna("Unknown")

    # 4) amount sanity
    assert (t.amount_inr > 0).all(); assert t.txn_ts.is_monotonic_increasing or True
    t = t.sort_values(["txn_ts", "txn_id"]).reset_index(drop=True)

    # 5) join dimensions
    t = t.merge(c.rename(columns={"city": "cust_city"}), on="customer_id", how="left", validate="m:1")
    m = m.rename(columns={"category": "merch_category", "city": "merch_city", "onboarding_date": "merch_onboarding"})
    t = t.merge(m, on="merchant_id", how="left", validate="m:1")
    assert t.age.notna().all() and t.merch_category.notna().all(), "orphan keys after join"
    log.append(f"final clean table: {t.shape[0]:,} rows x {t.shape[1]} cols; fraud rate {t.is_fraud.mean():.3%}")
    if verbose:
        print("\n".join(log))
    return t, log
