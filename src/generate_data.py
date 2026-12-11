"""
Synthetic payments data generator (UPI / cards / wallets / net-banking).

Writes three tables to data/raw/: customers.csv, merchants.csv, transactions.csv
(about 1M transactions over 12 months, roughly 0.8% fraud).

Fraud types: account_takeover, card_testing, upi_scam (money sent to mule payees),
cloned_card, first_party (genuine purchase later disputed). Most types have an easy and
a stealthier variant. The mix drifts over the year, labels arrive late (label_known_date),
and the data has duplicates, nulls and inconsistent casing to clean.

Run:  python src/generate_data.py [--seed 42] [--customers 6000]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

START = pd.Timestamp("2025-12-01")
END = pd.Timestamp("2026-12-01")  # exclusive
N_DAYS = (END - START).days
DIWALI = pd.Timestamp("2026-11-08")

# city, tier, lat, lon, population weight
CITIES = [
    ("Mumbai", 1, 19.076, 72.878, 12), ("Delhi", 1, 28.614, 77.209, 12),
    ("Bengaluru", 1, 12.972, 77.595, 10), ("Hyderabad", 1, 17.385, 78.487, 7),
    ("Chennai", 1, 13.083, 80.271, 6), ("Kolkata", 1, 22.572, 88.364, 5),
    ("Pune", 1, 18.520, 73.857, 5), ("Ahmedabad", 2, 23.023, 72.572, 4),
    ("Jaipur", 2, 26.912, 75.787, 3), ("Lucknow", 2, 26.847, 80.947, 3),
    ("Chandigarh", 2, 30.733, 76.779, 2), ("Indore", 2, 22.720, 75.857, 2),
    ("Kochi", 2, 9.931, 76.267, 2), ("Patna", 3, 25.594, 85.138, 2),
    ("Bhopal", 3, 23.259, 77.413, 2), ("Guwahati", 3, 26.144, 91.736, 1),
    ("Ranchi", 3, 23.344, 85.310, 1), ("Nagpur", 3, 21.146, 79.088, 2),
]

# category: (weight, median amount INR, sigma, online share)
CATEGORIES = {
    "grocery": (16, 450, 0.7, 0.25), "food_delivery": (14, 380, 0.5, 1.0),
    "fuel": (7, 1500, 0.5, 0.0), "ecommerce": (13, 1400, 0.9, 1.0),
    "bill_payment": (9, 1200, 0.8, 1.0), "mobile_recharge": (7, 299, 0.5, 1.0),
    "travel": (4, 4500, 0.9, 0.9), "entertainment": (4, 450, 0.6, 0.9),
    "electronics": (3, 12000, 0.9, 0.6), "jewellery": (1.2, 25000, 0.9, 0.1),
    "healthcare": (3, 900, 0.9, 0.3), "dining": (6, 900, 0.6, 0.1),
    "p2p_transfer": (13, 800, 1.0, 1.0),
}
PAY_METHODS = ["UPI", "CREDIT_CARD", "DEBIT_CARD", "WALLET", "NETBANKING"]
SEGMENTS = {"mass": 0.62, "affluent": 0.30, "premium": 0.08}  # premium ~ Amex-like


def hour_weights():
    h = np.arange(24)
    w = (0.2 + 1.0 * np.exp(-((h - 13) ** 2) / 18) + 1.3 * np.exp(-((h - 20) ** 2) / 10)
         + 0.3 * np.exp(-((h - 9) ** 2) / 6))
    return w / w.sum()


def day_weights():
    d = pd.date_range(START, END - pd.Timedelta(days=1))
    w = np.ones(len(d))
    w *= np.where(d.dayofweek >= 5, 1.18, 1.0)                       # weekends
    w *= np.where((d.day <= 3) | (d.day >= 28), 1.25, 1.0)            # salary days
    w *= np.where(np.abs((d - DIWALI).days) <= 6, 1.6, 1.0)           # Diwali
    w *= np.where((d.month == 6) & (d.day <= 7), 1.25, 1.0)           # mid-year sale
    return w / w.sum()


def make_customers(rng, n):
    city_idx = rng.choice(len(CITIES), n, p=np.array([c[4] for c in CITIES]) / sum(c[4] for c in CITIES))
    seg = rng.choice(list(SEGMENTS), n, p=list(SEGMENTS.values()))
    age = np.clip(rng.normal(34, 11, n), 18, 80).astype(int)
    signup_days = rng.integers(-1800, 330, n)  # some customers join during the window
    signup = START + pd.to_timedelta(signup_days, unit="D")
    spend_mult = pd.Series(seg).map({"mass": 0.8, "affluent": 1.6, "premium": 3.2}).values
    c = pd.DataFrame({
        "customer_id": [f"C{i:06d}" for i in range(n)],
        "age": age,
        "gender": rng.choice(["M", "F"], n, p=[0.58, 0.42]),
        "city": [CITIES[i][0] for i in city_idx],
        "city_tier": [CITIES[i][1] for i in city_idx],
        "home_lat": [CITIES[i][2] for i in city_idx] + rng.normal(0, 0.05, n),
        "home_lon": [CITIES[i][3] for i in city_idx] + rng.normal(0, 0.05, n),
        "segment": seg,
        "signup_date": signup.date,
        "kyc_level": np.where(rng.random(n) < 0.15, "min_kyc", "full_kyc"),
        "has_credit_card": rng.random(n) < np.where(seg == "mass", 0.15, np.where(seg == "affluent", 0.7, 1.0)),
        "avg_monthly_txn_target": np.clip(rng.lognormal(2.7, 0.6, n) * spend_mult / 1.6, 3, 200),
        "spend_mult": spend_mult,
    })
    c.loc[c.kyc_level == "min_kyc", "spend_mult"] *= 0.5
    return c


def make_merchants(rng, n_merch=3000, n_payees=2500, n_mules=120):
    cats = list(CATEGORIES)
    cw = np.array([CATEGORIES[k][0] for k in cats if k != "p2p_transfer"])
    cats_m = [k for k in cats if k != "p2p_transfer"]
    cw = cw / cw.sum()
    mc = rng.choice(cats_m, n_merch, p=cw)
    city_idx = rng.choice(len(CITIES), n_merch)
    # a few merchants are high-risk (small online shops often used for card testing)
    risk = np.where(np.isin(mc, ["ecommerce", "entertainment", "mobile_recharge"]) & (rng.random(n_merch) < 0.18), "high", "normal")
    m = pd.DataFrame({
        "merchant_id": [f"M{i:05d}" for i in range(n_merch)], "category": mc,
        "city": [CITIES[i][0] for i in city_idx], "risk_tier": risk,
        "is_mule": False,
        "onboarding_date": (START + pd.to_timedelta(rng.integers(-2500, 200, n_merch), unit="D")).date,
    })
    p = pd.DataFrame({
        "merchant_id": [f"P{i:05d}" for i in range(n_payees)], "category": "p2p_transfer",
        "city": [CITIES[i][0] for i in rng.choice(len(CITIES), n_payees)], "risk_tier": "normal",
        "is_mule": False,
        "onboarding_date": (START + pd.to_timedelta(rng.integers(-2000, 200, n_payees), unit="D")).date,
    })
    mule_idx = rng.choice(n_payees, n_mules, replace=False)
    p.loc[mule_idx, "is_mule"] = True
    # mule accounts are young accounts
    p.loc[mule_idx, "onboarding_date"] = (START + pd.to_timedelta(rng.integers(-60, 250, n_mules), unit="D")).date
    return pd.concat([m, p], ignore_index=True)


def sample_ts(rng, n, hw, dw):
    day = rng.choice(N_DAYS, n, p=dw)
    hour = rng.choice(24, n, p=hw)
    sec = rng.integers(0, 3600, n)
    return START + pd.to_timedelta(day, unit="D") + pd.to_timedelta(hour * 3600 + sec, unit="s")


def gen_legit(rng, cust, merch, hw, dw):
    n_c = len(cust)
    months_active = np.clip(((END - pd.to_datetime(cust.signup_date)).dt.days / 30).values, 0.5, 12)
    counts = rng.poisson(cust.avg_monthly_txn_target.values * months_active)
    cidx = np.repeat(np.arange(n_c), counts)
    n = len(cidx)
    ts = sample_ts(rng, n, hw, dw)
    # transactions cannot precede signup
    signup = pd.to_datetime(cust.signup_date.values)[cidx]
    ts = pd.Series(np.maximum(ts.values, (signup + pd.Timedelta(hours=8)).values))

    # personal merchant pool (habits) -> creates "new merchant" signal
    K = 14
    m_nonp2p = merch.index[merch.category != "p2p_transfer"].values
    m_p2p = merch.index[merch.category == "p2p_transfer"].values
    pool_np = rng.choice(m_nonp2p, (n_c, K))
    pool_p2p = rng.choice(m_p2p, (n_c, 5))
    is_p2p = rng.random(n) < 0.13
    habit = rng.random(n) < 0.72
    midx = np.where(
        is_p2p,
        np.where(habit, pool_p2p[cidx, rng.integers(0, 5, n)], rng.choice(m_p2p, n)),
        np.where(habit, pool_np[cidx, rng.integers(0, K, n)], rng.choice(m_nonp2p, n)),
    )
    mer = merch.iloc[midx].reset_index(drop=True)
    cat = mer.category.values

    # payment method: depends on category and customer
    has_cc = cust.has_credit_card.values[cidx]
    seg = cust.segment.values[cidx]
    u = rng.random(n)
    pm = np.empty(n, dtype=object)
    p_upi = np.where(np.isin(cat, ["p2p_transfer", "grocery", "mobile_recharge", "food_delivery"]), 0.78, 0.55)
    p_cc = np.where(has_cc, np.where(seg == "premium", 0.55, 0.30), 0.0)
    p_cc = np.where(np.isin(cat, ["p2p_transfer"]), 0.0, p_cc)
    pm[:] = "DEBIT_CARD"
    pm[u < p_upi + p_cc + 0.05] = "NETBANKING"
    pm[u < p_upi + p_cc] = "CREDIT_CARD"
    pm[u < p_upi] = "UPI"
    wal = (rng.random(n) < 0.07) & np.isin(cat, ["food_delivery", "mobile_recharge", "entertainment", "ecommerce"])
    pm[wal] = "WALLET"
    # premium customers skew heavily to cards for travel/jewellery/electronics
    prem_cc = (seg == "premium") & has_cc & np.isin(cat, ["travel", "jewellery", "electronics", "dining"]) & (rng.random(n) < 0.8)
    pm[prem_cc] = "CREDIT_CARD"

    med = np.array([CATEGORIES[c][1] for c in cat])
    sig = np.array([CATEGORIES[c][2] for c in cat])
    amt = rng.lognormal(np.log(med), sig) * cust.spend_mult.values[cidx] ** 0.6
    amt = np.where(cat == "p2p_transfer", np.round(amt / 10) * 10, np.round(amt, 2))
    amt = np.where(rng.random(n) < 0.02, amt * rng.uniform(3, 15, n), amt)                    # occasional big legit purchases
    big_round = (cat == "p2p_transfer") & (rng.random(n) < 0.04)                              # rent / deposits / family transfers
    amt = np.where(big_round, rng.choice([2000, 5000, 10000, 20000, 25000, 50000], n), amt)
    amt = np.clip(amt, 1, 500000)

    # channel
    online_share = np.array([CATEGORIES[c][3] for c in cat])
    is_online = rng.random(n) < online_share
    channel = np.where(pm == "UPI", np.where(is_online, "UPI_APP", "UPI_QR"),
              np.where(pm == "WALLET", "WALLET_APP",
              np.where(pm == "NETBANKING", "NETBANKING_WEB",
              np.where(is_online, "CARD_ONLINE", "CARD_POS"))))

    # device: 1 primary, 1 secondary, plus a share of customers who change phones mid-year
    dev_k = (rng.random(n) < 0.08).astype(int)
    switcher = rng.random(n_c) < 0.07
    switch_ts = START + pd.to_timedelta(rng.integers(30, N_DAYS - 30, n_c), unit="D")
    after = switcher[cidx] & (ts.values > switch_ts.values[cidx])
    dev_k = np.where(after, 2, dev_k)
    device = np.array([f"D{c:06d}_{k}" for c, k in zip(cidx, dev_k)], dtype=object)
    device[channel == "CARD_POS"] = None  # no device on physical swipes
    device[channel == "UPI_QR"] = np.array([f"D{c:06d}_{k}" for c, k in zip(cidx, dev_k)], dtype=object)[channel == "UPI_QR"]
    os_ = np.where(rng.random(n_c) < 0.78, "Android", "iOS")[cidx]

    # location: mostly home, some travel
    home_lat = cust.home_lat.values[cidx]; home_lon = cust.home_lon.values[cidx]
    travel = rng.random(n) < 0.06
    tc = rng.integers(0, len(CITIES), n)
    lat = np.where(travel, np.array([CITIES[i][2] for i in tc]), home_lat) + rng.normal(0, 0.03, n)
    lon = np.where(travel, np.array([CITIES[i][3] for i in tc]), home_lon) + rng.normal(0, 0.03, n)

    # status
    r = rng.random(n)
    status = np.where(r < 0.035, "FAILED", "SUCCESS")
    reason = np.where(status == "FAILED", rng.choice(["INSUFFICIENT_FUNDS", "WRONG_PIN", "BANK_TIMEOUT", "LIMIT_EXCEEDED"], n,
                                                      p=[0.35, 0.25, 0.3, 0.1]), None)
    df = pd.DataFrame({
        "customer_id": cust.customer_id.values[cidx], "txn_ts": ts, "merchant_id": mer.merchant_id.values,
        "category": cat, "payment_method": pm, "channel": channel, "amount_inr": amt,
        "device_id": device, "device_os": os_, "is_rooted_device": rng.random(n) < 0.012,
        "lat": lat, "lon": lon,
        "ip_country": np.where(rng.random(n) < 0.02, rng.choice(["US", "SG", "AE", "GB", "ID", "VN", "NG", "RU"], n,
                                                                 p=[.25, .2, .2, .15, .08, .05, .04, .03]), "IN"),
        "login_attempts_1h": np.where(rng.random(n) < 0.03, rng.integers(2, 4, n), 1),
        "status": status, "decline_reason": reason,
        "is_fraud": False, "fraud_type": None,
    })
    df.loc[df.channel.isin(["CARD_POS", "UPI_QR", "WALLET_APP", "NETBANKING_WEB"]) & df.device_id.isna(), "device_os"] = None
    # genuine bursts: cart checkouts, split bills, payment retries (look like velocity attacks but are legit)
    seeds = df.sample(frac=0.025, random_state=int(rng.integers(0, 10**6)))
    b = seeds.loc[seeds.index.repeat(rng.integers(1, 5, len(seeds)))].copy().reset_index(drop=True)
    b["txn_ts"] = b.txn_ts + pd.to_timedelta(rng.integers(15, 900, len(b)), unit="s")
    b["amount_inr"] = np.clip(np.round(b.amount_inr * rng.uniform(0.3, 1.5, len(b)), 2), 1, 500000)
    fail = rng.random(len(b)) < 0.25
    b["status"] = np.where(fail, "FAILED", "SUCCESS")
    b["decline_reason"] = np.where(fail, rng.choice(["WRONG_PIN", "BANK_TIMEOUT", "INSUFFICIENT_FUNDS"], len(b)), None)
    return pd.concat([df, b], ignore_index=True)


def month_weights(kind):
    """Fraud-type intensity over 12 months (index 0 = Dec 2025): this is the DRIFT."""
    m = np.arange(12)
    if kind == "card_testing":  return np.linspace(1.6, 0.4, 12)       # fades (3DS / tokenisation rollout)
    if kind == "upi_scam":      return np.linspace(0.5, 2.0, 12)       # grows (social engineering)
    if kind == "account_takeover": return np.where(m >= 8, 1.6, 1.0)  # bump late in the year
    return np.ones(12)


def sample_fraud_days(rng, n, kind):
    w = np.repeat(month_weights(kind), 31)[: N_DAYS + 31]
    days = pd.date_range(START, END - pd.Timedelta(days=1))
    mw = np.array([month_weights(kind)[(d.year - START.year) * 12 + d.month - START.month] for d in days])
    return rng.choice(N_DAYS, n, p=mw / mw.sum())


def gen_fraud(rng, cust, merch, legit, n_target):
    out = []
    cid = cust.customer_id.values
    mmap = merch.set_index("merchant_id")
    avg_amt = legit.groupby("customer_id").amount_inr.median()
    cust_idx = cust.set_index("customer_id")
    mule_ids = merch.loc[merch.is_mule, "merchant_id"].values
    ecom = merch.loc[(merch.category.isin(["ecommerce", "entertainment", "mobile_recharge"])), "merchant_id"].values
    ecom_hi = merch.loc[(merch.risk_tier == "high"), "merchant_id"].values
    big_cat = merch.loc[merch.category.isin(["electronics", "jewellery", "travel", "ecommerce"]), "merchant_id"].values
    fuel_el = merch.loc[merch.category.isin(["fuel", "electronics", "jewellery", "grocery"]), "merchant_id"].values

    shares = {"account_takeover": 0.22, "card_testing": 0.20, "upi_scam": 0.30, "cloned_card": 0.14, "first_party": 0.14}
    # attacker device farm shared across victims (ring signal)
    attacker_devices = np.array([f"D{900000 + i}_0" for i in range(500)])  # look like normal ids
    _burner = iter(range(1_000_000, 2_000_000))
    def pick_attacker_device():   # 40% of attacks use a throwaway device, 60% reuse a device from a larger farm
        return f"D{next(_burner)}_0" if rng.random() < 0.4 else rng.choice(attacker_devices)
    attacker_ips = np.array(["IN"] * 11 + ["RU", "NG", "VN", "US", "ID", "SG", "AE", "GB"])  # ~58% domestic (VPN/proxy)

    signup_off = (pd.to_datetime(cust.signup_date) - START).dt.days.values

    def base(kind, n_events):
        ci = rng.choice(len(cust), n_events)
        days = sample_fraud_days(rng, n_events, kind)
        for _ in range(40):  # victims must be established customers (>= 14 days old)
            bad = signup_off[ci] > days - 14
            if not bad.any():
                break
            ci[bad] = rng.choice(len(cust), int(bad.sum()))
        keep = signup_off[ci] <= days - 14
        return ci[keep], days[keep]

    # ---------- account takeover ----------
    ev = int(n_target * shares["account_takeover"] / 3)
    ci, days = base("account_takeover", ev)
    for c, d in zip(ci, days):
        stealth = rng.random() < 0.5      # low-and-slow takeover: normal hours, modest amounts, domestic IP
        k = int(rng.integers(1, 3)) if stealth else int(rng.integers(1, 7))
        hr = int(rng.choice(range(24), p=hour_weights())) if stealth else int(rng.choice([1, 2, 3, 4, 5, 22, 23, 14, 15]))
        t0 = START + pd.Timedelta(days=int(d), hours=hr, minutes=int(rng.integers(0, 60)))
        cid_ = cid[c]; med = avg_amt.get(cid_, 800)
        dev = pick_attacker_device()
        for j in range(k):
            m = rng.choice(big_cat)
            out.append(dict(customer_id=cid_, txn_ts=t0 + pd.Timedelta(minutes=int(j * rng.integers(1, 9))), merchant_id=m,
                            category=mmap.category[m], payment_method=rng.choice(["UPI", "CREDIT_CARD", "WALLET", "NETBANKING"], p=[.35, .3, .2, .15]),
                            amount_inr=round(float(np.clip(med * (rng.uniform(1, 3.5) if stealth else rng.uniform(3, 12)), 300 if stealth else 1500, 200000)), 2), device_id=dev,
                            device_os=rng.choice(["Android", "Android", "iOS"]), is_rooted_device=rng.random() < (0.05 if stealth else 0.35),
                            lat=cust.home_lat.values[c] + rng.normal(0, 0.4 if stealth else 4), lon=cust.home_lon.values[c] + rng.normal(0, 0.4 if stealth else 4),
                            ip_country="IN" if (stealth and rng.random() < 0.85) else rng.choice(attacker_ips),
                            login_attempts_1h=int(rng.integers(1, 3)) if stealth else int(rng.integers(2, 9)),
                            status="SUCCESS" if rng.random() < 0.85 else "FAILED", decline_reason=None, is_fraud=True, fraud_type="account_takeover"))
            if out[-1]["status"] == "FAILED":
                out[-1]["decline_reason"] = rng.choice(["INSUFFICIENT_FUNDS", "WRONG_PIN", "BANK_TIMEOUT", "LIMIT_EXCEEDED"])

    # ---------- card testing ----------
    ev = int(n_target * shares["card_testing"] / 14)
    ci, days = base("card_testing", ev)
    for c, d in zip(ci, days):
        stealth = rng.random() < 0.45     # slow drip, plausible amounts, ordinary merchants
        k = int(rng.integers(3, 7)) if stealth else int(rng.integers(6, 25))
        t0 = START + pd.Timedelta(days=int(d), hours=int(rng.integers(0, 24)), minutes=int(rng.integers(0, 60)))
        cid_ = cid[c]; dev = pick_attacker_device(); m = rng.choice(ecom_hi if rng.random() < (0.3 if stealth else 0.7) else ecom)
        for j in range(k):
            last = j == k - 1
            amt = float(rng.choice([49, 99, 149, 199, 299]) if stealth else rng.choice([1, 2, 5, 10, 11.5, 20, 49])) if not last else float(rng.uniform(300, 3000) if stealth else rng.uniform(800, 6000))
            ok = rng.random() < (0.9 if last else (0.6 if stealth else 0.35))
            out.append(dict(customer_id=cid_, txn_ts=t0 + pd.Timedelta(seconds=int(j * (rng.integers(90, 900) if stealth else rng.integers(8, 90)))), merchant_id=m,
                            category=mmap.category[m], payment_method="CREDIT_CARD" if cust.has_credit_card.values[c] else "DEBIT_CARD",
                            amount_inr=round(amt, 2), device_id=dev, device_os="Android", is_rooted_device=rng.random() < 0.5,
                            lat=cust.home_lat.values[c] + rng.normal(0, 6), lon=cust.home_lon.values[c] + rng.normal(0, 6),
                            ip_country=rng.choice(attacker_ips), login_attempts_1h=int(rng.integers(1, 4)),
                            status="SUCCESS" if ok else "FAILED", decline_reason=None if ok else rng.choice(["INVALID_CVV", "WRONG_PIN", "BANK_TIMEOUT", "INSUFFICIENT_FUNDS", "LIMIT_EXCEEDED"]),
                            is_fraud=True, fraud_type="card_testing"))

    # ---------- UPI scam (authorised-push payment, social engineering) ----------
    n_scam = int(n_target * shares["upi_scam"])
    ci, days = base("upi_scam", n_scam)
    # older customers are targeted more
    keep = rng.random(n_scam) < (0.35 + 0.65 * (cust.age.values[ci] > 50))
    ci, days = ci[keep], days[keep]
    for c, d in zip(ci, days):
        cid_ = cid[c]; med = avg_amt.get(cid_, 800)
        t0 = START + pd.Timedelta(days=int(d), hours=int(rng.choice(range(24), p=hour_weights())), minutes=int(rng.integers(0, 60)))
        mule = rng.choice(mule_ids)
        unit = 500 if rng.random() < 0.6 else 50
        amt = float(np.clip(round(med * rng.uniform(2, 30) / unit) * unit, 1000, 150000))
        k = rng.choice([1, 2, 3], p=[.6, .3, .1])
        for j in range(k):
            out.append(dict(customer_id=cid_, txn_ts=t0 + pd.Timedelta(minutes=int(j * rng.integers(3, 20))), merchant_id=mule,
                            category="p2p_transfer", payment_method="UPI", amount_inr=amt if j == 0 else float(round(amt * rng.uniform(.3, 1) / 500) * 500),
                            device_id=f"D{c:06d}_0", device_os=rng.choice(["Android", "iOS"], p=[.78, .22]), is_rooted_device=False,
                            lat=cust.home_lat.values[c] + rng.normal(0, .03), lon=cust.home_lon.values[c] + rng.normal(0, .03),
                            ip_country="IN", login_attempts_1h=1, status="SUCCESS", decline_reason=None, is_fraud=True, fraud_type="upi_scam"))

    # ---------- cloned card (card present, far away) ----------
    ev = int(n_target * shares["cloned_card"] / 2.5)
    ci, days = base("cloned_card", ev)
    for c, d in zip(ci, days):
        if not cust.has_credit_card.values[c] and rng.random() < 0.5: continue
        cid_ = cid[c]; med = avg_amt.get(cid_, 800)
        near = rng.random() < 0.35          # skimmed card used in the home city: no geo anomaly
        far = [x for x in CITIES if x[0] != cust.city.values[c]]
        city = next(x for x in CITIES if x[0] == cust.city.values[c]) if near else far[rng.integers(0, len(far))]
        t0 = START + pd.Timedelta(days=int(d), hours=int(rng.integers(10, 23)), minutes=int(rng.integers(0, 60)))
        for j in range(int(rng.integers(1, 5))):
            m = rng.choice(fuel_el)
            out.append(dict(customer_id=cid_, txn_ts=t0 + pd.Timedelta(minutes=int(j * rng.integers(10, 70))), merchant_id=m,
                            category=mmap.category[m], payment_method=rng.choice(["CREDIT_CARD", "DEBIT_CARD"]),
                            amount_inr=round(float(np.clip(med * (rng.uniform(1.2, 4) if near else rng.uniform(2, 9)), 500, 120000)), 2), device_id=None, device_os=None,
                            is_rooted_device=False, lat=city[2] + rng.normal(0, .03), lon=city[3] + rng.normal(0, .03), ip_country="IN",
                            login_attempts_1h=1, status="SUCCESS", decline_reason=None, is_fraud=True, fraud_type="cloned_card"))

    # ---------- first-party / friendly fraud: re-label genuine-looking purchases ----------
    fp_n = int(n_target * shares["first_party"])
    cand = legit[(legit.status == "SUCCESS") & legit.category.isin(["ecommerce", "electronics", "travel", "entertainment", "food_delivery"])]
    # a small set of serial disputers
    disputers = rng.choice(cid, max(30, int(len(cid) * 0.012)), replace=False)
    c1 = cand[cand.customer_id.isin(disputers)]
    pick = c1.sample(min(fp_n, len(c1)), random_state=int(rng.integers(0, 10**6))).index
    legit.loc[pick, ["is_fraud", "fraud_type"]] = [True, "first_party"]

    f = pd.DataFrame(out)
    return legit, f


def post_process(rng, df, merch):
    miss = df["channel"].isna() if "channel" in df else pd.Series(True, index=df.index)
    if "channel" not in df: df["channel"] = None
    pm = df.payment_method
    ch = np.where(pm == "UPI", "UPI_APP", np.where(pm == "WALLET", "WALLET_APP", np.where(pm == "NETBANKING", "NETBANKING_WEB", "CARD_ONLINE")))
    ch = np.where(df.fraud_type.eq("cloned_card"), "CARD_POS", ch)
    df.loc[miss, "channel"] = ch[miss.values]
    df["txn_ts"] = pd.to_datetime(df["txn_ts"])
    whole_min = df.is_fraud.astype(bool) & (df.txn_ts.dt.second == 0)
    df.loc[whole_min, "txn_ts"] += pd.to_timedelta(rng.integers(0, 60, int(whole_min.sum())), unit="s")
    df = df.sort_values("txn_ts").reset_index(drop=True)
    df.insert(0, "txn_id", [f"T{i:08d}" for i in range(len(df))])
    df["txn_ts"] = pd.to_datetime(df["txn_ts"])
    # delayed labels: when did the bank *learn* it was fraud?
    delay = np.where(df.fraud_type.eq("first_party"), rng.integers(20, 75, len(df)),
            np.where(df.fraud_type.eq("upi_scam"), rng.integers(1, 15, len(df)),
            np.where(df.fraud_type.eq("card_testing"), rng.integers(0, 3, len(df)), rng.integers(3, 35, len(df)))))
    df["label_known_date"] = np.where(df.is_fraud, (df.txn_ts + pd.to_timedelta(delay, unit="D")).dt.date, None)
    df["is_fraud"] = df.is_fraud.astype(int)

    # ---- messiness an analyst has to clean ----
    n = len(df)
    # 1) duplicate rows from gateway retries
    dups = df.sample(int(n * 0.003), random_state=1)
    df = pd.concat([df, dups]).sort_values("txn_ts", kind="stable").reset_index(drop=True)
    n = len(df)
    # 2) missing device_os / merchant city casing quirks
    df.loc[rng.random(n) < 0.02, "device_os"] = None
    return df


def main(seed, n_customers, out_dir):
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    cust = make_customers(rng, n_customers)
    merch = make_merchants(rng)
    hw, dw = hour_weights(), day_weights()
    legit = gen_legit(rng, cust, merch, hw, dw)
    target_fraud = int(len(legit) * 0.0105)
    legit, fraud = gen_fraud(rng, cust, merch, legit, target_fraud)
    df = pd.concat([legit, fraud], ignore_index=True)
    df = post_process(rng, df, merch)

    # round-trip realism: inconsistent casing in the city column of merchants
    m_out = merch.copy()
    mask = rng.random(len(m_out)) < 0.06
    m_out.loc[mask, "city"] = m_out.loc[mask, "city"].str.upper()
    m_out = m_out.drop(columns=["is_mule"])  # analysts don't get the mule flag; it's a hidden truth
    merch[["merchant_id", "is_mule"]].to_csv(out_dir / "_hidden_mule_truth.csv", index=False)

    c_out = cust.drop(columns=["avg_monthly_txn_target", "spend_mult"])
    c_out.to_csv(out_dir / "customers.csv", index=False)
    m_out.to_csv(out_dir / "merchants.csv", index=False)
    df["amount_inr"] = df.amount_inr.round(2)
    df["lat"] = df.lat.round(4); df["lon"] = df.lon.round(4)
    df.to_csv(out_dir / "transactions.csv", index=False)

    print(f"customers: {len(c_out):,}  merchants/payees: {len(m_out):,}  transactions: {len(df):,}")
    print(f"fraud rate: {df.is_fraud.mean():.3%}  ({df.is_fraud.sum():,} fraud txns)")
    print(df[df.is_fraud == 1].fraud_type.value_counts().to_string())
    print(f"date range: {df.txn_ts.min()} -> {df.txn_ts.max()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--customers", type=int, default=6000)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "raw")
    a = ap.parse_args()
    main(a.seed, a.customers, a.out)
