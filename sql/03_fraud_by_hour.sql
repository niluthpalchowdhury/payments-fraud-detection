-- Time-of-day pattern. CAST(substr(...)) extracts the hour from an ISO timestamp.
SELECT CAST(substr(txn_ts, 12, 2) AS INTEGER) AS hour_of_day,
       COUNT(*) AS txns,
       ROUND(100.0 * AVG(is_fraud), 3) AS fraud_rate_pct
FROM txn_clean
GROUP BY 1 ORDER BY 1;
