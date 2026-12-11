-- LABEL DELAY: for fraud transactions, how long until the bank knows? This governs how fresh training data can be.
SELECT fraud_type,
       COUNT(*) AS fraud_txns,
       ROUND(AVG(julianday(label_known_date) - julianday(substr(txn_ts, 1, 10))), 1) AS avg_days_to_label,
       ROUND(100.0 * AVG(CASE WHEN julianday(label_known_date) - julianday(substr(txn_ts, 1, 10)) <= 7  THEN 1.0 ELSE 0 END), 1) AS pct_known_in_7d,
       ROUND(100.0 * AVG(CASE WHEN julianday(label_known_date) - julianday(substr(txn_ts, 1, 10)) <= 30 THEN 1.0 ELSE 0 END), 1) AS pct_known_in_30d
FROM txn_clean WHERE is_fraud = 1
GROUP BY fraud_type ORDER BY avg_days_to_label;
