-- Where does fraud concentrate? Rate AND volume matter: a risky segment with tiny volume is not a priority.
SELECT payment_method, channel,
       COUNT(*) AS txns, SUM(is_fraud) AS fraud_txns,
       ROUND(100.0 * SUM(is_fraud) / COUNT(*), 3) AS fraud_rate_pct,
       ROUND(100.0 * SUM(is_fraud) / (SELECT SUM(is_fraud) FROM txn_clean), 1) AS share_of_all_fraud_pct,
       ROUND(AVG(amount_inr), 0) AS avg_amount
FROM txn_clean
GROUP BY payment_method, channel
HAVING txns >= 500
ORDER BY fraud_rate_pct DESC;
